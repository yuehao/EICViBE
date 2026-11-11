"""Supplies' transfer functions and limits from a machine's parameter databases, by its recipe (ADR 0014,
ADR 0020).

A machine folder's supplies start with placeholder transfer functions and limits of twice their design
currents. The ``magnets`` of its import recipe name its parameter databases (workbooks, each read by
its layout's reader in :mod:`.magnet_tables`) and rules that say which database row a magnet is:

- ``select``: the magnets a rule is for (branches, kinds, names and definitions, as patterns);
- ``rows``: database rows by name (``lines/QFRAMPH``; ``{NAME}`` is the magnet's name in upper case;
  patterns), the first found; or ``in_order``: the selected magnets in beam order are a database's
  rows of a kind in order, each checked against its field;
- ``transfer``: the transfer function's name (magnets that share it share the first one's), a
  template of the row's ``{name}``, ``{length_cm}`` and ``{aperture_cm}``;
- ``maximum``: the most current the supply takes: the row's ``maximum`` or ``current``, or the largest
  current of rows (``{largest_current: lines/MIT Bates*}``); without one, twice its design current;
- ``check``: the designers' current to check ours against: the row's ``current``, or ``scaled`` from
  their energy to the branch's.

The first rule that selects a supply's first magnet and finds its row gives the supply its transfer
function and limits; a supply keeps its sign (unipolar or bipolar). Supplies in branches the rules
cover that no rule gives keep their placeholders.
"""

import fnmatch
import math
from dataclasses import dataclass, field
from pathlib import Path

from eicvibe.domain.lattice import Lattice, PlacedElement
from eicvibe.domain.machine.power import (
    CalibrationSource,
    CircuitMagnet,
    PolynomialTransfer,
    design_value,
    magnet_current,
)
from eicvibe.engines.convert import reference
from eicvibe.store import Machine, load_machine
from eicvibe.store.device_files import set_supplies
from eicvibe.store.recipe import MagnetRule, Recipe, designs_folder, read_recipe

from .magnet_tables import (
    MagnetDesign,
    read_preinjector_magnets,
    read_rcs_magnets,
    read_transfer_line_magnets,
)

READERS = {
    "transfer-lines": read_transfer_line_magnets,
    "rcs": read_rcs_magnets,
    "preinjector": read_preinjector_magnets,
}
_UNITS = {"dipole": "T", "solenoid": "T", "quadrupole": "T/m", "sextupole": "T/m^2", "corrector": "T m"}
_WIDE = (-1e12, 1e12)
#: A row checked against a magnet's field (``in_order``) agrees with it to this (tables round).
SAME_FIELD = 1e-2


@dataclass(frozen=True)
class Assignment:
    """A supply circuit's transfer function and limits, and where the limits come from."""

    supply: str
    plane: str | None
    transfer: str
    limits: tuple[float, float]
    why: str


@dataclass(frozen=True)
class Check:
    """A magnet's design current, ours (the lattice's value through its transfer function) against its
    designers' (their table's, or scaled to our energy)."""

    magnet: str
    ours: float
    theirs: float
    note: str = ""

    @property
    def difference(self) -> float:
        return abs(self.ours - self.theirs) / max(abs(self.theirs), 1e-12)


@dataclass
class MagnetPlan:
    transfers: dict[str, tuple[PolynomialTransfer, str]] = field(default_factory=dict)
    """Named transfer functions, with a note each (the coil, the aperture and the source)."""
    assignments: list[Assignment] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    left: list[str] = field(default_factory=list)
    """Supplies in the rules' branches that keep their placeholders, by key."""


def magnet_plan(machine: Machine, recipe: Recipe) -> MagnetPlan:
    """The transfer functions and limits the recipe's databases and rules give the machine's supplies."""
    if recipe.magnets is None:
        raise ValueError("the import recipe has no magnets")
    chooser = _Chooser(machine.lattice, designs_folder(machine.folder, recipe), recipe)
    plan = MagnetPlan()
    lattice = machine.lattice
    for supply in machine.description.supplies:
        for circuit in supply.circuits:
            placed = lattice.placement(circuit.magnets[0].occurrences[0])
            choice = chooser.choose(placed, circuit.magnets[0].parameter)
            if choice is None:
                if chooser.covers(placed) and supply.key not in plan.left:
                    plan.left.append(supply.key)
                continue
            rule, design = choice
            name = _template(rule.transfer, design)
            if name not in plan.transfers:
                plan.transfers[name] = (_transfer(design), design.note)
            transfer = plan.transfers[name][0]
            ours = max(_current(lattice, m, transfer) for m in circuit.magnets)
            theirs = _theirs(rule, design, lattice, placed)
            branch = lattice.branch(placed.branch_id).name
            if theirs is not None:
                plan.checks.append(Check(f"{branch}/{placed.name}", ours, theirs, design.name))
            maximum, why = chooser.maximum(rule, design), _template(rule.why, design)
            if maximum is None:
                maximum = 2.0 * max(ours, theirs or 0.0)
                why = "twice its design current" if ours else "twice its designers' current"
            top = _round_up(maximum)
            limits = (-top if circuit.limits[0] < 0 else 0.0, top)
            plan.assignments.append(Assignment(supply.key, circuit.plane, name, limits, why))
    return plan


def apply_magnets(folder: str | Path, recipe: Recipe | None = None) -> tuple[Path, MagnetPlan]:
    """Give a machine folder's supplies the transfer functions and limits its recipe's databases give,
    in its power file, in place (nothing else changes). Returns the file and the plan."""
    folder = Path(folder)
    recipe = recipe or read_recipe(folder)
    plan = magnet_plan(load_machine(folder), recipe)
    circuits = {(a.supply, a.plane): (a.transfer, a.limits) for a in plan.assignments}
    return set_supplies(folder, plan.transfers, circuits), plan


def magnets_report(plan: MagnetPlan) -> list[str]:
    lines = [f"{len(plan.assignments)} circuits, {len(plan.transfers)} transfer functions"]
    for name, (transfer, note) in plan.transfers.items():
        lines.append(f"  {name}: {transfer.coefficients[1]:.6g} {transfer.field_unit}/A ({note})")
    differ = [c for c in plan.checks if c.difference > 2e-3]
    lines.append(
        f"design currents against the databases': {len(plan.checks) - len(differ)} agree to 2e-3, "
        f"{len(differ)} differ:"
    )
    lines += [f"  {c.magnet}: {c.ours:.4g} A, the database's {c.note} {c.theirs:.4g} A" for c in differ]
    lines.append(f"{len(plan.left)} supplies keep their placeholders (no row in the databases)")
    return lines


class _Chooser:
    """The recipe's databases, read, and which of their rows a magnet is."""

    def __init__(self, lattice: Lattice, designs: Path, recipe: Recipe) -> None:
        self.lattice = lattice
        self.rules = recipe.magnets.rules
        self.rows: dict[str, list[MagnetDesign]] = {}
        for key, database in recipe.magnets.databases.items():
            path = designs / database.workbook
            if path.is_file():
                options = database.model_extra or {}
                self.rows[key] = READERS[database.layout](path, **options)
        self.in_order: dict[int, dict[str, MagnetDesign]] = {}
        for k, rule in enumerate(self.rules):
            if rule.in_order is not None and rule.in_order.database in self.rows:
                placed = [p for p in self._placements() if _selects(rule, lattice, p)]
                rows = [
                    m
                    for m in self.rows[rule.in_order.database]
                    if m.kind == rule.in_order.kind and (m.maximum is not None or not rule.in_order.rated)
                ]
                self.in_order[k] = dict(zip((p.id for p in placed), rows, strict=False))

    def _placements(self):
        for branch in self.lattice.branches:
            yield from self.lattice.layout(branch.name).placements

    def covers(self, placed: PlacedElement) -> bool:
        """Whether a rule whose database was read is for the magnet's branch."""
        branch = self.lattice.branch(placed.branch_id).name
        return any(
            _database(rule) in self.rows and any(fnmatch.fnmatchcase(branch, b) for b in rule.select.branches)
            for rule in self.rules
        )

    def choose(self, placed: PlacedElement, parameter: str) -> tuple[MagnetRule, MagnetDesign] | None:
        for k, rule in enumerate(self.rules):
            if _database(rule) not in self.rows or not _selects(rule, self.lattice, placed):
                continue
            if rule.in_order is not None:
                design = self.in_order[k].get(placed.id)
                if design is None or design.field is None:
                    continue
                value = design_value(placed, parameter)
                if not math.isclose(abs(value), abs(design.field), rel_tol=SAME_FIELD):
                    continue
                return rule, design
            for pattern in rule.rows:
                design = self._row(
                    pattern.replace("{NAME}", placed.name.upper()).replace("{name}", placed.name)
                )
                if design is not None:
                    return rule, design
        return None

    def _row(self, where: str) -> MagnetDesign | None:
        database, _, pattern = where.partition("/")
        return next(
            (m for m in self.rows.get(database, []) if fnmatch.fnmatch(m.name.upper(), pattern.upper())), None
        )

    def maximum(self, rule: MagnetRule, design: MagnetDesign) -> float | None:
        if rule.maximum is None:
            return None
        if rule.maximum == "maximum":
            return design.maximum
        if rule.maximum == "current":
            return design.current
        database, _, pattern = rule.maximum.largest_current.partition("/")
        currents = [
            m.current
            for m in self.rows.get(database, [])
            if m.current is not None and fnmatch.fnmatch(m.name.upper(), pattern.upper())
        ]
        return max(currents, default=None)


def _database(rule: MagnetRule) -> str:
    return rule.in_order.database if rule.in_order is not None else rule.rows[0].partition("/")[0]


def _selects(rule: MagnetRule, lattice: Lattice, placed: PlacedElement) -> bool:
    select = rule.select
    branch = lattice.branch(placed.branch_id).name
    return (
        any(fnmatch.fnmatchcase(branch, b) for b in select.branches)
        and (not select.kinds or placed.kind in select.kinds)
        and (not select.names or any(fnmatch.fnmatchcase(placed.name, n) for n in select.names))
        and (
            not select.definitions
            or any(fnmatch.fnmatchcase(placed.definition.name, d) for d in select.definitions)
        )
    )


def _theirs(rule: MagnetRule, design: MagnetDesign, lattice: Lattice, placed: PlacedElement) -> float | None:
    if rule.check == "current":
        return abs(design.current) if design.current is not None else None
    if rule.check == "scaled" and design.current is not None and design.energy:
        return abs(design.current) * reference("magnets", lattice, placed.branch_id)["pc"] / design.energy
    return None


def _template(text: str, design: MagnetDesign) -> str:
    return text.format(
        name=design.name,
        length_cm=round((design.length or 0.0) * 100),
        aperture_cm=(design.aperture or 0.0) * 100,
        maximum=design.maximum or 0.0,
    )


def _transfer(design: MagnetDesign) -> PolynomialTransfer:
    return PolynomialTransfer(
        coefficients=(0.0, design.per_ampere),
        field_unit=_UNITS[design.kind],
        integrated=design.integrated,
        source=CalibrationSource.DESIGN,
    )


def _current(lattice: Lattice, magnet: CircuitMagnet, transfer: PolynomialTransfer) -> float:
    """A magnet's design current through ``transfer`` (A, its size)."""
    with_design = CircuitMagnet(
        occurrences=magnet.occurrences,
        parameter=magnet.parameter,
        transfer=transfer,
        polarity=magnet.polarity,
    )
    value = design_value(lattice.placement(magnet.occurrences[0]), magnet.parameter)
    return abs(magnet_current(lattice, with_design, value, _WIDE))


def _round_up(value: float, digits: int = 3) -> float:
    """``value`` rounded up to ``digits`` significant digits, for limits people read."""
    if value <= 0:
        return 0.0
    scale = 10.0 ** (math.floor(math.log10(value)) - digits + 1)
    return round(math.ceil(value / scale - 1e-9) * scale, 12)
