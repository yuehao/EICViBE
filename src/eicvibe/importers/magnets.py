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

What people put in the power file since is kept, and reported: a circuit whose transfer function is
measured, or a service's, stays as it is, and so do limits that are neither the ones a folder starts
with (:func:`~.machine.describe`) nor the databases' (unless asked for the databases': ``limits``).

Each transfer function and limit says which row it is from (``from``, ``limits_from``), its database a
source of the machine folder's ``sources.yaml`` under the recipe's name for it (ADR 0024).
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
from eicvibe.store import FileError, Machine, edited, load_machine
from eicvibe.store.device_files import CircuitSetting, power_entries, set_supplies
from eicvibe.store.recipe import IMPORT_FILE, MagnetRule, Recipe, designs_folder, read_recipe
from eicvibe.store.sources import take_from

from .machine import describe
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
#: Sources of transfer functions the databases' never replace.
_MEASURED = ("measured", "service")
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
    limits_from: str | None = None
    """The database's record that gives them; None where they are assumed."""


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
    measured: dict[str, list[str]] = field(default_factory=dict)
    """The power file's measured transfer functions (and a service's), never replaced, each with the
    circuits the databases know that keep it, and their limits."""
    limits: list[str] = field(default_factory=list)
    """Limits people set that stay, each with what the databases give: in words."""
    databases: dict[str, Path] = field(default_factory=dict)
    """The workbooks, by the recipe's names."""


def magnet_plan(machine: Machine, recipe: Recipe, *, limits: bool = False) -> MagnetPlan:
    """The transfer functions and limits the recipe's databases and rules give the machine's supplies.

    What people measured stays, and so do the limits they set, unless ``limits`` (see the module).
    """
    if recipe.magnets is None:
        raise ValueError("the import recipe has no magnets")
    chooser = _Chooser(machine.lattice, designs_folder(machine.folder, recipe), recipe)
    entries, library = power_entries(machine.folder)
    plan = MagnetPlan(
        measured={name: [] for name, source in library.items() if source in _MEASURED},
        databases=chooser.workbooks,
    )
    lattice = machine.lattice
    first = {  # the limits a folder starts with
        (s.key, c.plane): tuple(c.limits) for s in describe(lattice, recipe).supplies for c in s.circuits
    }
    for supply in machine.description.supplies:
        for circuit in supply.circuits:
            placed = lattice.placement(circuit.magnets[0].occurrences[0])
            choice = chooser.choose(placed, circuit.magnets[0].parameter)
            if choice is None:
                if chooser.covers(placed) and supply.key not in plan.left:
                    plan.left.append(supply.key)
                continue
            rule, database, design = choice
            name = _template(rule.transfer, design)
            where = supply.key if circuit.plane is None else f"{supply.key} {circuit.plane}"
            have = entries[supply.key, circuit.plane]
            if have.source in _MEASURED:
                plan.measured.setdefault(have.transfer or f"{where}'s own", []).append(where)
                continue
            if name not in plan.transfers:
                plan.transfers[name] = (_transfer(design, f"{database}#{design.record}"), design.note)
            transfer = plan.transfers[name][0]
            ours = max(_current(lattice, m, transfer) for m in circuit.magnets)
            theirs = _theirs(rule, design, lattice, placed)
            branch = lattice.branch(placed.branch_id).name
            if theirs is not None:
                plan.checks.append(Check(f"{branch}/{placed.name}", ours, theirs, design.name))
            (maximum, limits_from), why = chooser.maximum(rule, database, design), _template(rule.why, design)
            if maximum is None:
                maximum = 2.0 * max(ours, theirs or 0.0)
                why = "twice its design current" if ours else "twice its designers' current"
            top = _round_up(maximum)
            given = (-top if circuit.limits[0] < 0 else 0.0, top)
            started = have.source == "placeholder" and have.limits == first.get((supply.key, circuit.plane))
            if have.limits != given and not started and not limits:
                plan.limits.append(
                    f"{where}: [{have.limits[0]:g}, {have.limits[1]:g}] A; the databases give "
                    f"[{given[0]:g}, {given[1]:g}] ({why})"
                )
                given, why, limits_from = have.limits, "as the power file has them", have.limits_from
            plan.assignments.append(Assignment(supply.key, circuit.plane, name, given, why, limits_from))
    return plan


def apply_magnets(
    folder: str | Path, recipe: Recipe | None = None, *, limits: bool = False
) -> tuple[Path, MagnetPlan]:
    """Give a machine folder's supplies the transfer functions and limits its recipe's databases give,
    in its power file, in place, and name the databases in its sources file (nothing else changes; what
    people measured or set is kept: :func:`magnet_plan`). Returns the power file and the plan."""
    folder = Path(folder)
    recipe = recipe or read_recipe(folder)
    plan = magnet_plan(load_machine(folder), recipe, limits=limits)
    transfers = {name: given for name, given in plan.transfers.items() if name not in plan.measured}
    circuits = {
        (a.supply, a.plane): CircuitSetting(a.transfer, a.limits, a.limits_from) for a in plan.assignments
    }
    with edited(folder) as draft:
        path = set_supplies(draft, transfers, circuits).relative_to(draft)
        take_from(draft, plan.databases, home=folder)
    return folder / path, plan


def magnets_report(plan: MagnetPlan) -> list[str]:
    lines = [f"{len(plan.assignments)} circuits, {len(plan.transfers)} transfer functions"]
    for name, (transfer, note) in plan.transfers.items():
        if name not in plan.measured:
            per_ampere = f"{transfer.coefficients[1]:.6g} {transfer.field_unit}/A"
            lines.append(f"  {name}: {per_ampere} ({note}; {transfer.origin})")
    differ = [c for c in plan.checks if c.difference > 2e-3]
    lines.append(
        f"design currents against the databases': {len(plan.checks) - len(differ)} agree to 2e-3, "
        f"{len(differ)} differ:"
    )
    lines += [f"  {c.magnet}: {c.ours:.4g} A, the database's {c.note} {c.theirs:.4g} A" for c in differ]
    lines.append(f"{len(plan.left)} supplies keep their placeholders (no row in the databases)")
    for name, circuits in plan.measured.items():
        if circuits:
            some = ", ".join(circuits[:3]) + (", ..." if len(circuits) > 3 else "")
            lines.append(f"{name} is measured: {len(circuits)} circuits keep it and their limits ({some})")
    if plan.limits:
        lines.append(f"{len(plan.limits)} circuits keep the limits people set (--limits: the databases'):")
        lines += [f"  {kept}" for kept in plan.limits]
    return lines


class _Chooser:
    """The recipe's databases, read, and which of their rows a magnet is."""

    def __init__(self, lattice: Lattice, designs: Path, recipe: Recipe) -> None:
        self.lattice = lattice
        self.rules = recipe.magnets.rules
        self.rows: dict[str, list[MagnetDesign]] = {}
        self.workbooks: dict[str, Path] = {}
        for key, database in recipe.magnets.databases.items():
            path = designs / database.workbook
            if not path.is_file():
                raise FileError(path, f"no such workbook; {IMPORT_FILE} gives it as magnets database {key}")
            self.workbooks[key] = path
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

    def choose(self, placed: PlacedElement, parameter: str) -> tuple[MagnetRule, str, MagnetDesign] | None:
        """The rule that gives a magnet its row, the row's database and the row."""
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
                return rule, rule.in_order.database, design
            for pattern in rule.rows:
                design = self._row(
                    pattern.replace("{NAME}", placed.name.upper()).replace("{name}", placed.name)
                )
                if design is not None:
                    return rule, pattern.partition("/")[0], design
        return None

    def _row(self, where: str) -> MagnetDesign | None:
        database, _, pattern = where.partition("/")
        return next(
            (m for m in self.rows.get(database, []) if fnmatch.fnmatch(m.name.upper(), pattern.upper())), None
        )

    def maximum(
        self, rule: MagnetRule, database: str, design: MagnetDesign
    ) -> tuple[float | None, str | None]:
        """The most current a magnet's supply takes, and the record that gives it."""
        if rule.maximum in ("maximum", "current"):
            most, record = design.maximum, design.rated_in
            if rule.maximum == "current":
                most, record = design.current, design.record
            return most, f"{database}#{record}" if most is not None else None
        if rule.maximum is None:
            return None, None
        database, _, pattern = rule.maximum.largest_current.partition("/")
        rows = [
            m
            for m in self.rows.get(database, [])
            if m.current is not None and fnmatch.fnmatch(m.name.upper(), pattern.upper())
        ]
        if not rows:
            return None, None
        largest = max(rows, key=lambda m: m.current)
        return largest.current, f"{database}#{largest.record}"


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


def _transfer(design: MagnetDesign, origin: str) -> PolynomialTransfer:
    return PolynomialTransfer(
        coefficients=(0.0, design.per_ampere),
        field_unit=_UNITS[design.kind],
        integrated=design.integrated,
        source=CalibrationSource.DESIGN,
        origin=origin,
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
