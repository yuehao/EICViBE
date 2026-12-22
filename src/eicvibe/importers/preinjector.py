"""An electron injector from its engineers' survey and the PARMELA deck that tracked it (ADR 0012).

The machine's import recipe (``preinjector:`` in import.yaml, ADR 0020) names the files and what
they leave to the machine: the engineers' survey sheets (the main line, and its gun and spin
diagnostic lines), the PARMELA deck, and the beam the deck delivered. The survey gives the
elements, their EIC names and where they are; the deck, element for element at the same positions,
their strengths. Three branches result (named by the recipe):

- the main line: the cathode and the DC gun (an ``EGun`` from the cathode through the survey's first
  drift, where the deck tracks in the gun's field); solenoids (pairs of opposite coils on two
  supplies where the deck has two); the gun dipole; Wien filters; RF cells and travelling-wave
  structures; quadrupoles, steerers and BPMs. It ends at the survey row whose comment the recipe
  names (where it joins the next line).
- the gun diagnostic line: the gun dipole reversed sends the beam to a screen and a Faraday cup. The
  dipole is one magnet, a shared component of both lines.
- the spin diagnostic line: a kicker after the capture cell (the deck's reserved diagnostic bend)
  and a dipole lead to the Mott polarimeter. The kicker is a shared component: off for the main
  line, a bend for this one.

Magnets are given by their fields, as designed (``Bsol``, ``Bn1``; ADR 0012): the beam's energy
along the line, from the gun's 320 keV to 750 MeV, comes from tracking it, not from the lattice.
The reference particle of all three branches is the gun's (the bends at the gun's energy take the
reference field). The gun carries its voltage, its field map's scaled by the deck, and no
frequency: DC. Cavities carry their frequency, the deck's field amplitude times their length as
voltage, and the deck's phase, which is the deck's own and not relative to the beam's arrival; their
``dE_ref`` is 0, the reference staying the gun's (ADR 0023). Steerers are at zero: the deck's values
correct the alignment errors of its run. The Wien filters' crossed electric and magnetic fields are not
represented (drifts tagged ``WIEN_FILTER``). Names the survey does not give are chosen here, with the
survey's own area prefix (the part of its names before the first ``-``).
"""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from eicvibe.domain.lattice import (
    SPECIES,
    BranchKind,
    CavityType,
    ElementKind,
    Lattice,
    LatticeBuilder,
    derived_id,
)
from eicvibe.store.recipe import Preinjector as PreinjectorSpec

from .madx import ImportNote, Severity
from .parmela import DeckElement, read_deck, read_field_maps
from .xlsx import read_xlsx

#: Instruments that are not BPMs, by tag.
SCREEN, FARADAY_CUP, POLARIMETER = "SCREEN", "FARADAY_CUP", "POLARIMETER"
CURRENT_MONITOR = "CURRENT_MONITOR"  # an integrating current transformer (ICT): the bunch's charge

#: Survey and deck positions agree to this, m.
_SAME = 1e-4

GAUSS = 1e-4  # T
GAUSS_PER_CM = 1e-2  # T/m


@dataclass(frozen=True)
class Preinjector:
    """The preinjector's branches and how they were read."""

    lattice: Lattice
    notes: tuple[ImportNote, ...]
    names: dict[tuple[str, str], str]
    """EIC names, by (branch, occurrence name): the survey's, and those chosen here."""
    files: dict[str, Path]
    """Every file read, by role."""
    gun_energy: float
    """The gun's kinetic energy, eV: the reference of every preinjector branch."""


@dataclass
class _Row:
    name: str
    element: str
    s1: float
    s2: float
    phase: float = 0.0
    amp: float = 0.0
    angle: float = 0.0
    theta: float = 0.0
    comment: str = ""
    local: float = 0.0
    """Where it is in its own survey, cm (the spin kicker: from the solenoid that survey starts at)."""


@dataclass
class _Line:
    """A branch being made: its occurrences in order, as (name, definition name, EIC name)."""

    branch: str
    builder: LatticeBuilder
    names: dict[tuple[str, str], str]
    placed: list[str] = field(default_factory=list)

    def add(
        self, name: str, kind: ElementKind, *, eic: str | None = "", length: float = 0.0, **groups
    ) -> str:
        """Place a new element; ``eic`` its EIC name (by default its name; None: named elsewhere, as a
        shared magnet's other traversal is)."""
        definition = f"{self.branch}.{name}"
        tags = groups.pop("tags", ())
        self.builder.define(definition, kind, length=length, tags=tags, **groups)
        occurrence = self.builder.append(self.branch, definition, name=name)
        if eic is not None and kind is not ElementKind.BEGINNING_ELE:
            self.names[(self.branch, name)] = eic or name
        self.placed.append(name)
        return occurrence


def build_preinjector(folder: str | Path, sources: PreinjectorSpec, machine: str) -> Preinjector:
    """The injector's three branches from its survey and deck under the design ``folder``, as the
    recipe's ``sources`` say; ids derived from the ``machine``'s name."""
    folder = Path(folder)
    names_ = sources.branches
    main_name, gun_name, spin_name = names_.main, names_.gun, names_.spin
    deck = read_deck(folder / sources.deck)
    notes: list[ImportNote] = []
    [bend] = [e for e in deck if e.kind == "bend"]
    gun_energy = bend.values[2] * 1e6  # the energy the gun dipole bends: PARMELA's Wr, MeV
    [gun_map] = [m for m in read_field_maps(folder / sources.deck) if m.command == "poisson"]
    gun_voltage = abs(gun_map.values[1]) * sources.gun_map_voltage  # its scale, negative for electrons
    mass = SPECIES[sources.species].mass
    pc = math.sqrt(gun_energy * (gun_energy + 2 * mass))
    reference = {"species_ref": sources.species, "pc_ref": pc}

    counter = iter(range(10**9))
    builder = LatticeBuilder(
        "preinjector", ids=lambda prefix: derived_id(prefix, machine, "preinjector", str(next(counter)))
    )
    names: dict[tuple[str, str], str] = {}
    lines = {b: _Line(b, builder, names) for b in (main_name, gun_name, spin_name)}
    for line in lines.values():
        builder.add_branch(line.branch, BranchKind.LINAC)
        line.add(f"{line.branch}_start", ElementKind.BEGINNING_ELE, ReferenceP=reference)

    main = _survey(folder / sources.survey)
    gun = _survey(folder / sources.gun_survey)
    spin = _spin_survey(folder / sources.spin_survey)
    prefix = main[0].name.split("-")[0]
    kicker = _spin_kicker(main, spin, prefix, sources.capture_cell)
    _main_line(lines[main_name], main, deck, bend, kicker, gun_voltage, notes, prefix, sources.ends_at)

    [dipole] = [r.name for r in main if r.element == "bend"]
    _gun_line(lines[gun_name], gun, bend, dipole, notes, prefix, sources)
    _spin_line(lines[spin_name], spin, kicker, notes, prefix)
    builder.connect_extraction(main_name, gun_name, via=(dipole, dipole), component=sources.shared.gun_dipole)
    builder.connect_extraction(
        main_name, spin_name, via=(kicker.name, kicker.name), component=sources.shared.spin_kicker
    )
    builder.update_element("fork", name=f"{main_name}.fork")  # its own, beside the machine's other forks
    if repeated := [n for n, count in Counter(names.values()).items() if count > 1]:
        raise ValueError(f"preinjector EIC names used twice: {', '.join(repeated)}")
    lattice = builder.build()
    notes.append(
        ImportNote(
            "reference",
            main_name,
            f"every preinjector branch has the gun's reference particle ({gun_energy / 1e3:.2f} keV); "
            "its energy along the line comes from tracking, so its magnets are given by their fields",
        )
    )
    files = {
        "preinjector_deck": folder / sources.deck,
        "preinjector_survey": folder / sources.survey,
        "preinjector_gun_survey": folder / sources.gun_survey,
        "preinjector_spin_survey": folder / sources.spin_survey,
    }
    return Preinjector(lattice, tuple(notes), names, {k: v.resolve() for k, v in files.items()}, gun_energy)


# -- the main line ------------------------------------------------------------------------------


def _main_line(
    line: _Line,
    rows: list[_Row],
    deck: list[DeckElement],
    bend: DeckElement,
    kicker: _Row,
    gun_voltage: float,
    notes: list,
    prefix: str,
    ends_at: str,
) -> None:
    by_start: dict[str, list[DeckElement]] = {}
    for element in deck:
        by_start.setdefault(element.kind, []).append(element)
    done: set[str] = set()
    pending_fringe: _Row | None = None
    gun_next = False
    for k, row in enumerate(rows):
        kind = row.element
        length = _metres(row.s2 - row.s1)
        if kind == "drift":
            if length <= 0:
                continue
            if gun_next:  # the survey's first drift, from the cathode: the deck tracks in the gun's field
                name = row.name.replace(f"{prefix}-dt", f"{prefix}-gun")
                line.add(name, ElementKind.EGUN, length=length, RFP={"voltage": gun_voltage})
                notes.append(
                    ImportNote("renamed", row.name, f"the survey's drift from the cathode is the gun {name}")
                )
                gun_next = False
            elif row.s1 < kicker.s1 < row.s2:  # the spin kicker sits in this drift
                _split_for_kicker(line, row, kicker, prefix)
            else:
                line.add(row.name, ElementKind.DRIFT, length=length)
            if ends_at in row.comment:
                return
        elif kind == "cathode":
            line.add(row.name, ElementKind.MARKER, tags=("CATHODE",))
            gun_next = True
        elif kind == "steerer":
            if (row.name, row.s1) in done:
                continue  # a two-plane steerer is listed once per plane
            done.add((row.name, row.s1))
            line.add(row.name, ElementKind.KICKER)
        elif kind == "bpm":  # a survey may give its BPMs a length (the button's), others none
            line.add(row.name, ElementKind.INSTRUMENT, length=length)
        elif kind == "wien":
            name = row.name
            if not _has_device(name, prefix):  # an EIC name needs device letters
                name = row.name.replace(f"{prefix}-", f"{prefix}-wf")
                notes.append(ImportNote("renamed", row.name, f"the survey's Wien filter is {name} here"))
            line.add(name, ElementKind.DRIFT, length=length, tags=("WIEN_FILTER",))
        elif kind == "solenoid":
            coils = [
                e for e in by_start["solenoid"] if row.s1 / 100 - _SAME <= e.start < row.s2 / 100 - _SAME
            ]
            if len(coils) == 1:
                line.add(
                    row.name,
                    ElementKind.SOLENOID,
                    length=length,
                    SolenoidP={"Bsol": coils[0].values[2] * GAUSS},
                )
            else:  # two coils of opposite field, each on its own supply: append numbers 1 and 2
                for k, (coil, suffix) in enumerate(zip(coils, "ab", strict=True), start=1):
                    line.add(
                        f"{row.name}{suffix}",
                        ElementKind.SOLENOID,
                        eic=f"{row.name}:{k}",
                        length=round(coil.length, 7),
                        SolenoidP={"Bsol": coil.values[2] * GAUSS},
                    )
        elif kind == "bend":
            line.add(row.name, ElementKind.BEND, length=length, BendP=_gun_dipole(row, bend, main=True))
        elif kind == "quad" and length == 0.0:
            name = row.name.replace(f"{prefix}-", f"{prefix}-qc")
            line.add(name, ElementKind.MULTIPOLE, tags=("QUAD_CORRECTOR",))
            notes.append(ImportNote("renamed", row.name, f"the survey's quadrupole corrector is {name} here"))
        elif kind == "quad":
            [quad] = [e for e in by_start["quad"] if abs(e.start - row.s1 / 100) < _SAME]
            # PARMELA's gradient focuses the tracked electrons horizontally when positive: their
            # field gradient is the opposite (the deck's comments give QF gradients as negative).
            line.add(
                row.name,
                ElementKind.QUADRUPOLE,
                length=length,
                MagneticMultipoleP={"Bn1": -quad.values[2] * GAUSS_PER_CM},
            )
        elif kind == "cell":
            if k + 1 < len(rows) and rows[k + 1].element == "trwave":
                pending_fringe = row  # the input coupler's field, part of the structure that follows
                continue
            [cell] = [e for e in by_start["cell"] if abs(e.start - row.s1 / 100) < _SAME]
            line.add(
                row.name, ElementKind.RFCAVITY, length=length,
                RFP={"frequency": cell.values[-1] * 1e6, "voltage": cell.values[3] * 1e6 * length,
                     "phase": _phase(cell.values[2]), "cavity_type": CavityType.STANDING_WAVE,
                     "dE_ref": 0.0},
            )  # fmt: skip
        elif kind == "trwave":
            # A structure is its input coupler's cell (a survey row of its own, or part of this one)
            # and the travelling-wave cells after it: the deck's TRWAVE elements are its active length.
            start = pending_fringe.s1 if pending_fringe else row.s1
            cells = [e for e in by_start["trwave"] if row.s1 / 100 - _SAME <= e.start < row.s2 / 100 - _SAME]
            first = cells[0]
            active = round(cells[-1].end - first.start, 7)
            line.add(
                row.name, ElementKind.RFCAVITY, length=_metres(row.s2 - start),
                RFP={"frequency": first.values[6] * 1e6, "voltage": first.values[3] * 1e6 * active,
                     "phase": _phase(first.values[2]), "cavity_type": CavityType.TRAVELING_WAVE,
                     "L_active": active, "dE_ref": 0.0},
            )  # fmt: skip
            pending_fringe = None
        else:
            notes.append(
                ImportNote(
                    "skipped", row.name, f"a survey {row.element!r} is not represented", Severity.WARNING
                )
            )
    raise ValueError(f"the survey has no row whose comment says {ends_at!r}, where the line ends")


def _gun_dipole(row: _Row, bend: DeckElement, *, main: bool) -> dict:
    """The gun dipole for the main line (bending to +x: a negative PALS angle) or, reversed, for
    the diagnostic line. Its iron is the same either way, so are its pole faces (e1, e2 of the main
    line), which the floor geometry matches where the two lines meet."""
    angle = math.radians(bend.values[3])
    faces = -math.radians(bend.values[4]), -math.radians(bend.values[5])
    return {"angle_ref": -angle if main else angle, "e1": faces[0], "e2": faces[1]}


def _split_for_kicker(line: _Line, row: _Row, kicker: _Row, prefix: str) -> None:
    """The drift the spin kicker sits in, as drift, kicker (off: the main beam passes), drift."""
    line.add(f"{prefix}-dt{round(kicker.s1)}", ElementKind.DRIFT, length=_metres(kicker.s1 - row.s1))
    line.add(kicker.name, ElementKind.KICKER, length=_metres(kicker.s2 - kicker.s1), tags=("PULSED",))
    line.add(row.name, ElementKind.DRIFT, length=_metres(row.s2 - kicker.s2))


# -- the diagnostic lines -----------------------------------------------------------------------


def _gun_line(
    line: _Line,
    rows: list[_Row],
    bend: DeckElement,
    dipole: str,
    notes: list,
    prefix: str,
    sources: PreinjectorSpec,
) -> None:
    """From the gun dipole (the main line's ``dipole``), reversed, to the Faraday cup; the rows before it
    are the main line's. Its survey's names take the main survey's area prefix where they have another
    (a side survey not renamed with the main one)."""
    start = next(k for k, r in enumerate(rows) if r.element == "bend")
    seen: set[tuple[str, float]] = set()
    chosen: list[str] = []
    foreign: set[str] = set()
    for row in rows[start:]:
        kind, length = row.element, _metres(row.s2 - row.s1)
        given = row.name
        area, dash, rest = given.partition("-")
        if dash and area != prefix:
            foreign.add(area)
            row = _Row(**{**row.__dict__, "name": f"{prefix}-{rest}"})
        reused = given in sources.reused_names or row.name in sources.reused_names
        eic = row.name if not reused else f"{row.name}:2"
        if eic != row.name:
            chosen.append(eic)
        if kind == "bend":  # the gun dipole, named at its main-line traversal
            line.add(
                dipole, ElementKind.BEND, eic=None, length=length, BendP=_gun_dipole(row, bend, main=False)
            )
        elif kind == "drift":
            if length > 0:
                line.add(row.name, ElementKind.DRIFT, length=length)
        elif kind == "steerer":
            if (row.name, row.s1) in seen:
                continue
            seen.add((row.name, row.s1))
            line.add(row.name, ElementKind.KICKER, eic=eic, length=length)
        elif kind == "quad":
            line.add(row.name, ElementKind.MULTIPOLE, length=length, tags=("QUAD_CORRECTOR",))
        elif kind == "bpm":
            line.add(row.name, ElementKind.INSTRUMENT, length=length)
        elif kind == "solenoid":  # the gun line's own solenoid, at its requirements' field
            line.add(
                row.name, ElementKind.SOLENOID, length=length, SolenoidP={"Bsol": sources.gun_line_solenoid}
            )
        elif kind == "yag":
            chosen.append(name := _with_device(row.name, prefix, "yag"))
            line.add(name, ElementKind.INSTRUMENT, length=length, tags=(SCREEN,))
        elif kind == "ict":
            chosen.append(name := _with_device(row.name, prefix, "ict"))
            line.add(name, ElementKind.INSTRUMENT, length=length, tags=(CURRENT_MONITOR,))
        elif kind == "valve":
            chosen.append(eic := _with_device(row.name, prefix, "vlv"))
            line.add(f"{row.name}-valve", ElementKind.MARKER, eic=eic, tags=("VALVE",))
        elif kind in ("faraday cup", "faraday"):
            chosen.append(eic := _with_device(row.name, prefix, "fc"))
            line.add(f"{row.name}-fc", ElementKind.INSTRUMENT, eic=eic, length=length, tags=(FARADAY_CUP,))
        else:  # kept as a drift, so that what follows stays where the survey puts it
            if length > 0:
                line.add(row.name, ElementKind.DRIFT, length=length)
            notes.append(
                ImportNote(
                    "skipped", row.name, f"a gun-line {row.element!r} is not represented", Severity.WARNING
                )
            )
    if foreign:
        notes.append(
            ImportNote(
                "renamed",
                line.branch,
                f"the gun survey's names in area {', '.join(sorted(foreign))} take the "
                f"main survey's, {prefix}",
            )
        )
    notes.append(
        ImportNote("names", line.branch, f"the gun line's {', '.join(chosen)}: the survey names them like "
                   "main-line elements, or without device letters")
    )  # fmt: skip


def _spin_line(line: _Line, rows: list[_Row], kicker: _Row, notes: list, prefix: str) -> None:
    """From the spin kicker, on (15 degrees), to the Mott polarimeter. Names are chosen here: the
    survey gives none; each is the main line's position (cm) where it is."""
    origin = kicker.s1 - kicker.local
    start = next(k for k, r in enumerate(rows) if r.element == "kicker")
    end = rows[start].s1
    gaps = []
    for row in rows[start:]:
        if row.s1 > end + _SAME * 100:  # the survey leaves a space without a row: a drift
            gaps.append(f"{end:g} to {row.s1:g} cm")
            line.add(f"{prefix}-dt{round(origin + row.s1)}", ElementKind.DRIFT, length=_metres(row.s1 - end))
        end = max(end, row.s2)
        kind, length = row.element, _metres(row.s2 - row.s1)
        at = round(origin + row.s2)
        if kind == "kicker":  # named at its main-line traversal
            line.add(
                kicker.name,
                ElementKind.BEND,
                eic=None,
                length=length,
                BendP={"angle_ref": -math.radians(row.angle)},
            )
        elif kind == "dipole":
            line.add(
                f"{prefix}-d{at}",
                ElementKind.BEND,
                length=length,
                BendP={"angle_ref": -math.radians(row.angle)},
            )
        elif kind == "drift" and length > 0:
            line.add(f"{prefix}-dt{at}", ElementKind.DRIFT, length=length)
        elif kind == "steer":
            line.add(f"{prefix}-thv{at}", ElementKind.KICKER, length=length)
        elif kind == "quad":
            line.add(f"{prefix}-q{at}", ElementKind.QUADRUPOLE, length=length)
        elif kind == "mott":
            line.add(f"{prefix}-mott{at}", ElementKind.INSTRUMENT, length=length, tags=(POLARIMETER,))
        else:
            if length > 0:
                line.add(f"{prefix}-dt{at}", ElementKind.DRIFT, length=length)
            notes.append(
                ImportNote(
                    "skipped",
                    line.branch,
                    f"a spin-line {row.element!r} is not represented",
                    Severity.WARNING,
                )
            )
    if gaps:
        notes.append(
            ImportNote(
                "gaps",
                line.branch,
                f"the spin survey has no rows from {', '.join(gaps)}: drifts there",
                Severity.WARNING,
            )
        )
    notes.append(
        ImportNote("names", line.branch, "the spin line's elements are unnamed in its survey: their names "
                   "here "
                   "are temporary, from the main line's position (cm)", Severity.WARNING)
    )  # fmt: skip
    notes.append(
        ImportNote("energy", line.branch, "the spin line's energy is not in the design files: its bends "
                   "take the "
                   "gun's reference field (the capture cell before it runs near -90 degrees, bunching)",
                   Severity.WARNING)
    )  # fmt: skip


def _spin_kicker(main: list[_Row], spin: list[_Row], prefix: str, capture_cell: tuple[float, float]) -> _Row:
    """Where the spin kicker is on the main line: the spin survey starts at a main-line solenoid
    (the one after the capture cell, the cell whose length in cm is within ``capture_cell``, where the
    deck reserves a diagnostic bend)."""
    [kick] = [r for r in spin if r.element == "kicker"]
    solenoids = [r for r in main if r.element == "solenoid"]
    low, high = capture_cell
    capture = next((r for r in main if r.element == "cell" and low <= r.s2 - r.s1 <= high), None)
    if capture is None:
        raise ValueError(
            f"the survey has no cell {low:g} to {high:g} cm long: no capture cell for the spin kicker"
        )
    home = next(r for r in solenoids if r.s1 > capture.s2)
    s1, s2 = home.s1 + kick.s1, home.s1 + kick.s2
    return _Row(f"{prefix}-spk{round(s2)}", "kicker", s1, s2, angle=kick.angle, local=kick.s1)


# -- the survey sheets ----------------------------------------------------------------------------


def _survey(path: Path) -> list[_Row]:
    """Rows of an engineers' survey sheet (n, naming, s1 cm, element, s2 cm, ds, phase, amp, angle, X,
    Y, Z, theta, comment)."""
    [sheet, *_] = read_xlsx(path).values()
    rows = []
    for cells in sheet[1:]:
        if len(cells) < 5 or not cells[1]:
            continue
        rows.append(
            _Row(
                name=cells[1].strip(),
                element=cells[3].strip().lower(),
                s1=float(cells[2]),
                s2=float(cells[4]),
                phase=_float(cells, 6),
                amp=_float(cells, 7),
                angle=_float(cells, 8),
                theta=_float(cells, 12),
                comment=cells[13] if len(cells) > 13 else "",
            )
        )
    return rows


def _spin_survey(path: Path) -> list[_Row]:
    """Rows of the spin diagnostic survey (its columns s1, element, s2 and theta found by their headings;
    cm and degrees), its bends' angles from the change of theta (a row without one keeps the last)."""
    [sheet, *_] = read_xlsx(path).values()
    header = [cell.strip().lower() for cell in sheet[0]]

    def column(start: str) -> int:
        found = [k for k, title in enumerate(header) if title.startswith(start)]
        if not found:
            raise ValueError(f"{path.name}: no column headed {start!r} in {sheet[0]}")
        return found[0]

    s1, element, s2, theta_at = column("s1"), column("element"), column("s2"), column("theta")
    rows, theta = [], 0.0
    for cells in sheet[1:]:
        if len(cells) <= max(s1, element, s2) or not cells[element].strip():
            continue
        new_theta = _float(cells, theta_at) if theta_at < len(cells) and cells[theta_at] != "" else theta
        rows.append(
            _Row(
                cells[1].strip() if element > 1 else "",
                cells[element].strip().lower(),
                float(cells[s1]),
                float(cells[s2]),
                angle=new_theta - theta,
                theta=new_theta,
            )
        )
        theta = new_theta
    return rows


def _has_device(name: str, prefix: str) -> bool:
    """Whether a survey name has device letters after its area prefix (``pre-wien255``, not ``pre-255``)."""
    return name.removeprefix(f"{prefix}-")[:1].isalpha()


def _with_device(name: str, prefix: str, device: str) -> str:
    """A survey name with ``device``'s letters after its area prefix where it has none."""
    return name if _has_device(name, prefix) else f"{prefix}-{device}{name.removeprefix(f'{prefix}-')}"


def _phase(degrees: float) -> float:
    """A deck's RF phase in rad, within (-pi, pi]: the deck adds whole turns where its optimizer went."""
    return math.remainder(math.radians(degrees), 2 * math.pi)


def _metres(cm: float) -> float:
    """A survey length (cm) in metres, to the survey's precision (0.1 µm)."""
    return round(cm / 100.0, 7)


def _float(cells: Sequence[str], k: int) -> float:
    try:
        return float(cells[k]) if k < len(cells) and cells[k] != "" else 0.0
    except ValueError:
        return 0.0
