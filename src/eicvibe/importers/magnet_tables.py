"""The magnet tables of the EIC's parameter databases, as EICViBE reads them (ADR 0014).

The EIC parameter databases (workbooks) give each magnet type's
coils and aperture, the current its designers computed for its field, and, for some, the most current
it or its supply takes. What makes a magnet's field per ampere is its turns and aperture, by the
formula its designers used:

- a quadrupole's gradient, 2 mu0 N I / r^2 (N turns a pole, r the bore radius);
- a sextupole's, 6 mu0 N I / r^3;
- a solenoid's field, mu0 N I / L (N turns over its length L);
- a dipole's field, 2 mu0 N I / g with N turns a coil around a gap g (the transfer lines' and the
  preinjector's sheets), or mu0 N I / g with N turns in all (the RCS's sheet).

Each reader returns :class:`MagnetDesign` records, one per magnet or type, with its field per ampere
from that formula (the exact mu0: the sheets round it to 1.257 or 1/796178, 3e-4 off), and its
designers' own numbers to check against. Only what a sheet states is read; a corrector whose sheet
gives no coil is left out.

The readers know each workbook's layout. What a machine's workbook holds is given to them, from the
machine's import recipe (``magnets:`` in import.yaml, ADR 0020): its sheets' names, the rows and
headings that name its magnets, and which supply rates which magnet.
"""

import fnmatch
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from .xlsx import read_xlsx

MU0 = 4e-7 * math.pi  # T m / A
GAUSS = 1e-4  # T
CM = 1e-2  # m
GEV = 1e9  # eV
C_LIGHT = 299_792_458.0


@dataclass(frozen=True)
class MagnetDesign:
    """A magnet (or a magnet type) as its designers give it, and its field per ampere."""

    name: str
    """The designers' name, e.g. LTR_QUA07, QF1_L1, Gun1."""
    kind: str
    """dipole, quadrupole, sextupole, solenoid or corrector."""
    per_ampere: float
    """Field per ampere: T/A (dipoles, solenoids), T/m/A, T/m^2/A; T m/A for an integrated one."""
    integrated: bool = False
    field: float | None = None
    """The field it is designed for (T, T/m, ...; T m if integrated), at ``energy``, as tabulated."""
    current: float | None = None
    """The current its designers give for ``field``, A."""
    maximum: float | None = None
    """The most current it takes, A: its supply's rating, or its field at the machine's top energy."""
    energy: float | None = None
    """The beam energy of ``field`` and ``current``, eV."""
    length: float | None = None
    """m"""
    aperture: float | None = None
    """m: a quadrupole's or sextupole's bore radius, a dipole's full gap."""
    note: str = ""
    """Its coil and aperture, in words."""
    record: str = ""
    """Where the workbook gives them: its sheet, and its row's name."""
    maximum_record: str = ""
    """Where the workbook gives ``maximum``, if not in ``record``."""

    @property
    def rated_in(self) -> str:
        return self.maximum_record or self.record


# -- the LTR-RTE transfer line database ---------------------------------------------------------


def read_transfer_line_magnets(path: str | Path, *, sheet: str) -> list[MagnetDesign]:
    """A transfer-line database's dipoles and quadrupoles (layout ``transfer-lines``).

    A row of ``sheet`` gives a magnet's length, full gap, energies, field at the highest energy, turns
    and the current there (``Imax``). Rows without turns (a septum, a kicker, correctors to be
    decided) are left out.
    """
    rows = read_xlsx(path)[sheet]
    out: list[MagnetDesign] = []
    header: list[str] = []
    for row in rows:
        cells = [c.strip() for c in row]
        if cells and cells[0] == "Number":
            header = [c.lower() for c in cells]
            continue
        if not header or len(cells) < 3 or not cells[1]:
            continue
        get = _getter(header, cells)
        turns, gap = get("turns"), get("full gap [cm]")
        if turns is None or gap is None or turns <= 0:
            continue
        name = cells[1]
        emax = get("emax [gev]")
        length = get("traj length[cm]") or get("length [cm]")
        if "b'max [g/cm]" in header:  # a quadrupole: 2 mu0 N / r^2
            r = aperture = gap / 2 * CM
            per_ampere = 2 * MU0 * turns / r**2
            field, kind = (get("b'max [g/cm]") or 0.0) * GAUSS / CM, "quadrupole"
            note = f"{turns:g} turns a pole, {gap:g} cm full gap"
        else:  # a dipole: B = mu0 N I / (g / 2)
            aperture = gap * CM
            per_ampere = 2 * MU0 * turns / aperture
            field, kind = (get("bmax[g]") or 0.0) * GAUSS, "dipole"
            note = f"{turns:g} turns a coil, {gap:g} cm gap"
        current = get("imax [a]")
        out.append(
            MagnetDesign(
                name=name,
                kind=kind,
                per_ampere=per_ampere,
                field=field,
                current=current,
                energy=emax * GEV if emax is not None else None,
                length=length * CM if length is not None else None,
                aperture=aperture,
                note=note,
                record=f"{sheet}/{name}",
            )
        )
    return _told_apart(out)


# -- the preinjector database -------------------------------------------------------------------


def read_preinjector_magnets(
    path: str | Path,
    *,
    sheet: str,
    supplies: str,
    types: Mapping[str, str],
    rated: Mapping[str, str],
    dipole: str,
    skip: Sequence[str] = (),
) -> list[MagnetDesign]:
    """An injector database's dipole, quadrupoles and solenoids, with their supplies' ratings (layout
    ``preinjector``).

    Rows of ``sheet``: quadrupoles' length, half gap (bore radius), gradient (G/cm), the current for it
    and turns a pole; solenoids' length, field (G) and turns, by coil (a bucking pair is two rows, the
    second unnamed: named here after the first, ``W1:2``); the dipole's (the row named ``dipole``) gap
    and the turns of its "ED" coil. Quadrupoles whose names match ``skip`` are left out, as are
    correctors (no coil given).

    Ratings come from the ``supplies`` sheet: a supply type (``types``: the words its row describes its
    magnets with, to the type) takes its model's current ('16V-150A ...'). ``rated`` says which type
    rates which magnets: ``dipole``, ``quadrupole``, or solenoids by name (patterns of the coil's name).
    """
    workbook = read_xlsx(path)
    ratings = _preinjector_ratings(workbook[supplies], types)
    rows = workbook[sheet]
    out: list[MagnetDesign] = []
    for row in rows:
        cells = [c.strip() for c in row] + [""] * 12
        if cells[1] == dipole:  # traj length, H aperture, gap, KinE, angle, ... B, ..., turns (ED)
            gap, turns, field = _number(cells[5]), _number(cells[16]), _number(cells[11])
            per_ampere = 2 * MU0 * turns / (gap * CM)
            out.append(
                MagnetDesign(
                    name=dipole,
                    kind="dipole",
                    per_ampere=per_ampere,
                    field=field * GAUSS,
                    current=_number(cells[15]),
                    maximum=_rating(ratings, rated, "dipole"),
                    length=_number(cells[3]) * CM,
                    aperture=gap * CM,
                    note=f"{turns:g} turns a coil (ED), {gap:g} cm gap",
                    record=f"{sheet}/{dipole}",
                    maximum_record=supplies,
                )
            )
        elif cells[2] == "quad" and not any(fnmatch.fnmatch(cells[1], pattern) for pattern in skip):
            length, radius, gradient = _number(cells[3]), _number(cells[4]), _number(cells[5])
            turns = _number(cells[8])
            out.append(
                MagnetDesign(
                    name=cells[1],
                    kind="quadrupole",
                    per_ampere=2 * MU0 * turns / (radius * CM) ** 2,
                    field=gradient * GAUSS / CM,
                    current=_number(cells[7]),
                    maximum=_rating(ratings, rated, "quadrupole"),
                    length=length * CM,
                    aperture=radius * CM,
                    note=f"{turns:g} turns a pole, {radius:g} cm bore radius",
                    record=f"{sheet}/{cells[1]}",
                    maximum_record=supplies,
                )
            )
    out += _preinjector_solenoids(rows, ratings, rated, sheet, supplies)
    return _told_apart(out)


def _rating(ratings: Mapping[str, float], rated: Mapping[str, str], what: str) -> float | None:
    """The rating of the supply type that rates ``what`` (a kind, or a solenoid coil's name)."""
    for pattern, kind in rated.items():
        if fnmatch.fnmatchcase(what, pattern):
            return ratings.get(kind)
    return None


def _preinjector_solenoids(
    rows, ratings: Mapping[str, float], rated: Mapping[str, str], sheet: str, supplies: str
) -> list[MagnetDesign]:
    out = []
    first = ""
    for row in rows:
        cells = [c.strip() for c in row] + [""] * 10
        if cells[2] != "Solenoid":
            continue
        name = f"{first}:2" if not cells[1] else cells[1]
        first = cells[1] or first
        length, field, turns = _number(cells[3]), _number(cells[5]), _number(cells[8])
        rating = _rating(
            ratings, {k: v for k, v in rated.items() if k not in ("dipole", "quadrupole")}, name.split(":")[0]
        )
        out.append(
            MagnetDesign(
                name=name,
                kind="solenoid",
                per_ampere=MU0 * turns / (length * CM),
                field=field * GAUSS,
                maximum=rating,
                length=length * CM,
                note=f"{turns:g} turns over {length:g} cm",
                record=f"{sheet}/{name}",
                maximum_record=supplies,
            )
        )
    return out


def _preinjector_ratings(rows, types: Mapping[str, str]) -> dict[str, float]:
    """Supply ratings (A) by supply type, from the models' names, e.g. '16V-150A (... Unipolar)'."""
    ratings: dict[str, float] = {}
    for row in rows:
        cells = [c.strip() for c in row]
        if len(cells) < 11:
            continue
        described = cells[1].lower()
        for words, kind in types.items():
            if described.startswith(words):
                model = cells[10]
                try:
                    amperes = float(model.split("-")[1].split("A")[0])
                except IndexError, ValueError:
                    continue
                ratings[kind] = max(ratings.get(kind, 0.0), amperes)
    return ratings


# -- the RCS database ---------------------------------------------------------------------------


def read_rcs_magnets(
    path: str | Path,
    *,
    ramp: str,
    magnets: str,
    families: str,
    quadrupole_turns: float,
    quadrupole_family: str,
    sextupole_family: str,
    corrector: str | Mapping[str, float | str],
) -> list[MagnetDesign]:
    """A synchrotron database's dipole, quadrupole, sextupole and corrector, with their maxima at its
    extraction energy (layout ``rcs``).

    The ramp's sheet (``ramp``) gives the dipole's turns and gap, the quadrupole's bore radius and the
    bending radius (the quadrupole's turns a pole, ``quadrupole_turns``, are in its current formula);
    ``families`` the largest normalized strengths at extraction (K1 of ``quadrupole_family``'s row, K2
    of ``sextupole_family``'s) and the extraction energy; ``magnets`` the sextupole's coil and the
    corrector's, in the block under the heading ``corrector``. A block whose numbers are a picture has
    none to read: then ``corrector`` gives them beside its ``heading``, as ``field`` (T m) and ``current``
    (A).
    """
    workbook = {title.strip(): rows for title, rows in read_xlsx(path).items()}
    ramp_rows, magnet_rows, family_rows = workbook[ramp], workbook[magnets], workbook[families]
    extraction = _labelled(ramp_rows, "Ef=", ramp) * GEV
    rigidity = extraction / C_LIGHT  # T m, as the sheets take E/c
    rho = _labelled(ramp_rows, "Rho=", ramp)
    dipole_turns = _labelled(ramp_rows, "Dipole Turns=", ramp)
    gap = _labelled(ramp_rows, "Dipole Gap [m] = 2G", ramp)
    radius = _labelled(ramp_rows, "Quad Radius[m]", ramp)
    quad_turns = quadrupole_turns
    k1 = _row_value(family_rows, quadrupole_family, 3)
    k2 = _row_value(family_rows, sextupole_family, 4)
    sext_radius = _column(magnet_rows, "Magnet type", "Sextupole", "Inscribed Radius")
    sext_turns = _column(magnet_rows, "Magnet type", "Sextupole", "Number of Turns")
    if isinstance(corrector, str):
        heading = corrector
        corrector_field = _after(magnet_rows, heading, "Integrated Field Strength (Tm)")
        corrector_current = _after(magnet_rows, heading, "Current (A)")
    else:
        heading, corrector_field, corrector_current = (corrector[k] for k in ("heading", "field", "current"))
        _row_cells(magnet_rows, heading)  # the sheet still has it
    dipole = MU0 * dipole_turns / gap
    quadrupole = 2 * MU0 * quad_turns / radius**2
    sext = 6 * MU0 * sext_turns / sext_radius**3
    top = {
        "dipole": rigidity / rho / dipole,
        "quadrupole": k1 * rigidity / quadrupole,
        "sextupole": k2 * rigidity / sext,
    }
    return [
        MagnetDesign(
            name="RCS dipole",
            kind="dipole",
            per_ampere=dipole,
            field=rigidity / rho,
            current=top["dipole"],
            maximum=top["dipole"],
            energy=extraction,
            aperture=gap,
            note=f"{dipole_turns:g} turns in all, {gap * 100:g} cm gap",
            record=ramp,
        ),
        MagnetDesign(
            name="RCS quadrupole",
            kind="quadrupole",
            per_ampere=quadrupole,
            field=k1 * rigidity,
            maximum=top["quadrupole"],
            energy=extraction,
            aperture=radius,
            note=f"{quad_turns:g} turns a pole, {radius * 100:g} cm bore radius; "
            f"K1 {k1:g} at {extraction / GEV:g} GeV at most",
            record=ramp,
            maximum_record=f"{families}/{quadrupole_family}",
        ),
        MagnetDesign(
            name="RCS sextupole",
            kind="sextupole",
            per_ampere=sext,
            field=k2 * rigidity,
            maximum=top["sextupole"],
            energy=extraction,
            aperture=sext_radius,
            note=f"{sext_turns:g} turns a pole, {sext_radius * 100:g} cm bore radius; "
            f"K2 {k2:g} at {extraction / GEV:g} GeV at most",
            record=f"{magnets}/Sextupole",
            maximum_record=f"{families}/{sextupole_family}",
        ),
        MagnetDesign(
            name="RCS corrector",
            kind="corrector",
            per_ampere=corrector_field / corrector_current,
            integrated=True,
            field=corrector_field,
            current=corrector_current,
            maximum=corrector_current,
            note=f"{corrector_field * 1e3:g} mT m at {corrector_current:g} A",
            record=f"{magnets}/{heading}",
        ),
    ]


# -- reading cells ------------------------------------------------------------------------------


def _told_apart(designs: list[MagnetDesign]) -> list[MagnetDesign]:
    """The designs with a record each: the second row of a name is ``sheet/name (2)``."""
    seen: dict[str, int] = {}
    out = []
    for design in designs:
        n = seen[design.record] = seen.get(design.record, 0) + 1
        out.append(replace(design, record=f"{design.record} ({n})") if n > 1 else design)
    return out


def _number(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _getter(header: list[str], cells: list[str]):
    def get(name: str) -> float | None:
        if name not in header:
            return None
        k = header.index(name)
        return _number(cells[k]) if k < len(cells) else None

    return get


def _labelled(rows, label: str, sheet: str) -> float:
    """The number in the first cell right of the first cell reading ``label``."""
    for row in rows:
        for k, cell in enumerate(row):
            if cell.strip() == label:
                for value in row[k + 1 :]:
                    if (number := _number(value)) is not None:
                        return number
    raise ValueError(f"sheet {sheet!r}: no number right of {label!r}")


def _row_cells(rows, first: str) -> list[str]:
    for row in rows:
        if row and row[0].strip().startswith(first):
            return [c.strip() for c in row] + [""] * 12
    raise ValueError(f"no row {first!r}")


def _column(rows, header: str, first: str, title: str) -> float:
    """The number in the column whose title starts with ``title``, in the row starting with ``first``,
    below the header row starting with ``header``."""
    titles: list[str] = []
    for row in rows:
        cells = [c.strip() for c in row]
        if cells and cells[0].startswith(header):
            titles = cells
        elif titles and cells and cells[0].startswith(first):
            k = next((k for k, t in enumerate(titles) if t.startswith(title)), None)
            if k is not None and k < len(cells) and (value := _number(cells[k])) is not None:
                return value
            break
    raise ValueError(f"no {title!r} for {first!r}")


def _row_value(rows, first: str, column: int) -> float:
    value = _number(_row_cells(rows, first)[column])
    if value is None:
        raise ValueError(f"row {first!r}: no number in column {column + 1}")
    return value


def _after(rows, heading: str, label: str) -> float:
    """The number labelled ``label`` in the block below the cell starting with ``heading``."""
    seen = False
    for row in rows:
        cells = [c.strip() for c in row]
        if cells and cells[0].startswith(heading):
            seen = True
        elif seen and cells and cells[0] == label:
            for value in cells[1:]:
                if (number := _number(value)) is not None:
                    return number
    raise ValueError(f"no {label!r} under {heading!r}")
