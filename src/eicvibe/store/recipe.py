"""How a machine folder's lattice files are made from its designers' files: ``import.yaml`` (ADR 0020).

::

    import.yaml   the design files and the branch each makes; how the branches join (forks, septa);
                  corrections to the files and the hardware they leave out (on element definitions);
                  the beams delivered at branch starts, the rings' ramps and the operating modes the
                  designers give; how the naming and device files start; how the design is matched

People write and edit it; ``eicvibe import FOLDER`` (:mod:`eicvibe.importers.machine`) follows it. It
is the one place a machine's description lives outside its other machine files: the package holds no
machine's facts.
"""

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    ValidationError,
    model_validator,
)

from eicvibe.domain.lattice import ElementKind

from .yamlio import FileError, read_yaml

IMPORT_FILE = "import.yaml"
FORMAT = "eicvibe-import 1"


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)


class MarkerAfter(_Model):
    """The marker right after the one placement of an element (by its design name)."""

    marker_after: str


#: An occurrence of a branch: its name, or the marker after an element.
Place = str | MarkerAfter


class BranchSource(_Model):
    """A branch, from one design file."""

    file: str = Field(description="The MAD-X file, relative to the recipe's designs folder")
    kind: Literal["linac", "ring"] = "linac"
    bmad: str | None = Field(None, description="The Bmad design the MAD-X file is staged from")
    end_at: str | None = Field(None, description="Keep the branch through this occurrence")
    start_after: str | None = Field(None, description="Keep the branch from just after this occurrence")
    initial: str | None = Field(
        None, description="A Bmad file whose BEGINNING[...] lines give the branch's TwissP and FloorP"
    )
    energy: PositiveFloat | None = Field(None, description="Total energy, eV, in place of the file's")
    rf_voltage: NonNegativeFloat | None = Field(
        None, description="V over the branch's cavities, shared equally, in place of the file's"
    )


class Fork(_Model):
    """A fork from a branch (at its end, or after or before a place) into another (its start, or a
    place's entrance or exit)."""

    source: str = Field(alias="from")
    after: Place | None = None
    before: Place | None = None
    to: str
    at: Place | None = None
    side: Literal["entrance", "exit"] = "entrance"

    @model_validator(mode="after")
    def _one_position(self):
        if self.after is not None and self.before is not None:
            raise ValueError("a fork goes after a place or before one, not both")
        return self


class Knife(_Model):
    """A septum's plate: its inner face's distance from the stored orbit, and its thickness (m)."""

    inner: PositiveFloat
    thickness: PositiveFloat


Role = Literal["injection", "circulation", "extraction"]


class Septum(_Model):
    """One magnet a ring and its lines pass: the ring's traversal and the lines' (``branch/name``)."""

    name: str
    ring: str
    injection: str | None = None
    extraction: str | None = None
    driven: tuple[Role, ...] = ()
    offset: float = Field(
        description="Where the lines' beams cross its faces, from the stored orbit (m), along each "
        "face's angle; + is outside (x > 0)"
    )
    knife: Knife | None = None
    source: str = ""

    @model_validator(mode="after")
    def _a_line(self):
        if self.injection is None and self.extraction is None:
            raise ValueError(f"septum {self.name}: give its injection or extraction traversal, or both")
        return self


class Connection(_Model):
    """A fork or a septum."""

    fork: Fork | None = None
    septum: Septum | None = None

    @model_validator(mode="after")
    def _exactly_one(self):
        if (self.fork is None) == (self.septum is None):
            raise ValueError("a connection is a fork or a septum")
        return self


class InjectorBranches(_Model):
    main: str
    gun: str
    spin: str


class InjectorShared(_Model):
    gun_dipole: str
    spin_kicker: str


class Preinjector(_Model):
    """An injector line from its engineers' survey and the PARMELA deck that tracked it (ADR 0012):
    its main line, and its gun and spin diagnostic lines (:mod:`eicvibe.importers.preinjector`)."""

    deck: str
    survey: str
    gun_survey: str
    spin_survey: str
    species: str = Field(description="The particle the deck tracks")
    gun_map_voltage: PositiveFloat = Field(
        description="V, of the deck's gun field map at a scale of 1: the deck's scale of it is the "
        "gun's voltage"
    )
    branches: InjectorBranches
    shared: InjectorShared = Field(description="The gun dipole's and the spin kicker's component names")
    ends_at: str = Field(description="The survey's comment on the row where the main line ends")
    capture_cell: tuple[float, float] = Field(
        description="cm: the length of the cell after which the spin survey's first solenoid comes"
    )
    gun_line_solenoid: float = Field(description="T: the gun line's solenoid (its requirements)")
    reused_names: tuple[str, ...] = Field(
        (), description="Main-line names the gun survey uses again for its own elements after the dipole"
    )


class InPlace(_Model):
    """Magnets the machine has in another length than its design files, about their middles, or not at
    all. Nothing else moves: the drifts beside them take the difference."""

    elements: str = Field(description="Element definitions, by name or pattern")
    length: PositiveFloat | None = Field(None, description="m")
    remove: bool = False

    @model_validator(mode="after")
    def _one_change(self):
        if (self.length is not None) == self.remove:
            raise ValueError("in_place gives a length, or remove: true")
        return self


class BeamSource(_Model):
    """A beam delivered at a branch's start, from a PARMELA distribution."""

    parmela: str
    charge: PositiveFloat
    optics: Literal["own", "branch"] = Field(
        "own",
        description="own: the particles as the code left them; branch: carried to the branch's initial "
        "optics (a design that starts from another beam than the one there is)",
    )
    note: str = ""


class ModeStrengths(_Model):
    """Magnets of a branch at the strengths another design file of the same line gives them."""

    branch: str
    names: str = Field(description="The magnets, by name in the branch or a pattern; the file's own names")
    file: str = Field(description="The MAD-X file, relative to the recipe's designs folder")
    bmad: str | None = Field(None, description="The Bmad design the MAD-X file is staged from")


class ModeSource(_Model):
    """An operating mode's settings (settings/<mode>.yaml) from design files: the strengths of a line its
    designers set in another way than in the branch's own file."""

    description: str = ""
    strengths: tuple[ModeStrengths, ...] = Field(min_length=1)


class RampSource(_Model):
    """A ring's ramp from a parameter database's sheets."""

    branch: str
    workbook: str
    energy_sheet: str
    rf_sheet: str
    rf_by: Literal["time", "energy"] = Field(
        "time", description="Read the RF sheet by its times, or by its energies where it is another ramp's"
    )


class SharedSpec(_Model):
    """How a shared magnet is named and powered."""

    home: Role = "circulation"
    driven: tuple[Role, ...] = ()
    abbreviation: str = "sptm"


class Devices(_Model):
    """How the naming and device files start, when a folder has none."""

    areas: dict[str, str] = Field(default_factory=dict, description="EIC area prefix by branch")
    series: dict[str, tuple[ElementKind, ...]] = Field(
        default_factory=dict, description="Kinds wired in series strings, by branch"
    )
    shared: dict[str, SharedSpec] = Field(default_factory=dict)
    abbreviations: tuple[str, ...] = Field((), description="Device abbreviations the repository lacks")


class AtStretch(_Model):
    """Another stretch's optics, at the exit of one of its occurrences."""

    stretch: str
    at: str


Optic = Literal["beta_x", "alpha_x", "beta_y", "alpha_y", "eta_x", "etap_x"]


class MatchTarget(_Model):
    """What a stretch must end with: another stretch's optics at a point (beta, alpha, the horizontal
    dispersion and its slope), the periodic optics of the ring its route enters next, where it lands
    (``periodic``: which of them), the optics it ended with before its step changed the lattice
    (``unchanged``: which of them), or given ones (``optics``: an interface other lines are matched to)."""

    stretch: str | None = None
    at: str | None = None
    periodic: tuple[Optic, ...] | None = None
    unchanged: tuple[Optic, ...] | None = None
    optics: dict[Optic, float] | None = Field(None, min_length=1)

    @model_validator(mode="after")
    def _one_kind(self):
        kinds = [k is not None for k in (self.stretch, self.periodic, self.unchanged, self.optics)]
        if sum(kinds) != 1 or (self.stretch is None) != (self.at is None):
            raise ValueError(
                "a target is {stretch, at}, {periodic: [...]}, {unchanged: [...]} or {optics: {...}}"
            )
        return self


class MatchStretch(_Model):
    """A stretch of one branch along a route: from where the route enters the branch (or just after
    ``after``) to where it leaves it (or ``to``'s exit).

    It starts with the route's own optics where the route starts, or with a stored ring's periodic
    optics where the route leaves that ring (on the line's axis past its patches), or else from
    another stretch (``start``).
    """

    name: str
    route: str
    branch: str
    after: str | None = None
    to: str | None = None
    start: AtStretch | None = None
    target: MatchTarget | None = None
    limit: bool = Field(False, description="Keep beta inside it below the match's limit on its design peak")


class MatchStep(_Model):
    """Quadrupoles varied together so that stretches meet their targets; first, changes to the lattice
    the steps before did not see (``elements``, as the recipe's own), which stay."""

    name: str
    elements: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="Changes to element definitions (a name may be a pattern) before the step matches",
    )
    vary: tuple[str | dict[Literal["stretch"], str], ...] = Field(
        description="Quadrupoles: branch/name (a pattern), or {stretch: NAME}: every one inside it"
    )
    stretches: tuple[MatchStretch, ...]
    beta_limit: PositiveFloat | None = Field(None, description="The largest beta in any of its stretches, m")
    keep_signs: bool | None = Field(None, description="In place of the match's keep_signs, for this step")


class BetaLimit(_Model):
    """A stretch's largest beta: ``factor`` times its design peak along its route, or ``at_least``."""

    factor: PositiveFloat = 1.2
    at_least: PositiveFloat = 100.0


class Matching(_Model):
    """How the design is matched before it is written: steps in order, each from the earlier's values."""

    keep_signs: bool = Field(True, description="Each quadrupole keeps its polarity (a unipolar supply)")
    limit: BetaLimit = Field(default_factory=BetaLimit)
    steps: tuple[MatchStep, ...]


class MagnetDatabase(BaseModel):
    """A parameter database: a workbook, read by its layout's reader with the options given beside it
    (its sheets, and what its layout leaves to the machine: :mod:`eicvibe.importers.magnet_tables`)."""

    model_config = ConfigDict(frozen=True, extra="allow")

    workbook: str
    layout: Literal["transfer-lines", "rcs", "preinjector"]


class MagnetSelect(_Model):
    """The magnets a rule is for: all the conditions given (patterns)."""

    branches: tuple[str, ...] = Field(min_length=1)
    kinds: tuple[ElementKind, ...] = ()
    names: tuple[str, ...] = ()
    definitions: tuple[str, ...] = ()


class InOrder(_Model):
    """The selected magnets in beam order are a database's rows of a kind, in order (only those rated:
    with a maximum), each checked against its field."""

    database: str
    kind: str
    rated: bool = False


class LargestCurrent(_Model):
    largest_current: str = Field(description="database/pattern: the largest current of those rows")


class MagnetRule(_Model):
    """Which database row a magnet is, its transfer function's name and its supply's limit."""

    select: MagnetSelect
    rows: tuple[str, ...] = Field((), description="database/row, the first found; {NAME}: the magnet's name")
    in_order: InOrder | None = None
    transfer: str = Field(description="Its name: {name}, {length_cm} and {aperture_cm} are the row's")
    maximum: Literal["maximum", "current"] | LargestCurrent | None = None
    why: str = ""
    check: Literal["current", "scaled"] | None = None

    @model_validator(mode="after")
    def _rows_or_order(self):
        if bool(self.rows) == (self.in_order is not None):
            raise ValueError("a magnet rule gives rows or in_order")
        return self


class Magnets(_Model):
    """The parameter databases, and the rules that say which row a magnet is (ADR 0014)."""

    databases: dict[str, MagnetDatabase]
    rules: tuple[MagnetRule, ...]


class FloorTie(_Model):
    """Where one element's exit is on the floor, in a frame of the recipe's choosing (a survey's): the
    machine is moved as one body to put it there. Lines that change before it move only their starts."""

    at: str = Field(description="The element, by name, placed once in the machine")
    x: float = Field(0.0, description="m")
    y: float = Field(0.0, description="m")
    z: float = Field(0.0, description="m")
    theta: float = Field(0.0, description="rad, about y (Bmad's)")
    phi: float = Field(0.0, description="rad")
    psi: float = Field(0.0, description="rad")


class Recipe(_Model):
    """A machine folder's ``import.yaml``."""

    format: Literal["eicvibe-import 1"]
    name: str
    designs: str = Field(".", description="The design files' folder, from the recipe's")
    branches: Annotated[dict[str, BranchSource], Field(min_length=1)]
    floor: str | FloorTie | None = Field(
        None,
        description="Where the machine is on the floor: a branch that stays where its design file puts "
        "it (the first branch's start is placed back from it through the connections), or an element's "
        "exit at a given place (the machine moved as one body to put it there). By default the first "
        "branch's start is where its initial file puts it",
    )
    preinjector: Preinjector | None = None
    connections: tuple[Connection, ...] = ()
    elements: dict[str, dict[str, Any]] = Field(default_factory=dict)
    in_place: tuple[InPlace, ...] = ()
    beams: dict[str, BeamSource] = Field(default_factory=dict)
    ramps: dict[str, RampSource] = Field(default_factory=dict)
    modes: dict[str, ModeSource] = Field(default_factory=dict)
    devices: Devices = Field(default_factory=Devices)
    match: Matching | None = None
    magnets: Magnets | None = None


def read_recipe(folder: Path) -> Recipe | None:
    """A machine folder's import.yaml, or None where it has none. Raises FileError where it is not one."""
    path = Path(folder) / IMPORT_FILE
    if not path.is_file():
        return None
    data = read_yaml(path)
    try:
        return Recipe.model_validate(_plain(data))
    except ValidationError as error:
        raise FileError(path, f"not an import recipe: {_problems(error)}") from None


def designs_folder(folder: Path, recipe: Recipe) -> Path:
    """Where a recipe's design files are."""
    return (Path(folder) / recipe.designs).resolve()


def _plain(value: Any) -> Any:
    """ruamel's commented containers and scalars as plain Python."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, str):
        return str(value)
    return value


def _problems(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" if e["loc"] else e["msg"] for e in error.errors()
    )
