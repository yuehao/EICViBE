"""Commissioning tasks: one simulation each, as a script runs it (``tasks/<name>.yaml``, ADR 0021).

::

    tasks/<name>.yaml   what is simulated (transport, ring or ramp), where the beam goes, the beam it
                        starts with, how bunches come into a ring and leave it, what happens on which
                        turn, the engine and the errors, and how the diagnostics are kept

The machine folder's layout (the lattice, devices and routes) says what the machine is, for the viewer
and for the real machine's readings; a task says what one simulation of it does, explicitly: nothing
about it is worked out from the layout's routes. People write them; ``eicvibe-virtual task FOLDER NAME``
(:mod:`eicvibe.virtual.tasks`) runs one, and so does a notebook.
"""

import fnmatch
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    ValidationError,
    model_validator,
)

from eicvibe.domain.lattice import ElementKind, Lattice
from eicvibe.domain.machine import MachineDescription

from .recipe import _plain
from .yamlio import FileError, read_yaml

TASKS_DIR = "tasks"


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)


class TaskPath(_Model):
    """Branches in beam order, one pass; ``stored``, ``turns`` and ``accelerated`` as in routes.yaml, but
    stated by the task (a ring the beam is stored in, goes round, is accelerated in)."""

    branches: tuple[str, ...] = Field(min_length=1)
    stored: tuple[str, ...] = ()
    turns: dict[str, int] = Field(default_factory=dict)
    accelerated: tuple[str, ...] = ()


class TaskJitter(_Model):
    """The injected bunches' centroid, shot to shot, rms (m, rad, relative); none unless given."""

    x: NonNegativeFloat = 0.0
    px: NonNegativeFloat = 0.0
    y: NonNegativeFloat = 0.0
    py: NonNegativeFloat = 0.0
    delta: NonNegativeFloat = 0.0
    seed: int = 3


class TaskBeam(_Model):
    """The beam a task starts with: a delivered beam (``beams/<name>``, sampled), another task's output
    (its latest run's, where this task's path starts), or a Gaussian matched where it starts."""

    delivered: str | None = Field(None, description="A beam file of the machine folder: beams/<name>")
    source: str | None = Field(
        None, alias="from", description="A task whose latest run's output it starts with"
    )
    particles: PositiveInt = 100
    charge: PositiveFloat | None = Field(
        None, description="C, each bunch's; by default the delivered beam's (or the task's), else 1 nC"
    )
    emittance_x: NonNegativeFloat = 1e-8
    emittance_y: NonNegativeFloat = 1e-9
    sigma_delta: NonNegativeFloat = 5e-4
    sigma_zeta: NonNegativeFloat = 5e-3
    seed: int = 1
    jitter: TaskJitter = Field(default_factory=TaskJitter)

    @model_validator(mode="after")
    def _one_source(self):
        if self.delivered is not None and self.source is not None:
            raise ValueError("a beam is delivered or another task's, not both")
        return self


class TaskInjection(_Model):
    """How bunches come into a ring: down these lines (beam order, up to the ring), on the injection
    program of a pulse file."""

    path: tuple[str, ...] = Field(min_length=1)
    pulses: str = Field(description="pulses/<name>.yaml: its injection program")


class TaskExtraction(_Model):
    """How the stored bunch leaves: into this line, on the extraction program of a pulse file."""

    into: str
    pulses: str = Field(description="pulses/<name>.yaml: its extraction program")


class TaskEvent(_Model):
    """What happens before a turn: a bunch injected or extracted, the ramp started, a kick (rad)."""

    turn: int = Field(ge=0)
    do: Literal["inject", "extract", "ramp", "kick"]
    x: float = 0.0
    y: float = 0.0


class BpmRequest(_Model):
    """What a task asks of some BPMs (ADR 0022): one of the acquisitions they offer (devices/diagnostics),
    and how many of its readings to keep, at most what their buffers keep (by default all of it)."""

    select: Literal["all"] | tuple[str, ...] = Field("all", description="branch/name patterns, or all")
    acquisition: str
    readings: PositiveInt | None = None


class TaskDiagnostics(_Model):
    """How the BPMs' readings are kept: what it asks of which BPMs (none: every BPM turn by turn, as the
    run's defaults), the turn-by-turn buffer then, the slow orbit's period (s of wall clock; 0: a
    sample per engine call), and the captures and averages exported, in which format."""

    bpms: tuple[BpmRequest, ...] = ()
    buffer_turns: PositiveInt = 4096
    slow_period: NonNegativeFloat = 1.0
    export: Literal["hdf5", "sdds", "none"] = "hdf5"


class Task(_Model):
    """A commissioning task (see the module)."""

    kind: Literal["transport", "ring", "ramp"]
    description: str = ""
    engine: str | None = None
    fidelity: Literal["fast", "standard", "precise"] = "standard"
    effects: tuple[str, ...] | None = Field(
        None,
        description="ring, ramp: what acts besides the lattice (longitudinal, radiation_damping, "
        "quantum_excitation); by default the RF, and synchrotron radiation for electrons and positrons "
        "(not protons or ions), whether the ring ramps or not. [longitudinal] turns the radiation off",
    )
    mode: str | None = Field(
        None,
        description="An operating mode's settings: settings/<mode>.yaml, or design (the lattice's own); by "
        "default the mode of the routes through its branches, where they have the same one",
    )
    errors: str | None = Field(None, description="An error spec (YAML), relative to the machine folder")
    path: TaskPath | None = Field(None, description="transport: the branches the shots go along")
    shots: PositiveInt | None = Field(None, description="transport: how many")
    rate: PositiveFloat = Field(2.0, description="transport: shots a second, at most")
    ring: str | None = Field(None, description="ring, ramp: the ring")
    turns: PositiveInt | None = Field(None, description="ring, ramp: how many")
    beam: TaskBeam = Field(default_factory=TaskBeam)
    injection: TaskInjection | None = None
    extraction: TaskExtraction | None = None
    ramp: str | None = Field(None, description="ramp: the ramp profile, ramps/<name>")
    events: tuple[TaskEvent, ...] = ()
    diagnostics: TaskDiagnostics = Field(default_factory=TaskDiagnostics)

    @model_validator(mode="after")
    def _complete(self):
        if self.kind == "transport":
            if self.path is None or self.shots is None:
                raise ValueError("a transport task gives its path and its shots")
            if self.ring or self.injection or self.extraction or self.ramp or self.events:
                raise ValueError("a transport task has no ring, injection, extraction, ramp or events")
        else:
            if self.ring is None or self.turns is None:
                raise ValueError(f"a {self.kind} task gives its ring and its turns")
            if self.path is not None or self.shots is not None:
                raise ValueError(f"a {self.kind} task has no path or shots: its beam comes by `injection`")
            if (self.kind == "ramp") != (self.ramp is not None):
                raise ValueError("a ramp task names its ramp profile, and only a ramp task does")
            if (self.beam.delivered or self.beam.source) and self.injection is None:
                raise ValueError(
                    f"a {self.kind} task's delivered beam comes by its `injection`, which it does not give"
                )
            if self.injection and self.extraction and self.injection.pulses != self.extraction.pulses:
                raise ValueError("a ring's injection and extraction are programs of one pulse file")
            if any(e.do == "extract" for e in self.events) and self.extraction is None:
                raise ValueError("an extract event needs the task's extraction")
            if any(e.do == "ramp" for e in self.events) and self.kind != "ramp":
                raise ValueError("a ramp event is a ramp task's")
        return self

    @property
    def branches(self) -> tuple[str, ...]:
        """Every branch it names, its beam's way through them: its path, or its ring and the lines its beam
        comes by and leaves into."""
        named = [*(self.path.branches if self.path else ())]
        named += self.injection.path if self.injection else ()
        named += [self.ring] if self.ring else []
        named += [self.extraction.into] if self.extraction else []
        return tuple(dict.fromkeys(named))


#: What a BPM whose electronics declare nothing offers: every turn, as many as the run keeps.
UNDECLARED = "turn-by-turn"


@dataclass(frozen=True)
class Requested:
    """A request resolved: the acquisition (its readings averaging ``turns`` turns, ``readings`` kept, its
    ``resolution`` or None) and the BPMs asked of it, by occurrence id, in beam order."""

    acquisition: str
    turns: int
    readings: int | None
    resolution: float | None
    occurrences: tuple[str, ...]


def task_bpms(task: Task, lattice: Lattice, description: MachineDescription) -> list[Requested]:
    """What a task asks of which BPMs, checked against what they offer (ADR 0022). The BPMs are those of
    its ring, or of its path's branches: the diagnostics file's, or every instrument where it has none.
    Requests for one acquisition by BPMs that offer it differently (other turns, other resolution) come
    apart, one each. Raises ValueError for a BPM that does not offer the acquisition, or keeps fewer
    readings than asked."""
    branches = [task.ring] if task.ring else list(task.path.branches if task.path else ())
    ids = {lattice.layout(b).id for b in branches if b in {x.name for x in lattice.branches}}
    declared = {b.occurrence: b for b in description.bpms}
    candidates = [
        p
        for branch in branches
        if branch in {x.name for x in lattice.branches}
        for p in lattice.layout(branch).placements
        if (p.id in declared if declared else p.kind is ElementKind.INSTRUMENT) and p.branch_id in ids
    ]
    found: list[Requested] = []
    for request in task.diagnostics.bpms:
        chosen = [
            p
            for p in candidates
            if request.select == "all"
            or any(
                fnmatch.fnmatchcase(f"{lattice.branch(p.branch_id).name}/{p.name}", s) for s in request.select
            )
        ]
        if not chosen:
            raise ValueError(f"no BPM of {', '.join(branches)} matches {request.select}")
        groups: dict[tuple, list[str]] = {}
        for placed in chosen:
            where = f"{lattice.branch(placed.branch_id).name}/{placed.name}"
            offered = description.acquisitions(declared[placed.id]) if placed.id in declared else ()
            if not offered and request.acquisition == UNDECLARED:
                key = (1, None, None)
            else:
                acquisition = next((a for a in offered if a.name == request.acquisition), None)
                if acquisition is None:
                    names = ", ".join(a.name for a in offered) or "nothing declared"
                    raise ValueError(f"{where} offers no {request.acquisition} (it offers {names})")
                if request.readings is not None and request.readings > acquisition.buffer:
                    raise ValueError(
                        f"{where} keeps {acquisition.buffer} {request.acquisition} readings; "
                        f"{request.readings} are asked for"
                    )
                key = (acquisition.turns, request.readings or acquisition.buffer, acquisition.resolution)
            groups.setdefault(key, []).append(placed.id)
        for (turns, readings, resolution), occurrences in groups.items():
            readings = request.readings if readings is None else readings
            found.append(Requested(request.acquisition, turns, readings, resolution, tuple(occurrences)))
    return found


def read_task(folder: Path, name: str) -> Task:
    """A machine folder's task ``tasks/<name>.yaml``. Raises FileError where it has none, or it is not one."""
    path = Path(folder) / TASKS_DIR / f"{name}.yaml"
    if not path.is_file():
        raise FileError(path, "no such task")
    try:
        return Task.model_validate(_plain(read_yaml(path)) or {})
    except (ValidationError, TypeError, ValueError) as error:
        raise FileError(path, f"not a commissioning task: {error}") from None


def task_names(folder: Path) -> list[str]:
    """The tasks a machine folder has, by name."""
    directory = Path(folder) / TASKS_DIR
    return sorted(p.stem for p in directory.glob("*.yaml")) if directory.is_dir() else []
