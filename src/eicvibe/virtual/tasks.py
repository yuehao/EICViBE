"""A commissioning task run: one simulation of a machine, as its task file says (ADR 0021).

A task (``tasks/<name>.yaml``, :mod:`eicvibe.store.tasks`) states everything the simulation needs. The
layout's routes are not consulted, so nothing is worked out from them (such as which ring stores the
beam, or which lines lead in and out):

- **transport**: shots along a path of branches, one pass each, its BPMs reading every shot
  (:class:`~eicvibe.virtual.route.RouteRun`);
- **ring**: a ring turning, its BPMs reading every turn (:class:`~eicvibe.virtual.ring.RingRun`). Its
  first bunch comes in at turn 0: matched to the ring, or down the injection's lines on its pulses. Its
  events (more bunches injected, the stored one extracted, kicks) come before the turns they name,
  exactly;
- **ramp**: a ring that ramps by its profile when its ``ramp`` event comes.

Its beam is a Gaussian matched where it starts, a delivered beam's sample, or another task's output: the
bunch its latest run extracted, where this task's beam starts. A run keeps its BPM history in its folder
(``runs/<task>/<time>/``), exports its captures, and hands its last extracted bunch on in
``outputs/beams/<line>``.
"""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from eicvibe.domain.lattice import route_through
from eicvibe.domain.machine import RingPulses
from eicvibe.engines.contracts import Effect, Fidelity
from eicvibe.store import Machine, load_machine, read_beams, read_settings, write_beam
from eicvibe.store.beams import DeliveredBeam
from eicvibe.store.recipe import _plain
from eicvibe.store.tasks import Requested, Task, read_task, task_bpms
from eicvibe.store.yamlio import read_yaml

from .errors import ErrorSpec, MachineErrors
from .history import Averaging, BpmHistory
from .ring import Beam, RingRun, ring_bpms
from .route import RouteRun, route_bpms
from .transfer import Jitter

OUTPUTS = "outputs"


@dataclass
class TaskRun:
    """A task's run: its folder (the BPM history), what it exported and what it hands on."""

    task: str
    directory: Path
    exports: list[Path] = field(default_factory=list)
    outputs: dict[str, DeliveredBeam] = field(default_factory=dict)
    """The beams it hands on, by the branch they enter (an extracted bunch, where it enters its line)."""

    @property
    def history(self) -> BpmHistory:
        return BpmHistory.open(self.directory)


def run_task(
    folder: str | Path,
    name: str,
    runs: str | Path = "runs",
    *,
    timeout: float = 3600.0,
    machine: Machine | None = None,
) -> TaskRun:
    """Run the task ``tasks/<name>.yaml`` of the machine folder ``folder`` to its end, its run in a new
    folder under ``runs``/``name`` (see the module)."""
    folder = Path(folder)
    machine = machine or load_machine(folder)
    task = read_task(folder, name)
    runs = Path(runs)
    directory = runs / name / datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    lattice, registry = machine.lattice, machine.registry
    values = (
        {(s.occurrence, s.parameter): s.value for s in read_settings(folder, task.mode, lattice)}
        if task.mode
        else {}
    )
    beam = Beam(**task.beam.model_dump(include=set(Beam.model_fields)))
    jitter = Jitter(**task.beam.jitter.model_dump())
    common = {
        "engine": task.engine,
        "fidelity": Fidelity(task.fidelity),
        "beam": beam,
        "values": values,
        "registry": registry,
        "run_id": f"{name}-{directory.name}",
    }
    requested = task_bpms(task, lattice, machine.description) if task.diagnostics.bpms else []
    if task.kind == "transport":
        path = task.path
        route = route_through(
            lattice, f"task {name}", path.branches, path.stored, path.turns, path.accelerated
        )
        names = {b[1]: b[2] for b in route_bpms(lattice, route, registry)}
        common |= _recording(requested, names, machine)
        run = RouteRun(
            lattice,
            route,
            directory,
            jitter=jitter,
            rate=task.rate,
            shots=task.shots,
            errors=_errors(folder, task, lattice, path.branches, registry),
            delivered=_beam(folder, machine, task, runs, path.branches[0]),
            **common,
        )
        run.start()
        try:
            run.wait(task.shots, timeout=timeout)
        finally:
            run.stop()
        result = TaskRun(name, directory)
    else:
        names = {b[0]: b[1] for b in ring_bpms(lattice, lattice.layout(task.ring).id, registry)}
        common |= _recording(requested, names, machine)
        result = _ring(folder, machine, task, name, runs, directory, jitter, common, timeout)
    result.exports = _exports(result.history, directory, task.diagnostics.export, requested, names)
    return result


def _recording(requested: list[Requested], names: dict[str, str], machine: Machine) -> dict:
    """What a run records for a task's requests (ADR 0022): their BPMs, each read turn by turn with its
    electronics' own resolution where they declare one, and the averaged acquisitions; nothing asked
    of: every BPM, as the run's defaults."""
    if not requested:
        return {}
    observed = list(dict.fromkeys(o for r in requested for o in r.occurrences))
    declared = {b.occurrence: b for b in machine.description.bpms}
    resolution = {}
    for occurrence in observed:
        bpm = declared.get(occurrence)
        offered = machine.description.acquisitions(bpm) if bpm is not None else ()
        own = next((a.resolution for a in offered if a.turns == 1 and a.resolution is not None), None)
        if own is not None:
            resolution[occurrence] = own
    averages, taken = [], set()
    for r in requested:
        if r.turns == 1:
            continue
        label = r.acquisition if r.acquisition not in taken else f"{r.acquisition}-{len(taken) + 1}"
        taken.add(label)
        averages.append(
            Averaging(
                name=label,
                turns=r.turns,
                buffer=r.readings,
                bpms=[names[o] for o in r.occurrences],
                resolution=r.resolution,
            )
        )
    return {"bpms": observed, "bpm_resolution": resolution, "averages": averages}


def _ring(folder, machine, task: Task, name, runs, directory, jitter, common, timeout) -> TaskRun:
    lattice = machine.lattice
    pulses, route, branches = None, None, [task.ring]
    which = task.injection or task.extraction
    if which is not None:
        if which.pulses not in machine.pulses:
            raise ValueError(f"task {name}: no pulses/{which.pulses}.yaml")
        given = machine.pulses[which.pulses]
        # The programs the task uses, and no other: a ring takes its first bunch down the injection's
        # lines only if the task says so.
        data = given.model_dump() | {
            "injection": given.injection.model_dump() if task.injection and given.injection else None,
            "extraction": given.extraction.model_dump() if task.extraction and given.extraction else None,
        }
        pulses = RingPulses.model_validate(data)
        branches = [*(task.injection.path if task.injection else ()), task.ring]
        branches += [task.extraction.into] if task.extraction else []
        route = route_through(lattice, f"task {name}", branches, stored=[task.ring])
    ramp = machine.ramps.get(task.ramp) if task.ramp else None
    if task.ramp and ramp is None:
        raise ValueError(f"task {name}: no ramps/{task.ramp}.yaml")
    start = task.injection.path[0] if task.injection else task.ring
    delivered = _beam(folder, machine, task, runs, start)
    effects = None if task.effects is None else frozenset(Effect(e) for e in task.effects)
    each_turn = [r.readings for r in _turn_by_turn(task, machine) if r.readings]
    run = RingRun(
        lattice,
        task.ring,
        directory,
        effects=effects,
        turns=task.turns,
        buffer_turns=max(each_turn) if each_turn else task.diagnostics.buffer_turns,
        slow_period=task.diagnostics.slow_period,
        errors=_errors(folder, task, lattice, branches, machine.registry),
        ramp=ramp,
        pulses=pulses,
        route=route,
        delivered=delivered,
        jitter=jitter,
        **common,
    )
    for event in task.events:
        run.plan(event.turn, event.do, x=event.x, y=event.y)
    run.start()
    try:
        run.wait(task.turns, timeout=timeout)
    finally:
        run.stop()
    if run.error is not None:
        raise RuntimeError(f"task {name}: the run stopped: {run.error}") from run.error
    result = TaskRun(name, directory)
    if run.extracted and task.extraction is not None:
        turn, particles = run.extracted[-1]
        line = lattice.layout(task.extraction.into)
        reference = lattice.initial_conditions(line.id).reference.pc_ref
        sent = min(task.beam.particles, len(delivered.particles)) if delivered else task.beam.particles
        share = task.beam.charge / sent  # each macroparticle's
        out = DeliveredBeam(
            task.extraction.into,
            particles,
            share * len(particles),
            reference,
            {"task": name, "run": run.run_id, "turn": turn, "note": "extracted, where the line starts"},
        )
        write_beam(directory / OUTPUTS, out)
        result.outputs[out.branch] = out
    return result


def _errors(folder: Path, task: Task, lattice, branches, registry) -> MachineErrors | None:
    if task.errors is None:
        return None
    spec = ErrorSpec.model_validate(_plain(read_yaml(folder / task.errors)) or {})
    names = [lattice.layout(b).branch.name for b in branches]
    return MachineErrors(spec, lattice, list(dict.fromkeys(names)), registry)


def _beam(folder: Path, machine: Machine, task: Task, runs: Path, branch: str) -> DeliveredBeam | None:
    """The beam delivered where the task's beam starts: a beam file of the folder, another task's output,
    or none (a Gaussian matched there)."""
    if task.beam.delivered is not None:
        if task.beam.delivered not in machine.beams:
            raise ValueError(f"no beams/{task.beam.delivered}.yaml in {folder}")
        found = machine.beams[task.beam.delivered]
    elif task.beam.source is not None:
        found = latest_output(runs, task.beam.source).get(branch)
        if found is None:
            raise ValueError(f"task {task.beam.source}'s latest run hands no beam on to {branch}")
    else:
        return None
    if found.branch != branch:
        raise ValueError(f"the beam is {found.branch}'s; this task's starts at {branch}")
    return found


def latest_output(runs: str | Path, task: str) -> dict[str, DeliveredBeam]:
    """The beams a task's latest run under ``runs`` handed on, by branch."""
    done = sorted((Path(runs) / task).glob(f"*/{OUTPUTS}"))
    if not done:
        raise ValueError(f"task {task} has no run with outputs under {runs}")
    return read_beams(done[-1])


def _turn_by_turn(task: Task, machine: Machine) -> list[Requested]:
    if not task.diagnostics.bpms:
        return []
    return [r for r in task_bpms(task, machine.lattice, machine.description) if r.turns == 1]


def _exports(
    history: BpmHistory, directory: Path, form: str, requested: list[Requested], names: dict[str, str]
) -> list[Path]:
    """The run's captures, each as a file (HDF5 or SDDS) in ``captures/``: whole (``<capture>-all``, beside
    the run's own ``<capture>.h5``, which the history reads), or as each turn-by-turn request has them
    (its BPMs, its readings, the trigger where the capture has it); and each averaged acquisition's
    readings in ``averages/``."""
    if form == "none":
        return []
    from eicvibe.diagnostics import write_hdf5, write_sdds

    suffix, write = (".h5", write_hdf5) if form == "hdf5" else (".sdds", write_sdds)
    written = []
    each_turn = [r for r in requested if r.turns == 1] or [None]
    for capture in history.captures():
        whole = history.capture(capture["id"])
        for k, request in enumerate(each_turn):
            tbt = whole if request is None else _cut(whole, capture, request, names)
            part = "all" if request is None else f"{request.acquisition}-{k + 1}"
            path = directory / "captures" / f"{capture['id']}-{part}{suffix}"
            path.parent.mkdir(parents=True, exist_ok=True)
            write(tbt, path)
            written.append(path)
    for averaging in history.info.averages:
        path = directory / "averages" / f"{averaging.name}{suffix}"
        write(history.averaged(averaging.name), path)
        written.append(path)
    return written


def _cut(tbt, capture: dict, request: Requested, names: dict[str, str]):
    """A capture as a turn-by-turn request has it: its BPMs, and ``readings`` turns with the trigger as
    far into them as it is into the capture (a BPM's buffer of that length, frozen as the capture is)."""
    from dataclasses import replace

    import numpy as np

    keep = [names[o] for o in request.occurrences]
    turns = tbt.turns
    readings = min(request.readings or turns, turns)
    into = capture["trigger"] - capture["first"]
    start = int(np.clip(into - round(into * readings / turns), 0, turns - readings))
    cut = slice(start, start + readings)

    def plane(data):
        rows = [data.bpms.index(n) for n in keep]
        return replace(
            data,
            bpms=tuple(keep),
            s=data.s[rows],
            position=data.position[rows, cut],
            intensity=None if data.intensity is None else data.intensity[rows, cut],
            status=None if data.status is None else data.status[rows, cut],
        )

    return replace(tbt, x=plane(tbt.x), y=plane(tbt.y), first_turn=tbt.first_turn + start)
