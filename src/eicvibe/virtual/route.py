"""A route the engine keeps sending shots along, while its BPMs record every shot (ADR 0007).

A transfer line, or a path through several branches (a :class:`~eicvibe.domain.lattice.Route`),
is passed once by every bunch: its BPMs read trajectories, shot after shot, where
a ring's read turns. :class:`RouteRun` injects a bunch matched to the optics at
the route's start (the route's optics as the viewer shows them: its first
line's initial conditions, orbit included, or the machine's optics where it
starts part-way), its centroid moved by the shot-to-shot jitter a real
injector has, and tracks it segment by segment (in its own worker), carrying
the coordinates across every fork as they are, offsets where a fork lands
included: an injection's offset is part of the trajectory. Each shot's
readings at the route's BPMs become one "turn" of the run's history, whose unit
is the shot. Settings change between shots, as on the real machine.
"""

import json
import queue
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from eicvibe.diagnostics.bpm import NO_BEAM
from eicvibe.domain.lattice import (
    ElementKind,
    Lattice,
    Route,
    branch_reference,
    route_placements,
    route_problems,
)
from eicvibe.domain.machine import MachineRegistry
from eicvibe.domain.machine.power import design_value
from eicvibe.engines.contracts import Effect, Fidelity, Options
from eicvibe.engines.convert import reference
from eicvibe.engines.remote import EngineHost
from eicvibe.engines.worker import EngineWorker, RemoteSession
from eicvibe.store.beams import DeliveredBeam

from .errors import BpmModel, MachineErrors, VirtualBpms
from .history import Averaging, BpmHistory, RunInfo
from .ring import Beam, default_engine
from .transfer import Injector, Jitter


def route_bpms(
    lattice: Lattice, route: Route, registry: MachineRegistry | None = None
) -> list[tuple[int, str, str, float]]:
    """The BPMs along a route as ``(segment, occurrence, name, s along the route at its exit)``."""
    names = {}
    if registry is not None:
        for device in registry.devices:
            if device.type.value == "bpm":
                names.update({occurrence: device.name for occurrence in device.occurrences})
    out = []
    for segment, placed, s in route_placements(lattice, route):
        if placed.kind is ElementKind.INSTRUMENT and (not names or placed.id in names):
            out.append((segment, placed.id, names.get(placed.id, placed.name), s + placed.length))
    return out


class RouteRun:
    """Shots along a route, tracked in an engine worker, their BPM trajectories recorded into a history."""

    def __init__(
        self,
        lattice: Lattice,
        route: Route,
        directory: str | Path,
        *,
        engine: str | None = None,
        fidelity: Fidelity = Fidelity.STANDARD,
        beam: Beam | None = None,
        jitter: Jitter | None = None,
        bpm: BpmModel | None = None,
        rate: float = 2.0,
        chunk: int = 4,
        values: Mapping[tuple[str, str], float] | None = None,
        registry: MachineRegistry | None = None,
        retention_bytes: int = 1 << 30,
        run_id: str | None = None,
        machine: str | None = None,
        shots: int | None = None,
        errors: MachineErrors | None = None,
        delivered: DeliveredBeam | None = None,
        host: EngineHost | None = None,
        bpms: Sequence[str] | None = None,
        bpm_resolution: Mapping[str, float] | None = None,
        averages: Sequence[Averaging] = (),
    ) -> None:
        if problems := route_problems(lattice, route):
            raise ValueError(f"route {route.name} is not one pass: {'; '.join(problems)}")
        self.lattice = lattice
        self.route = route
        self.directory = Path(directory)
        self.engine = engine or default_engine()
        self.host = host
        """Where the engine runs (ADR 0015): None here, in a process of its own."""
        self.options = Options(fidelity=fidelity, effects=frozenset({Effect.LONGITUDINAL}))
        """The shots' tracking: the RF acts, so a line's cavities give the beam its energy (ADR 0023)."""
        self._optics_options = Options(fidelity=fidelity)
        """The optics where the route starts: transverse, with the line's design acceleration."""
        self.beam = beam or Beam()
        self.jitter = jitter or Jitter()
        self.bpm = bpm or BpmModel()
        self.rate = rate
        """Shots per second, at most."""
        self.chunk = chunk
        self.values = dict(values or {})
        self.retention_bytes = retention_bytes
        self.run_id = run_id
        """The run's id; by default the branch's or route's name and the time."""
        self.machine = machine
        self.shots = shots
        """Stop by itself after this many shots; None: never."""
        self.errors = errors if errors is not None and not errors.empty else None
        """The machine's own errors (``errors.py``): in the engines' values, never in :attr:`values`."""
        self._fluctuations = self.errors.fluctuations(1.0 / rate) if self.errors else None
        self.warnings: list[str] = list(errors.problems) if errors is not None else []
        """What the run found wrong: its errors' rows that chose nothing."""
        self.delivered = delivered
        """The beam an injector code delivered where the route starts (ADR 0012): each shot is a sample of
        its particles, with the shot-to-shot jitter, rather than a Gaussian matched to the optics there."""
        self._pool: np.ndarray | None = None
        if delivered is not None:
            first = route.segments[0]
            layout = lattice.layout(first.branch)
            if (
                lattice.branch(first.branch).name != delivered.branch
                or layout.placements[0].id != first.start
            ):
                raise ValueError(
                    f"route {route.name} does not start where the beam is delivered ({delivered.branch})"
                )
            self._pool = delivered.about(reference("route", lattice, first.branch)["pc"])
        chosen = bpms
        bpms = route_bpms(lattice, route, registry)
        if chosen is not None:  # those asked for (a commissioning task's)
            bpms = [b for b in bpms if b[1] in set(chosen)]
        if not bpms:
            raise ValueError(f"route {route.name} has no BPMs to record")
        self._observe = [[b[1] for b in bpms if b[0] == k] for k in range(len(route.segments))]
        self.bpm_names = [b[2] for b in bpms]
        self.bpm_s = [b[3] for b in bpms]
        self.sent, self.charge = self.beam.sent(delivered)
        """The macroparticles and the charge (C) of each shot."""
        self._bpms = VirtualBpms(self.bpm, len(bpms), self.sent, self.charge, self.bpm_names)
        if bpm_resolution:  # each BPM's electronics' own (ADR 0022)
            self._bpms.resolution = np.array([bpm_resolution.get(b[1], self.bpm.resolution) for b in bpms])
        self.averages = [
            a if a.resolution is not None else a.model_copy(update={"resolution": self.bpm.orbit_resolution})
            for a in averages
        ]
        self._accelerate = _accelerations(lattice, route)
        self._injector: Injector | None = None
        self._commands: queue.Queue[Callable[[], None]] = queue.Queue()
        self._stopping = threading.Event()
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None
        self._worker: EngineWorker | None = None
        self._sessions: dict[str, RemoteSession] = {}
        self._writer: BpmHistory | None = None
        self._start = None
        self._origin = ""
        self._shot = 0
        self.error: BaseException | None = None

    # -- life --------------------------------------------------------------------------

    def start(self) -> RouteRun:
        """Open a session per branch in one engine worker and start shooting in the background."""
        self._worker = EngineWorker(self.engine, self.host)
        try:
            for segment in self.route.segments:
                if segment.branch not in self._sessions:
                    self._sessions[segment.branch] = self._worker.open_session(
                        self.lattice, segment.branch, self.options, self._engine_values()
                    )
            self._start, self._origin = self._start_optics()
            self._injector = Injector(self.beam, self.jitter, self._start, self._pool)
        except BaseException:
            self._worker.close()
            raise
        info = RunInfo(
            id=self.run_id or f"{self.route.name}-{datetime.now(UTC):%Y%m%dT%H%M%S}",
            machine=self.machine,
            kind="route",
            unit="shot",
            lattice=self.lattice.name,
            lattice_digest=self.lattice.digest,
            branch=self.route.name,
            branch_id=f"route:{self.route.name}",
            engine=self.engine,
            host=self.host.name if self.host else None,
            fidelity=self.options.fidelity.value,
            effects=sorted(e.value for e in self.options.effects),
            start=datetime.now(UTC),
            revolution_period=1.0 / self.rate,
            chunk=self.chunk,
            bpms=self.bpm_names,
            occurrences=[o for observe in self._observe for o in observe],
            s=self.bpm_s,
            averages=self.averages,
            beam=self.beam.model_dump()
            | {
                "charge": self.charge,
                "jitter": self.jitter.model_dump(),
                "matched": {"to": self._origin, **self._start.model_dump()},
            }
            | (
                {
                    "delivered": {
                        "branch": self.delivered.branch,
                        "charge": self.delivered.charge,
                        "particles": len(self.delivered.particles),
                        "source": self.delivered.source,
                    }
                }
                if self.delivered is not None
                else {}
            ),
            resolution=self.bpm.resolution,
            retention_bytes=self.retention_bytes,
            values={f"{o} {p}": v for (o, p), v in self.values.items()},
        )
        self._writer = BpmHistory.create(self.directory, info)
        self._hide()
        self._writer.event(0, "start", engine=self.engine, route=list(self.route.branches))
        self._thread = threading.Thread(target=self._loop, name=f"route run {info.id}", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float | None = None) -> None:
        self._stopping.set()
        if self._thread is not None:
            self._thread.join(timeout)
        for session in self._sessions.values():
            session.close()
        if self._worker is not None:
            self._worker.close()

    def __enter__(self) -> RouteRun:
        return self if self._thread else self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    @property
    def shot(self) -> int:
        """Shots recorded so far."""
        return self._shot

    @property
    def done(self) -> bool:
        return self._stopped.is_set()

    def join(self, timeout: float | None = None) -> bool:
        """Wait until the loop has ended, however it does (:attr:`error` holds a failure); whether it has."""
        return self._stopped.wait(timeout)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def history(self) -> BpmHistory:
        return BpmHistory.open(self.directory)

    def wait(self, shot: int | None = None, timeout: float = 600.0) -> None:
        """Return once ``shot`` shots are recorded (by default the run's own end)."""
        shot = self.shots if shot is None else shot
        if shot is None:
            raise ValueError("this run has no end: give the shot to wait for")
        deadline = time.monotonic() + timeout
        while self._shot < shot:
            if self.error is not None:
                raise RuntimeError(f"the run stopped: {self.error}") from self.error
            if self._stopped.is_set():
                raise RuntimeError(f"the run stopped at shot {self._shot}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"shot {self._shot} of {shot} after {timeout} s")
            time.sleep(0.02)

    def update(self, values: Mapping[tuple[str, str], float], **note: Any) -> None:
        """Change settings (occurrence, parameter) between shots; ``note`` goes into the event."""
        values = dict(values)

        def update() -> None:
            self._to_sessions(self._engine_values(values))
            self.values.update(values)
            self._writer.event(
                self._shot, "settings", values={f"{o} {p}": v for (o, p), v in values.items()}, **note
            )

        self._commands.put(update)

    def set_bpms(self, model: BpmModel) -> None:
        """The BPMs read with ``model``'s errors and noise from the next shot on (ADR 0011): they read the
        beam differently and leave it alone. The event says the noise, as ``run.json`` does; the errors
        stay hidden, ``hidden.json`` keeping what they were before."""

        def change() -> None:
            self.bpm = model
            self._bpms.remodel(model, self._shot)
            self._hide()
            self._writer.event(self._shot, "bpms", resolution=model.resolution)

        self._commands.put(change)

    def _hide(self) -> None:
        """What the run's errors are, and its BPMs' were, into ``hidden.json``: not part of the data."""
        hidden = self._bpms.hidden(self.bpm_names) | ({"errors": self.errors.hidden()} if self.errors else {})
        (self.directory / "hidden.json").write_text(json.dumps(hidden), encoding="utf-8")

    def _to_sessions(self, values: Mapping[tuple[str, str], float]) -> None:
        """Values into the sessions of the branches they are on."""
        by_branch: dict[str, dict] = {}
        for (occurrence, parameter), value in values.items():
            branch = self.lattice.placement(occurrence).branch_id
            by_branch.setdefault(branch, {})[(occurrence, parameter)] = value
        for branch, changes in by_branch.items():
            if branch in self._sessions:
                self._sessions[branch].update(changes)

    def _engine_values(self, values: Mapping[tuple[str, str], float] | None = None) -> dict:
        """Settings as the engines take them, with the machine's errors: ``values`` (an update), or
        the run's, with every error (sessions opened)."""
        if self.errors is None:
            return dict(self.values if values is None else values)
        if values is None:
            return self.errors.engine_values(self.values, complete=True)
        return self.errors.engine_values(values)

    def _supplies(self, shot: int) -> None:
        """The power supplies as this shot finds them: their settings, off by their noise, pulse to pulse."""
        if self._fluctuations is None:
            return
        values = {}
        for supply, deviation in self._fluctuations.turns(shot, 1):
            for key in supply.keys:
                setting = self.values.get(key, design_value(self.lattice.placement(key[0]), key[1]))
                values[key] = self._engine_values({key: setting})[key] * (1.0 + float(deviation[0]))
        self._to_sessions(values)

    # -- shots -------------------------------------------------------------------------

    def _start_optics(self):
        """The optics and orbit where the route starts, and their origin: where its optics start."""
        return self._worker.route_start(self.lattice, self.route, self._optics_options, self.values)

    def _shoot(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One shot along the route: the centroid at every BPM, and how many particles reached it."""
        particles = self._injector.bunch()
        xs, ys, counts = [], [], []
        for k, (segment, observe) in enumerate(zip(self.route.segments, self._observe, strict=True)):
            if len(particles) == 0:
                xs += [np.nan] * len(observe)
                ys += [np.nan] * len(observe)
                counts += [0] * len(observe)
                continue
            track = self._sessions[segment.branch].track_beam(
                particles, 1, observe, self.options, start=segment.start, end=segment.end
            )
            xs += list(np.asarray(track.x)[:, 0])
            ys += list(np.asarray(track.y)[:, 0])
            counts += list(np.asarray(track.count)[:, 0])
            particles = np.asarray(track.final)[~np.asarray(track.lost)]
            if (ratio := self._accelerate.get(k)) is not None:
                particles = accelerated(particles, ratio)
        return np.array(xs), np.array(ys), np.array(counts)

    def _loop(self) -> None:
        state = "stopped"
        try:
            while not self._stopping.is_set():
                if self.shots is not None and self._shot >= self.shots:
                    state = "done"
                    break
                started = time.monotonic()
                first = self._shot
                n = self.chunk if self.shots is None else min(self.chunk, self.shots - first)
                shots = []
                for _ in range(n):
                    while not self._commands.empty():
                        self._commands.get_nowait()()
                    self._supplies(first + len(shots))
                    shots.append(self._shoot())
                    if self._stopping.is_set():
                        break
                x, y, count = (np.column_stack([s[k] for s in shots]) for k in range(3))
                readings = self._bpms.read(x, y, count)
                self._writer.append(first, *readings, wall=time.time())
                self._shot += len(shots)
                lost = int(np.count_nonzero(readings[3][-1] == NO_BEAM))
                if lost:
                    self._writer.event(self._shot, "loss", shots=lost, at=self.bpm_names[-1])
                self._writer.set_state("running", self._shot)
                if self.shots is not None and self._shot >= self.shots:
                    state = "done"
                    break
                time.sleep(max(0.0, len(shots) / self.rate - (time.monotonic() - started)))
        except BaseException as error:  # noqa: BLE001 - kept for whoever waits on the run
            self.error = error
            state = "failed"
            if self._writer is not None:
                self._writer.event(self._shot, "error", message=f"{type(error).__name__}: {error}")
        finally:
            if self._writer is not None:
                self._writer.set_state(state, self._shot)
            self._stopped.set()


def _accelerations(lattice: Lattice, route: Route) -> dict[int, float]:
    """Where a route leaves a ring the beam is accelerated in: segment index -> p before / p after, the
    next branch's design reference where the route enters it (ADR 0023)."""
    out = {}
    for k, (before, after) in enumerate(zip(route.segments, route.segments[1:], strict=False)):
        if before.branch == after.branch or before.branch not in route.accelerated:
            continue
        try:
            pa = branch_reference(lattice, before.branch).pc_out(before.end)
            pb = branch_reference(lattice, after.branch).pc_in(after.start)
        except ValueError:
            continue
        out[k] = pa / pb
    return out


def accelerated(particles: np.ndarray, ratio: float) -> np.ndarray:
    """A bunch (rows of x, px, y, py, zeta, delta) after an acceleration from momentum p0 to p1 =
    p0 / ``ratio``: every particle gains the same momentum, so the angles (px, py: transverse momenta
    over the reference momentum) and the momentum deviation shrink by p0 / p1 (adiabatic damping);
    positions stay."""
    out = np.array(particles, dtype=float, copy=True)
    out[:, 1] *= ratio
    out[:, 3] *= ratio
    out[:, 5] *= ratio
    return out
