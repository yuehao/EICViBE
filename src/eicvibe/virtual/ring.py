"""A ring the engine keeps tracking, turn after turn, while its BPMs record every turn (ADR 0007).

:class:`RingRun` holds a bunch of macroparticles in a ring and asks an engine
(in its own worker process) to carry it on, a chunk of turns at a time. The
engine returns the bunch's centroid at every BPM on every turn; the run turns
those into readings as BPMs give them, in mm, with each BPM's hidden offset
and gain error and its resolution noise, and appends them to the run's
:class:`~.history.BpmHistory`. Anyone can read the history, while the run goes
on, as :class:`~eicvibe.diagnostics.TurnByTurn` acquisitions, the same type
the readers of real BPM files give.

Between chunks the run takes commands, as a machine takes them from its
operators: kick the beam (a pinger), change settings (the session updates in
place), inject a fresh bunch, ramp. Each is logged as an event with its turn. A
bunch that is lost leaves the BPMs reading nothing (status NO_BEAM) until the
next injection.

A synchrotron with a ramp profile (ADR 0013) holds its beam at injection until
it is told to ramp; then its energy and RF follow the profile turn by turn, the
bunch is extracted after the flattop, and the ring is at injection again with a
fresh bunch (its ramp down, which has no beam, is not tracked).

A ring with pulsed kickers (ADR 0019, an accumulator such as the EIN's BAR) takes
each bunch down the lines before it, on its injection pulses, and adds it to the
stored one; its extraction pulses take the stored bunch out into the line after
it. The kickers' pulses reach the bunch turn by turn, and the turn a bunch
crosses the septum is tracked in parts (``transfer.py``).
"""

import json
import math
import queue
import threading
import time
import warnings
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures.process import BrokenProcessPool
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field

from eicvibe.diagnostics.analysis import pickups_spectrum, strongest_line
from eicvibe.diagnostics.bpm import NO_BEAM
from eicvibe.domain.lattice import ElementKind, Lattice, Route, rf_voltage
from eicvibe.domain.lattice._base import DomainModel
from eicvibe.domain.machine import MachineRegistry
from eicvibe.domain.machine.power import design_value
from eicvibe.domain.machine.pulses import RingPulses
from eicvibe.domain.machine.ramps import RampProfile, RampTiming, ramp_cavities, ramp_problems, ramp_timing
from eicvibe.engines import engine as find_engine
from eicvibe.engines.adapter import rereferenced
from eicvibe.engines.contracts import Effect, Fidelity, OpticsRequest, Options, OrbitRequest, Support
from eicvibe.engines.convert import C_LIGHT, ZERO_PHASE, reference, rf_frequency, rf_phase
from eicvibe.engines.model import effective
from eicvibe.engines.remote import EngineHost
from eicvibe.engines.worker import EngineWorker, RemoteSession
from eicvibe.store.beams import DeliveredBeam

from .errors import BpmModel, Fluctuations, MachineErrors, VirtualBpms
from .history import Averaging, BpmHistory, RunInfo
from .matching import Matching, ring_matching
from .pulses import Firing, fire
from .schedule import Program, Schedule
from .transfer import Injector, Jitter, RingTransfer

CHARGE = 1e-9
"""A bunch's charge (C) where neither its :class:`Beam` nor a delivered beam gives one."""


class Beam(DomainModel):
    """The bunch a run injects: a Gaussian matched to the optics where it is injected.

    In a ring that is the periodic solution (the one-turn map) about the closed orbit; with RF the
    momentum spread sets the longitudinal emittance and the bunch length follows. A single pass
    starts from its line's initial optics (ADR 0007).
    """

    particles: int = Field(100, ge=1, description="Macroparticles; one tracks the centroid alone")
    emittance_x: float = Field(1e-8, ge=0, description="Geometric, m rad (the horizontal mode's, if coupled)")
    emittance_y: float = Field(1e-9, ge=0)
    sigma_delta: float = Field(5e-4, ge=0, description="Relative momentum spread")
    sigma_zeta: float = Field(
        5e-3, ge=0, description="Bunch length, m: where nothing matches it (a single pass, a ring without RF)"
    )
    charge: float | None = Field(
        None,
        gt=0,
        description="Bunch charge, C (the BPMs' intensity is in nC); None: the delivered beam's, where the "
        "bunches are samples of one, else 1 nC",
    )
    seed: int = 1

    def sent(self, delivered: DeliveredBeam | None) -> tuple[int, float]:
        """The macroparticles and the charge (C) of each bunch: this beam's, or, where the bunches are
        samples of a ``delivered`` one, at most all of its particles, at its charge unless this beam
        gives another."""
        if delivered is None:
            return self.particles, CHARGE if self.charge is None else self.charge
        charge = delivered.charge if self.charge is None else self.charge
        return min(self.particles, len(delivered.particles)), charge


def default_engine() -> str:
    """TrackPad when it is installed (faster for bunches here), else Xsuite."""
    return "trackpad" if find_engine("trackpad").available() else "xsuite"


def ring_bpms(
    lattice: Lattice, branch: str, registry: MachineRegistry | None = None
) -> list[tuple[str, str, float]]:
    """The BPMs of a ring as ``(occurrence, name, s)`` in beam order.

    With a registry, its BPM devices and their EIC names; without one, the ring's instruments.
    """
    layout = lattice.layout(branch)
    placed = {p.id: p for p in layout.placements}
    if registry is not None:
        found = [
            (occurrence, device.name, placed[occurrence].s_exit)
            for device in registry.devices
            if device.type.value == "bpm"
            for occurrence in device.occurrences
            if occurrence in placed
        ]
        if found:
            return sorted(found, key=lambda b: b[2])
    return [(p.id, p.name, p.s_exit) for p in layout.placements if p.kind is ElementKind.INSTRUMENT]


def rf_warnings(
    lattice: Lattice, branch: str, momentum_compaction: float, values: Mapping[tuple[str, str], float]
) -> list[str]:
    """Cavities whose phase cannot hold a stored beam: on the unstable side of the transition.

    The energy gain goes as sin(phase - omega tau) (MAD-X's convention, see engines.convert): a bunch is
    stable where the slip factor eta = alpha_c - 1/gamma^2 times cos(phase) is negative, phase 0 below
    transition and pi (MAD-X's LAG 0.5) above it, when no energy is lost.
    """
    particle = reference("virtual ring", lattice, branch)
    gamma = 1.0 / math.sqrt(1.0 - particle["beta0"] ** 2)
    eta = momentum_compaction - 1.0 / gamma**2
    ring = lattice.layout(branch).branch.name
    out = []
    for placed in lattice.layout(branch).placements:
        if placed.kind is not ElementKind.RFCAVITY:
            continue
        rf = effective(placed, values).get("RFP", {})
        if not rf.get("voltage"):
            continue
        phase = rf_phase("virtual ring", placed.name, rf)
        if eta * math.cos(phase) >= 0:
            # What people set is RFP.phase, which the cavity's zero_phase convention shifts.
            setting = rf.get("phase", 0.0) or 0.0
            needed = ((math.pi if eta > 0 else 0.0) - (phase - setting)) % (2 * math.pi)
            side, lag = ("above", " (MAD-X LAG 0.5)") if eta > 0 else ("below", " (MAD-X LAG 0)")
            now, wanted = math.degrees(setting) % 360, math.degrees(needed)
            out.append(
                f"{ring}: cavity {placed.name} at RF phase {now:.0f} degrees is unstable {side} transition "
                f"(eta = {eta:.3g}); a stored beam needs {wanted:.0f} degrees{lag}"
            )
    return out


def synchrotron_tune(
    lattice: Lattice,
    branch: str,
    momentum_compaction: float,
    values: Mapping[tuple[str, str], float],
    pc: float | None = None,
) -> float:
    """The tune of small synchrotron oscillations with these settings, at the reference momentum ``pc``
    (eV; the design's by default): Qs^2 = -eta q h V cos(phase) / (2 pi beta^2 E), its cavities summed,
    phases as in :func:`rf_warnings`. 0 where the RF holds no bunch. The synchronous phase is the
    settings': energy lost to radiation shifts it and lowers Qs a little."""
    particle = reference("virtual ring", lattice, branch)
    pc = particle["pc"] if pc is None else pc
    energy = math.hypot(pc, particle["mass"])
    beta = pc / energy
    eta = momentum_compaction - (particle["mass"] / energy) ** 2
    layout = lattice.layout(branch)
    revolution = particle["beta0"] * C_LIGHT / layout.length  # what a harmonic number is converted with
    focusing = 0.0
    for placed in layout.placements:
        if placed.kind is not ElementKind.RFCAVITY:
            continue
        rf = effective(placed, values).get("RFP", {})
        harmonic = rf_frequency("virtual ring", placed.name, rf, revolution) / revolution
        focusing -= harmonic * rf_voltage(rf, placed.length) * math.cos(rf_phase("ring", placed.name, rf))
    squared = eta * abs(particle["charge"]) * focusing / (2 * math.pi * beta**2 * energy)
    return math.sqrt(max(squared, 0.0))


class RingRun:
    """A ring tracked turn after turn in an engine worker, its BPMs recorded into a history."""

    def __init__(
        self,
        lattice: Lattice,
        branch: str,
        directory: str | Path,
        *,
        engine: str | None = None,
        fidelity: Fidelity = Fidelity.STANDARD,
        effects: frozenset[Effect] | None = None,
        beam: Beam | None = None,
        bpm: BpmModel | None = None,
        chunk: int = 1024,
        values: Mapping[tuple[str, str], float] | None = None,
        registry: MachineRegistry | None = None,
        retention_bytes: int = 1 << 30,
        run_id: str | None = None,
        machine: str | None = None,
        turns: int | None = None,
        max_rate: float | None = None,
        buffer_turns: int = 4096,
        slow_period: float = 1.0,
        ramp_turns: int = 1024,
        call_seconds: float = 0.25,
        errors: MachineErrors | None = None,
        ramp: RampProfile | None = None,
        host: EngineHost | None = None,
        pulses: RingPulses | None = None,
        route: Route | None = None,
        delivered: DeliveredBeam | None = None,
        jitter: Jitter | None = None,
        bpms: Sequence[str] | None = None,
        bpm_resolution: Mapping[str, float] | None = None,
        averages: Sequence[Averaging] = (),
    ) -> None:
        layout = lattice.layout(branch)
        if not layout.periodic:
            raise ValueError(
                f"{lattice.branch(branch).name} is not a ring; a run tracks a ring turn after turn"
            )
        self.lattice = lattice
        self.branch = layout.id
        self.directory = Path(directory)
        self.ramp_profile = ramp
        """The ring's ramp (ADR 0013), which :meth:`ramp` runs; None: it stays at injection."""
        self.pulses = pulses
        """The ring's pulsed kickers (ADR 0019): with injection pulses it takes each bunch down the lines
        before it and adds it to the stored one (an accumulator); with extraction pulses :meth:`extract`
        takes the stored bunch out into the line after it."""
        self._transfer: RingTransfer | None = None
        if pulses is not None:
            name = lattice.branch(branch).name
            if pulses.branch != name:
                raise ValueError(f"pulses {pulses.name} are {pulses.branch}'s, not {name}'s")
            if route is None:
                raise ValueError(
                    f"{name}'s pulses need a route: the lines in and out ({pulses.route}, or a task's)"
                )
            self._transfer = RingTransfer.of(lattice, route, layout.id)
            if pulses.injection is not None and self._transfer.landing is None:
                raise ValueError(f"route {route.name} brings no beam into {name} to inject")
            if pulses.extraction is not None and self._transfer.after is None:
                raise ValueError(f"route {route.name} takes no beam out of {name} to extract")
        self.delivered = delivered
        """The beam an injector delivers where the pulses' route starts (ADR 0012): the injected bunches
        are samples of it; None: Gaussians matched where the route starts."""
        self.jitter = jitter or Jitter()
        """The injected bunches' shot-to-shot jitter, where the route starts."""
        self.engine = engine or ("xsuite" if ramp is not None else default_engine())
        self.host = host
        """Where the engine runs (ADR 0015): None here, in a process of its own."""
        if effects is None:
            effects = default_effects(lattice, layout.id, self.engine)
        self.options = Options(fidelity=fidelity, effects=effects)
        self._line_options = Options(fidelity=fidelity, effects=frozenset({Effect.LONGITUDINAL}))
        """The lines' tracking, once through: their RF acts (ADR 0023), no radiation, as a route run's."""
        self._line_optics = Options(fidelity=fidelity)
        """The optics where the lines start: transverse."""
        self._matching_options = Options(fidelity=fidelity, effects=effects - {Effect.QUANTUM_EXCITATION})
        """A bunch's matching: quantum excitation, being random, has no closed orbit."""
        self._cycle: dict[str, Any] | None = None
        """The ramp under way: the turns it started at, reaches the flattop at and extracts at."""
        self.beam = beam or Beam()
        self.bpm = bpm or BpmModel()
        self.chunk = chunk
        """The most turns an engine call tracks; calls are sized to ``call_seconds`` within it."""
        self.values = dict(values or {})
        self.retention_bytes = retention_bytes
        self.run_id = run_id
        """The run's id; by default the branch's or route's name and the time."""
        self.machine = machine
        self.turns = turns
        """Stop by itself once this many turns are recorded (the last chunk shortened to fit); None: never."""
        self.max_rate = max_rate
        """Turns per second at most (a demo need not take a whole core); None: as fast as the engine goes."""
        self.buffer_turns = max(buffer_turns, chunk)
        """The BPMs' turn-by-turn buffer: the latest turns kept, and the length of a capture."""
        self.slow_period = slow_period
        """The slow orbit's sample, in s of wall clock: the readings averaged over each."""
        self.ramp_turns = ramp_turns
        """Turns a setting change takes: a smooth ramp (a half cosine) from the value at that turn, as a
        magnet follows its supply, so the beam's orbit and optics follow without a mismatch; 0: a step."""
        self.call_seconds = call_seconds
        """Wall clock each engine call aims at: commands are taken up within about as long."""
        self.errors = errors if errors is not None and not errors.empty else None
        """The machine's own errors (``errors.py``): in the engine's values, never in :attr:`values`."""
        self._standing: list[str] = list(errors.problems) if errors is not None else []
        """Warnings that stay while the run goes: its errors' (a choice of nothing, no closed orbit)."""
        self._schedule = Schedule(
            self.values, lambda key: design_value(self.lattice.placement(key[0]), key[1]), self._engine_values
        )
        """The settings turn by turn: the changes ramping in, the ramp's program, the supplies' noise."""
        self._rate: float | None = None
        self._pending: list[dict[str, Any]] = []
        chosen = bpms
        bpms = ring_bpms(lattice, branch, registry)
        if chosen is not None:  # those asked for (a commissioning task's), in beam order
            bpms = [b for b in bpms if b[0] in set(chosen)]
        if not bpms:
            raise ValueError(f"{lattice.branch(branch).name} has no BPMs to record")
        self.observe = tuple(b[0] for b in bpms)
        self.bpm_names = [b[1] for b in bpms]
        self.bpm_s = [b[2] for b in bpms]
        particle = reference("virtual ring", lattice, self.branch)
        self.revolution_period = layout.length / (particle["beta0"] * C_LIGHT)
        self._length = layout.length
        self._design = (particle["pc"], particle["mass"])
        self._pc = particle["pc"]
        """The reference momentum the bunch's coordinates are about: the design's, or a ramp's turn's."""
        self._clock = 0.0
        """s of beam time at the start of the current turn: the turns' periods added up, each at its
        energy (a ramp's turns shorten as a beam below the speed of light speeds up)."""
        self._timing: RampTiming | None = None
        self._planned: list[tuple[int, int, Callable[[], None]]] = []
        """Commands that run at a turn exactly (:meth:`plan`): (turn, order, command)."""
        self.extracted: list[tuple[int, np.ndarray]] = []
        """Each extracted bunch: the turn it left on, and its particles where the line starts (before the
        patch it starts with), of those that cleared the knife: a beam a run along the line starts with."""
        # Only bunches that come down the lines are the delivered beam's; others are matched Gaussians.
        injected = pulses is not None and pulses.injection is not None
        self.sent, self.charge = self.beam.sent(delivered if injected else None)
        """The macroparticles and the charge (C) of each bunch injected."""
        self._bpms = VirtualBpms(self.bpm, len(bpms), self.sent, self.charge)
        if bpm_resolution:  # each BPM's electronics' own (ADR 0022)
            self._bpms.resolution = np.array([bpm_resolution.get(b[0], self.bpm.resolution) for b in bpms])
        self.averages = [
            a if a.resolution is not None else a.model_copy(update={"resolution": self.bpm.orbit_resolution})
            for a in averages
        ]
        """The averaged acquisitions it records (ADR 0022)."""
        self._bunches = np.random.default_rng(self.beam.seed)
        self._commands: queue.Queue[Callable[[], None]] = queue.Queue()
        self._stopping = threading.Event()
        self._paused = threading.Event()
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None
        self._worker: EngineWorker | None = None
        self._session: RemoteSession | None = None
        self._writer: BpmHistory | None = None
        self._coordinates = np.zeros((0, 6))
        self._turn = 0
        self.error: BaseException | None = None
        self.warnings: list[str] = []
        """What the run found wrong: RF that holds no bunch (checked at the start and when RF changes)."""
        self._compaction: float | None = None
        self.tune_turns = 1024
        """Turns each of the tune monitor's spectra takes."""
        self.tune_spectra = 7
        """Spectra its reading averages at most, each half over the one before: 4096 turns."""
        self.tunes: dict[str, Any] | None = None
        """The tune monitor's reading, once it has ``tune_turns`` turns of beam: fractional tunes (between
        0 and 0.5, as one pickup cannot tell q from 1 - q), the turn, the turns it took (more spectra
        averaged as they come, :attr:`whole_tune_turns` at most), and whether settings were still ramping
        in those turns. None too where the beam does not move at all in a plane."""
        self._centroids = np.zeros((2, 0, 0))
        self._spectra: deque[list[np.ndarray]] = deque(maxlen=self.tune_spectra)
        self._spectra_settled = False
        self._changed = -(10**9)
        self._lines: dict[str, RemoteSession] = {}
        """Sessions of the lines the pulses' route brings the beam down and takes it on in."""
        self._injector: Injector | None = None
        self._firings: list[Firing] = []
        """Programs fired and waiting for their event's turn, in order."""
        self._pulse_jitter = np.random.default_rng([self.beam.seed, 19])

    # -- life --------------------------------------------------------------------------

    def start(self) -> RingRun:
        """Open the engine, inject a bunch and start tracking in the background."""
        self._worker = EngineWorker(self.engine, self.host)
        self._session = self._worker.open_session(
            self.lattice, self.branch, self.options, self._engine_values()
        )
        if self.errors is not None:  # the ring's supplies, turn by turn (the lines' are not modelled yet)
            noise = self.errors.fluctuations(self.revolution_period)
            mine = [
                s
                for s in (noise.supplies if noise else [])
                if len(self._on_ring(dict.fromkeys(s.keys))) == len(s.keys)
            ]
            self._schedule.noise = Fluctuations(mine, self.revolution_period) if mine else None
        injected = self._open_lines()
        matching = self._matching()
        info = RunInfo(
            id=self.run_id or f"{self.lattice.branch(self.branch).name}-{datetime.now(UTC):%Y%m%dT%H%M%S}",
            machine=self.machine,
            lattice=self.lattice.name,
            lattice_digest=self.lattice.digest,
            branch=self.lattice.branch(self.branch).name,
            branch_id=self.branch,
            engine=self.engine,
            host=self.host.name if self.host else None,
            fidelity=self.options.fidelity.value,
            effects=sorted(e.value for e in self.options.effects),
            start=datetime.now(UTC),
            revolution_period=self.revolution_period,
            chunk=self.chunk,
            ramp_turns=self.ramp_turns,
            buffer_turns=self.buffer_turns,
            slow_period=self.slow_period,
            bpms=self.bpm_names,
            occurrences=list(self.observe),
            s=self.bpm_s,
            beam=self.beam.model_dump()
            | {"charge": self.charge, "matched": matching.summary(self.beam)}
            | injected,
            resolution=self.bpm.resolution,
            orbit_resolution=self.bpm.orbit_resolution,
            retention_bytes=self.retention_bytes,
            values={f"{o} {p}": v for (o, p), v in self.values.items()},
            ramp=self._ramp_summary(),
            pulses=self._pulses_summary(),
            averages=self.averages,
        )
        self._writer = BpmHistory.create(self.directory, info)
        self._writer.slow_noise = self._bpms.orbit_noise
        self._hide()
        self._writer.event(0, "start", engine=self.engine, fidelity=self.options.fidelity.value)
        if Effect.LONGITUDINAL in self.options.effects:
            self._compaction = self._momentum_compaction()
        self.warnings = self._standing + (
            rf_warnings(self.lattice, self.branch, self._compaction, self.values)
            if self._compaction is not None
            else []
        )
        for warning in self.warnings:
            self._writer.event(0, "warning", message=warning)
            warnings.warn(warning, stacklevel=2)
        self._inject(matching)
        self._thread = threading.Thread(target=self._loop, name=f"ring run {info.id}", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float | None = None) -> None:
        """Stop after the chunk being tracked, and close the engine."""
        self._stopping.set()
        if self._thread is not None:
            self._thread.join(timeout)
        for session in [self._session, *self._lines.values()]:
            if session is not None:
                session.close()
        if self._worker is not None:
            self._worker.close()

    def _on_ring(self, values: Mapping[tuple[str, str], float]) -> dict[tuple[str, str], float]:
        """Those of ``values`` that are the ring's: its session takes no other branch's."""
        return {k: v for k, v in values.items() if self.lattice.placement(k[0]).branch_id == self.branch}

    def _open_lines(self) -> dict[str, Any]:
        """Sessions of the lines the pulses' route brings the beam down and takes it on in, and the
        injector at the route's start; what ``run.json`` says of the injected beam."""
        if self._transfer is None:
            return {}
        for branch in self._transfer.lines:
            self._lines[branch] = self._worker.open_session(
                self.lattice, branch, self._line_options, self._engine_values()
            )
        if self.pulses.injection is None:
            return {}
        path = self._transfer.injection_route
        start, origin = self._worker.route_start(self.lattice, path, self._line_optics, self.values)
        pool = None
        first = path.segments[0]
        if self.delivered is not None:
            layout = self.lattice.layout(first.branch)
            if layout.branch.name != self.delivered.branch or layout.placements[0].id != first.start:
                raise ValueError(f"route {path.name} does not start where the beam is delivered")
            pool = self.delivered.about(reference("injector", self.lattice, first.branch)["pc"])
        self._injector = Injector(self.beam, self.jitter, start, pool)
        injected = {"route": self._transfer.route.name, "jitter": self.jitter.model_dump()}
        if self.delivered is not None:
            injected["delivered"] = {
                "branch": self.delivered.branch,
                "charge": self.delivered.charge,
                "particles": len(self.delivered.particles),
                "source": self.delivered.source,
            }
        else:
            injected["matched"] = {"to": origin, **start.model_dump()}
        return {"injected": injected}

    def _pulses_summary(self) -> dict[str, Any] | None:
        pulses = self.pulses
        if pulses is None:
            return None
        programs = {
            which: [k.model_dump(exclude_defaults=True) for k in program.kicks]
            for which in ("injection", "extraction")
            if (program := getattr(pulses, which)) is not None
        }
        return {
            "name": pulses.name,
            "route": pulses.route,
            "shape": pulses.shape.value,
            "width": pulses.width,
            "jitter": pulses.jitter,
            **programs,
        }

    def __enter__(self) -> RingRun:
        return self if self._thread else self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()

    @property
    def done(self) -> bool:
        """Whether the loop has ended: its turns are recorded, it was stopped, or it failed."""
        return self._stopped.is_set()

    def join(self, timeout: float | None = None) -> bool:
        """Wait until the loop has ended, however it does (:attr:`error` holds a failure); whether it has."""
        return self._stopped.wait(timeout)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def turn(self) -> int:
        """Turns recorded so far."""
        return self._turn

    @property
    def history(self) -> BpmHistory:
        """The run's history, to read (it grows as the run goes on)."""
        return BpmHistory.open(self.directory)

    def wait(self, turn: int | None = None, timeout: float = 600.0) -> None:
        """Return once ``turn`` turns are recorded (by default the run's own end).

        Raises the run's error if it stopped on one.
        """
        turn = self.turns if turn is None else turn
        if turn is None:
            raise ValueError("this run has no end: give the turn to wait for")
        deadline = time.monotonic() + timeout
        while self._turn < turn:
            if self.error is not None:
                raise RuntimeError(f"the run stopped: {self.error}") from self.error
            if self._stopped.is_set():
                raise RuntimeError(f"the run stopped at turn {self._turn}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"turn {self._turn} of {turn} after {timeout} s")
            time.sleep(0.02)

    # -- commands, carried out between chunks -------------------------------------------

    def kick(self, x: float = 0.0, y: float = 0.0) -> None:
        """Kick the beam by angles x and y (rad) at the ring's start, as a pinger does; the BPMs capture
        the turns around it, as a pinger's timing event triggers them."""

        def kick() -> None:
            self._coordinates[:, 1] += x
            self._coordinates[:, 3] += y
            self._writer.event(self._turn, "kick", x=x, y=y)
            self._trigger("kick", self.buffer_turns // 8, x=x, y=y)

        self._commands.put(kick)

    def acquire(self) -> None:
        """Capture the buffer as it is: its latest turns (an acquisition on request)."""
        self._commands.put(lambda: self._trigger("request", self.buffer_turns))

    def _trigger(self, kind: str, before: int, turns: int | None = None, **detail: Any) -> None:
        """Capture ``turns`` turns (``buffer_turns`` by default) around the turn now, ``before`` of them
        before it; the buffer keeps them all until the capture is saved, however long it is."""
        trigger = self._turn
        first = max(trigger - before, self._writer.span()[0] if self._turn else 0)
        turns = self.buffer_turns if turns is None else turns
        self._pending.append({"kind": kind, "trigger": trigger, "first": first, "turns": turns, **detail})
        self._writer.protect_from = min(c["first"] for c in self._pending)
        self._save_captures()

    def _save_captures(self, final: bool = False) -> None:
        """Save the captures whose turns are all recorded (at the end, what they have)."""
        for capture in list(self._pending):
            available = min(capture["first"] + capture["turns"], self._turn) - capture["first"]
            if available < capture["turns"] and not (final and available > 0):
                continue
            self._pending.remove(capture)
            detail = {k: v for k, v in capture.items() if k not in ("kind", "trigger", "first", "turns")}
            if available < capture["turns"]:
                detail["partial"] = True
            self._writer.save_capture(
                capture["kind"], capture["trigger"], capture["first"], available, **detail
            )
        self._writer.protect_from = min((c["first"] for c in self._pending), default=None)

    def update(self, values: Mapping[tuple[str, str], float], **note: Any) -> None:
        """Change settings (occurrence, parameter) as a control system would; ``note`` goes into the event.

        Each setting ramps from its value at the next turn to the new one over ``ramp_turns`` turns,
        turn by turn in the engine; one still ramping starts again from where it is, so nothing jumps.
        The lines a ring with pulses injects from and extracts into (ADR 0019) take theirs at once, as a
        line's magnets settle between pulses.
        """
        everything = dict(values)
        values = self._on_ring(everything)
        lines = {k: v for k, v in everything.items() if k not in values}

        def update() -> None:
            now = self._turn
            self._changed = now
            for branch, session in self._lines.items():
                if mine := {
                    k: v for k, v in lines.items() if self.lattice.placement(k[0]).branch_id == branch
                }:
                    session.update(self._engine_values(mine))
            self.values.update(lines)
            if values and self._schedule.change(now, values, self.ramp_turns):  # a step: in at once
                self._session.update(self._engine_values(values))
            self._writer.event(
                now,
                "settings",
                values={f"{o} {p}": v for (o, p), v in everything.items()},
                ramp_turns=self.ramp_turns,
                **note,
            )
            if self._schedule.owned(values):
                message = (
                    "the RF follows the ramp's program until extraction; its settings apply at injection"
                )
                self._writer.event(now, "warning", message=message)
            if self._compaction is not None and any(p.startswith("RFP.") for _, p in values):
                before, self.warnings = (
                    self.warnings,
                    self._standing
                    + rf_warnings(self.lattice, self.branch, self._compaction, self.values | values),
                )
                for warning in set(self.warnings) - set(before):
                    self._writer.event(now, "warning", message=warning)

        self._commands.put(update)

    def set_bpms(self, model: BpmModel) -> None:
        """The BPMs read with ``model``'s errors and noise from the next turn on (ADR 0011): they read the
        beam differently and leave it alone. The event says the noise, as ``run.json`` does; the errors
        stay hidden, ``hidden.json`` keeping what they were before."""

        def change() -> None:
            self.bpm = model
            self._bpms.remodel(model, self._turn)
            self._hide()
            self._writer.event(
                self._turn, "bpms", resolution=model.resolution, orbit_resolution=model.orbit_resolution
            )

        self._commands.put(change)

    def _hide(self) -> None:
        """What the run's errors are, and its BPMs' were, into ``hidden.json``: not part of the data."""
        hidden = self._bpms.hidden(self.bpm_names) | ({"errors": self.errors.hidden()} if self.errors else {})
        (self.directory / "hidden.json").write_text(json.dumps(hidden), encoding="utf-8")

    def _value(self, key: tuple[str, str], turn: int) -> float:
        """A setting's value before ``turn``: its change's, the run's, or the lattice's."""
        return self._schedule.value(key, turn)

    def _engine_values(self, values: Mapping[tuple[str, str], float] | None = None) -> dict:
        """Settings as the engine takes them, with the machine's errors: ``values`` (an update), or
        the run's, with every error (a session opened)."""
        if self.errors is None:
            return dict(self.values if values is None else values)
        if values is None:
            return self.errors.engine_values(self.values, complete=True)
        return self.errors.engine_values(values)

    def _call_turns(self, first: int) -> int:
        """Turns for the next engine call: about ``call_seconds`` of the run, at most ``chunk``.

        The run goes at the engine's pace, or at :attr:`max_rate` where that is slower: a call and
        the wait after it last about ``call_seconds`` either way, so commands are taken up as soon.
        """
        # A first, short call measures the engine's pace.
        pace = self._rate if self._rate is None or not self.max_rate else min(self._rate, self.max_rate)
        turns = 64 if pace is None else int(pace * self.call_seconds)
        turns = min(self.chunk, max(16, turns))
        if self._planned:  # a call ends where a planned command comes
            turns = max(1, min(turns, self._planned[0][0] - first))
        return turns if self.turns is None else min(turns, self.turns - first)

    def plan(self, turn: int, action: str, **detail: float) -> None:
        """Run ``action`` (``inject``, ``extract``, ``ramp`` or ``kick`` with ``x`` and ``y``) before turn
        ``turn`` exactly: the engine call before it ends there. A script's events (a commissioning task's)."""
        commands = {
            "inject": self.inject,
            "extract": self.extract,
            "ramp": self.ramp,
            "kick": lambda: self.kick(x=detail.get("x", 0.0), y=detail.get("y", 0.0)),
        }
        if action not in commands:
            raise ValueError(f"no action {action!r}; a run plans {', '.join(commands)}")
        if turn < self._turn:
            raise ValueError(f"turn {turn} has passed: the run is at {self._turn}")
        self._planned.append((int(turn), len(self._planned), commands[action]))
        self._planned.sort()

    def inject(self) -> None:
        """Inject a bunch (at injection: a ramping ring takes none). A ring with injection pulses (an
        accumulator) takes it down the lines before it, on its pulses, and adds it to the stored bunch;
        any other ring's beam is replaced with a fresh bunch matched to it."""

        def inject() -> None:
            if self._cycle is not None:
                self._writer.event(
                    self._turn, "warning", message="the ring is ramping: it takes a bunch at injection"
                )
                return
            self._inject()

        self._commands.put(inject)

    def extract(self) -> None:
        """Fire the extraction pulses: the stored bunch goes over the septum's knife into the line after
        the ring, as far as the bump takes it (ADR 0019)."""
        if self.pulses is None or self.pulses.extraction is None:
            raise ValueError(f"{self.lattice.branch(self.branch).name} has no extraction pulses")
        self._commands.put(lambda: self._fire("extraction"))

    @property
    def firing(self) -> list[dict[str, Any]]:
        """The programs fired and waiting for their turn: which, and the turn of its event."""
        return [{"program": f.which, "turn": f.event} for f in list(self._firings)]

    def _fire(self, which: str) -> None:
        """Fire a pulse program for an event as soon as its earliest pulse can come: the event's turn is
        the one the bunch passes the septum on, after any event already waiting."""
        at = self._transfer.landing if which == "injection" else self._transfer.leaving
        firing = fire(self.pulses, which, self.lattice, at, 0, self.revolution_period, self._pulse_jitter)
        event = self._turn + max(0, -firing.first)
        if self._firings:
            event = max(event, self._firings[-1].last + 1 - firing.first)
        firing = firing.moved(event)
        self._firings.append(firing)
        self._schedule.pulses.append(firing)

    # -- the ramp (ADR 0013) ---------------------------------------------------------------

    def ramp(self) -> None:
        """Ramp the ring as its ramp profile says: the energy from injection to extraction, the magnets
        following it (their normalized strengths kept) and the RF its program, turn by turn; then the
        flattop, the bunch extracted, and the ring at injection again, with a fresh bunch.

        Raises ValueError where the ring cannot ramp (no profile, one that does not fit it, or a run
        without its RF) and RuntimeError while it is ramping. Whether the beam radiates is the run's
        effects, as at any other time (:func:`default_effects`).
        """
        if reason := self._cannot_ramp():
            raise ValueError(reason)
        if self._cycle is not None:
            raise RuntimeError("the ring is ramping already")
        self._commands.put(self._begin_ramp)

    @property
    def ramp_refusal(self) -> str | None:
        """Why the ring cannot ramp now, or None: no profile, one that does not fit it, a run without its
        RF, or a ramp under way."""
        if reason := self._cannot_ramp():
            return reason
        return "the ring is ramping" if self._cycle is not None else None

    def _cannot_ramp(self) -> str | None:
        profile = self.ramp_profile
        name = self.lattice.branch(self.branch).name
        if profile is None:
            return f"{name} has no ramp profile (ramps/ in the machine folder)"
        if problems := ramp_problems(profile, self.lattice):
            return "; ".join(problems)
        if Effect.LONGITUDINAL not in self.options.effects:
            return "a ramp needs the RF to act (effect longitudinal)"
        return None

    def _ramp_timing(self) -> RampTiming:
        """The ramp's turns on this ring (worked out once: a ramp of many turns takes a while)."""
        if self._timing is None:
            self._timing = ramp_timing(self.ramp_profile, self.lattice)
        return self._timing

    def _ramp_summary(self) -> dict[str, Any] | None:
        profile = self.ramp_profile
        if profile is None:
            return None
        timing = self._ramp_timing()
        return {
            "name": profile.name,
            "injection": profile.energy.injection,
            "extraction": profile.energy.extraction,
            "flattop_turn": timing.flattop_turn,
            "extraction_turn": timing.extraction_turn,
            "flattop_time": timing.flattop_time,
            "extraction_time": timing.extraction_time,
            "period": timing.period(profile.energy.injection),
        }

    def _begin_ramp(self) -> None:
        if self._cycle is not None:
            return
        profile, start = self.ramp_profile, self._turn
        timing = self._ramp_timing()
        cavities = [
            (p.id, p.element.RFP.zero_phase.value if p.element.RFP else "ACCELERATING")
            for p in ramp_cavities(profile, self.lattice)
        ]
        self._cycle = {
            "start": start,
            "clock": self._clock,
            "flattop": start + timing.flattop_turn,
            "extraction": start + timing.extraction_turn,
            "timing": timing,
            "compaction": self._compaction,
            "cavities": cavities,
            "flat": False,
        }
        self._writer.event(
            start,
            "ramp",
            ramp=profile.name,
            injection=profile.energy.injection,
            extraction=profile.energy.extraction,
            flattop=self._cycle["flattop"],
            extract=self._cycle["extraction"],
        )
        # The BPMs' readings of every turn of the ramp, its flattop and extraction, kept whole: a ramp is
        # longer than the buffer, which keeps its turns until the capture is saved at extraction.
        self._trigger("ramp", 0, self._cycle["extraction"] - start, ramp=profile.name)
        # Until extraction the ramp's program sets the reference and the cavities, turn by turn.
        rf = frozenset((o, p) for o, _ in cavities for p in ("RFP.voltage", "RFP.phase"))
        self._schedule.program = Program(rf, self._ramp_values)

    def _ramp_values(self, turns: np.ndarray) -> tuple[np.ndarray, dict[tuple[str, str], np.ndarray]]:
        """The ramp's reference momentum and RF on ``turns``: the momenta, and the cavities' voltage and
        phase settings, turn by turn, each at the time its turn starts."""
        cycle = self._cycle
        timing: RampTiming = cycle["timing"]
        rows = [timing.at(int(n) - cycle["start"]) for n in turns]
        at = {key: np.array([row[key] for row in rows]) for key in ("pc", "voltage", "phase", "energy")}
        share = at["voltage"] / len(cycle["cavities"])
        # The stable side of the zero crossing, turn by turn: pi - phi_s above transition (eta =
        # alpha_c - 1 / gamma^2 > 0), phi_s below. A ring that crosses transition on its ramp jumps to the
        # other side there, as a synchrotron's RF does (MAD-X's phase).
        compaction = cycle["compaction"]
        above = (
            compaction > (timing.mass / at["energy"]) ** 2
            if compaction is not None
            else np.zeros(len(rows), dtype=bool)
        )
        phase = np.where(above, math.pi - at["phase"], at["phase"])
        values = {}
        for occurrence, zero in cycle["cavities"]:
            values[(occurrence, "RFP.voltage")] = share
            values[(occurrence, "RFP.phase")] = phase - ZERO_PHASE[zero]
        return at["pc"], values

    def _after_ramp_chunk(self, first: int) -> None:
        """The flattop reached, or extraction: the bunch leaves and the ring is at injection again."""
        cycle, profile = self._cycle, self.ramp_profile
        if not cycle["flat"] and self._turn >= cycle["flattop"]:
            cycle["flat"] = True
            self._writer.event(cycle["flattop"], "flattop", energy=profile.energy.extraction)
        if self._turn < cycle["extraction"]:
            return
        bunch = self._coordinates
        self._writer.event(self._turn, "extract", energy=profile.energy.extraction, **_bunch_summary(bunch))
        # The ramp's capture is whole now: saved before the ring says it is at injection again, so whoever
        # sees the ramp extracted finds its capture (the next bunch's matching takes a while).
        self._save_captures()
        self._coordinates = np.zeros((0, 6))
        self._cycle = None
        rf = self._schedule.end_program()  # the cavities at their settings again
        self._session.update(self._engine_values({key: self._value(key, self._turn) for key in rf}))
        self._writer.event(
            self._turn,
            "porch",
            energy=profile.energy.injection,
            note="the ramp down to injection has no beam and is not tracked",
        )
        self._inject()

    def _turn_times(self, first: int, turns: int) -> np.ndarray:
        """Beam time (s from the run's start) at the start of turns ``first`` to ``first + turns``, the last
        the chunk's end: a ramp's turns as its timing has them, others at the bunch's reference momentum's
        revolution period."""
        n = np.arange(first, first + turns + 1)
        cycle = self._cycle
        if cycle is not None:
            timing: RampTiming = cycle["timing"]
            return cycle["clock"] + np.array([timing.time(int(k) - cycle["start"]) for k in n])
        mass = self._design[1]
        period = self._length * math.hypot(self._pc, mass) / (self._pc * C_LIGHT)
        return self._clock + (n - self._turn) * period

    @property
    def cycle(self) -> dict[str, Any] | None:
        """Where the ring is in its ramp: ``state`` (injection, ramping, flattop), ``energy`` (eV), and
        while ramping the turns since it began and to extraction; None for a ring without a ramp."""
        profile, cycle = self.ramp_profile, self._cycle
        if profile is None:
            return None
        if cycle is None:
            return {"ramp": profile.name, "state": "injection", "energy": profile.energy.injection}
        turn = self._turn - cycle["start"]
        now = cycle["timing"].at(turn)
        return {
            "ramp": profile.name,
            "state": "flattop" if self._turn >= cycle["flattop"] else "ramping",
            "energy": float(now["energy"]),
            "turn": turn,
            "time": float(now["time"]),
            "extraction": cycle["extraction"] - cycle["start"],
        }

    def _inject(self, matching: Matching | None = None) -> None:
        if self._injector is not None:  # an accumulator: the bunch comes down its lines, on its pulses
            self._fire("injection")
            return
        matching = matching or self._matching()
        self._coordinates = matching.bunch(self._bunches, self.beam)
        self._pc = self._design[0]
        self._centroids = np.zeros((2, 0, 0))  # a new bunch: the tune monitor starts again
        self._writer.event(
            self._turn,
            "inject",
            particles=len(self._coordinates),
            sigma_zeta=matching.sigma_zeta(self.beam),
            tunes=list(matching.tunes),
        )
        self._trigger("inject", self.buffer_turns // 8)  # the injection's oscillations

    def _matching(self) -> Matching:
        """How a bunch fits the ring now: its one-turn map about the closed orbit, at its start.

        A ring whose errors leave it no closed orbit, or no stable optics, cannot hold a beam, as a
        real one could not: the injector still sends the bunch the design asks for (matched to the
        ring without its errors, on its design orbit), the run says so, and the beam is lost.
        """
        where = f"{self.lattice.branch(self.branch).name}'s start"
        try:
            return _matched(self._session, self._matching_options, where)
        except Exception as error:  # noqa: BLE001 - the engines' own errors, whichever engine
            if self.errors is None:
                raise
            reason = str(error).splitlines()[0][:160]
        design = self._worker.open_session(self.lattice, self.branch, self.options, self.values)
        try:
            matching = _matched(design, self._matching_options, where)
        finally:
            design.close()
        name = self.lattice.branch(self.branch).name
        warning = (
            f"{name} has no closed orbit or no stable optics with its errors ({reason}): "
            "the bunch is injected as its design asks, and is lost"
        )
        if warning not in self._standing:
            self._standing.append(warning)
            self.warnings = [*self.warnings, warning]
        return matching

    def _momentum_compaction(self) -> float:
        """The ring's momentum compaction, for the RF's check: with its errors, or its design's
        where its errors leave it no optics."""
        request = OpticsRequest(options=Options(fidelity=self.options.fidelity))
        try:
            return self._session.optics(request).momentum_compaction or 0.0
        except Exception:  # noqa: BLE001 - as in _matching
            if self.errors is None:
                raise
        design = self._worker.open_session(self.lattice, self.branch, self.options, self.values)
        try:
            return design.optics(request).momentum_compaction or 0.0
        finally:
            design.close()

    # -- the loop ----------------------------------------------------------------------

    def _loop(self) -> None:
        state = "stopped"
        try:
            while not self._stopping.is_set():
                while self._planned and self._planned[0][0] <= self._turn:  # they queue their commands
                    self._planned.pop(0)[2]()
                while not self._commands.empty():
                    self._commands.get_nowait()()
                if self.turns is not None and self._turn >= self.turns:
                    state = "done"
                    break
                if self._paused.is_set():
                    time.sleep(0.05)
                    continue
                started = time.monotonic()
                first = self._turn
                self._chunk()
                self._writer.set_state("running", self._turn)
                if self.turns is not None and self._turn >= self.turns:
                    state = "done"
                    break
                if self.max_rate:
                    time.sleep(max(0.0, (self._turn - first) / self.max_rate - (time.monotonic() - started)))
        except BaseException as error:  # noqa: BLE001 - kept for whoever waits on the run
            self.error = error
            state = "failed"
            if self._writer is not None:
                self._writer.event(self._turn, "error", message=f"{type(error).__name__}: {error}")
        finally:
            if self._writer is not None:
                try:
                    self._save_captures(final=True)
                    self._writer.flush()
                finally:
                    self._writer.set_state(state, self._turn)
            self._stopped.set()

    def _chunk(self) -> None:
        first, n_bpm = self._turn, len(self.observe)
        if self._firings and self._firings[0].event <= first:  # a bunch crosses the septum this turn
            self._event_turn(self._firings.pop(0))
            return
        turns = self._call_turns(first)
        if self._cycle is not None:  # a call ends where the bunch is extracted
            turns = max(1, min(turns, self._cycle["extraction"] - first))
        if self._firings:  # and before a pulsed injection's or extraction's turn
            turns = max(1, min(turns, self._firings[0].event - first))
        started = time.time()
        if len(self._coordinates) == 0:  # no beam: the BPMs read nothing
            time.sleep(0.05)
            nothing = np.full((n_bpm, turns), np.nan)
            status = np.full((n_bpm, turns), NO_BEAM)
            times = self._turn_times(first, turns)
            self._writer.append(
                first,
                nothing,
                nothing,
                np.zeros((n_bpm, turns)),
                status,
                (started, time.time()),
                times=times[:-1],
            )
            self._centroids, self.tunes = np.zeros((2, 0, 0)), None
            self._turn += turns
            self._clock = float(times[-1])
            # The engine tracked nothing: it is told where the settings are, for the next bunch.
            self._put(self._schedule.advance(self._turn, tracked=False))
            if self._cycle is not None:
                self._after_ramp_chunk(first)
            self._save_captures()
            return
        momentum, ramps = self._schedule.window(first, turns)
        # The bunch about this call's first reference: the last call's was a turn's step below it.
        to = float(momentum[0]) if momentum is not None else self._design[0]
        self._coordinates = rereferenced(self._coordinates, self._pc, to, self._design[1])
        self._pc = to
        times = self._turn_times(first, turns)
        try:
            track = self._session.track_beam(
                self._coordinates,
                turns,
                self.observe,
                self.options,
                ramps=ramps,
                momentum=momentum,
            )
        except BrokenProcessPool:  # the engine's worker died: start another and go on from the same beam
            self._reopen()
            return
        x, y, intensity, status = self._bpms.read(track.x, track.y, track.count)
        slow = self._bpms.systematic(track.x, track.y, track.count)  # the closed-orbit acquisition's
        self._tune_monitor(np.asarray(track.x), np.asarray(track.y), first + turns)
        lost = int(np.count_nonzero(track.lost))
        remaining = np.asarray(track.final)[~np.asarray(track.lost)]
        if lost and len(remaining) == 0:  # the beam is gone: the post-mortem buffer freezes at once
            dark = np.flatnonzero((np.asarray(track.count) == 0).all(axis=0))
            gone = first + int(dark[0]) if len(dark) else first + turns
            self._pending.append(
                {
                    "kind": "post-mortem",
                    "trigger": gone,
                    "first": max(gone - 3 * self.buffer_turns // 4, self._writer.span()[0]),
                    "turns": self.buffer_turns,
                }
            )
            self._writer.protect_from = min(c["first"] for c in self._pending)
        finished = time.time()
        self._writer.append(first, x, y, intensity, status, (started, finished), slow=slow, times=times[:-1])
        rate = turns / max(finished - started, 1e-6)
        self._rate = rate if self._rate is None else 0.7 * self._rate + 0.3 * rate
        self._coordinates = remaining
        self._pc = float(momentum[-1]) if momentum is not None else self._design[0]
        self._turn += turns
        self._clock = float(times[-1])
        self._put(self._schedule.advance(self._turn))
        if lost:
            self._writer.event(self._turn, "loss", particles=lost, remaining=len(self._coordinates))
        if self._cycle is not None:
            self._after_ramp_chunk(first)
        self._save_captures()

    def _put(self, values: Mapping[tuple[str, str], float]) -> None:
        """Settings into the ring's engine session, outside an engine call."""
        if not values:
            return
        try:
            self._session.update(self._engine_values(values))
        except BrokenProcessPool:  # as while tracking: another worker, at the run's values (these with them)
            self._reopen()

    def _reopen(self) -> None:
        """The engine's worker died: the ring's session in another one, at the run's values."""
        self._session = self._worker.open_session(
            self.lattice, self.branch, self.options, self._engine_values()
        )
        self._writer.event(self._turn, "engine restarted")

    def _event_turn(self, firing: Firing) -> None:
        """The turn a pulsed injection or extraction happens on, tracked in parts (``transfer.py``) with
        the kickers at that turn's pulses: the bunch injected joins the stored one where it lands, or the
        stored one leaves into the line after the ring. Its BPMs read the turn as on any other."""
        turn = self._turn
        momentum, moving = self._schedule.at(turn)
        if momentum is not None:
            raise RuntimeError("pulses fire at a fixed energy, not while the ring ramps")
        self._session.update(self._on_ring(self._engine_values()) | moving)
        started, stored = time.time(), len(self._coordinates)
        kicks = {self.lattice.placement(o).name: v for (o, _), v in firing.peaks.items()}
        if firing.which == "injection":
            bunch = self._injector.bunch()
            arriving, in_lines = self._transfer.deliver(self._lines, bunch, self._line_options)
            done = self._transfer.injection_turn(
                self._session, self._coordinates, arriving, self.observe, self.options
            )
            detail = {"sent": len(bunch), "lost_in_lines": in_lines, "stored": stored, "kicks": kicks}
        else:
            line = self._lines[self._transfer.after.branch]
            done, entering, out = self._transfer.extraction_turn(
                self._session, line, self._coordinates, self.observe, self.options, self._line_options
            )
            self.extracted.append((turn, done.left[out.kept]))
        finished = time.time()
        x, y, count = done.x[:, None], done.y[:, None], done.count[:, None]
        readings = self._bpms.read(x, y, count)
        times = self._turn_times(turn, 1)
        self._writer.append(
            turn, *readings, (started, finished), slow=self._bpms.systematic(x, y, count), times=times[:-1]
        )
        self._coordinates = done.particles
        self._turn += 1
        self._clock = float(times[-1])
        due = self._schedule.advance(self._turn)
        # The kickers at their own settings again: a call's ramps set any pulse still to come, and a ring
        # left without beam tracks nothing to set them.
        self._session.update(
            self._engine_values(due | {key: self._value(key, self._turn) for key in firing.keys})
        )
        if firing.which == "injection":
            joined = len(arriving)
            self._writer.event(turn, "inject", particles=joined, **detail)
            self._trigger("inject", self.buffer_turns // 8)  # the injection's oscillations
            self._centroids = np.zeros((2, 0, 0))  # the tune monitor starts again
        else:
            name = self.lattice.branch(self._transfer.after.branch).name
            centre = entering.mean(axis=0) if len(entering) else np.full(6, np.nan)
            self._writer.event(
                turn,
                "extract",
                into=name,
                particles=len(out.particles),
                left=len(entering),
                lost_in_line=out.lost,
                remaining=len(done.particles),
                kicks=kicks,
                x=float(centre[0]),
                px=float(centre[1]),
                **{k: v for k, v in _bunch_summary(entering).items() if k != "particles"},
            )
            self._trigger("extract", 3 * self.buffer_turns // 4)  # the turns before it
            self._tune_monitor(x, y, self._turn)
        if done.lost:
            self._writer.event(
                self._turn,
                "loss",
                particles=sum(done.lost.values()),
                remaining=len(done.particles),
                at=done.lost,
            )
        self._save_captures()

    @property
    def whole_tune_turns(self) -> int:
        """The turns a whole reading of the tune monitor takes: all of its spectra averaged."""
        return self.tune_turns * (self.tune_spectra + 1) // 2

    def _tune_monitor(self, x: np.ndarray, y: np.ndarray, end: int) -> None:
        """The tune monitor: the spectrum of the beam's own centroid motion, as a BBQ reads it.

        A bunch of finitely many particles moves as a whole a little (the sum of its particles'
        oscillations does not cancel, :meth:`Matching.bunch`), so a sensitive pickup sees the betatron
        tunes without a kick. Every half :attr:`tune_turns` it takes the spectrum of the centroid at
        every BPM together over the last ``tune_turns``; the strongest line of the last
        :attr:`tune_spectra` averaged (since the settings came to rest) is the reading, refined between
        bins. One spectrum alone can be 2e-3 off where quantum excitation happens to cancel the bunch's
        oscillation. Lines below 1.5 synchrotron tunes, at the RF and the energy of these turns, are
        ignored, as the monitor's window does: an accumulator's bunches, injected off momentum, move
        most at Qs.
        """
        block = np.stack([x, y])
        if self._centroids.shape[1] != block.shape[1]:  # a new bunch
            self._centroids = block
            self._spectra.clear()
        else:
            self._centroids = np.concatenate([self._centroids, block], axis=2)
        turns, read = self.tune_turns, False
        while (kept := self._centroids.shape[2]) >= turns:
            first = end - kept
            settled = first >= self._changed + self.ramp_turns
            if not settled or not self._spectra_settled:
                self._spectra.clear()  # those of other tunes
            self._spectra_settled = settled
            self._spectra.append([pickups_spectrum(plane[:, :turns]) for plane in self._centroids])
            self._centroids = self._centroids[:, :, turns // 2 :]
            read = True
        if not read:
            return
        low = 1.5 * self._synchrotron_tune()
        reading = {
            plane: strongest_line(np.mean([s[k] for s in self._spectra], axis=0), turns, low)
            for k, plane in enumerate(("x", "y"))
        }
        if not all(map(math.isfinite, reading.values())):
            self.tunes = None
            return
        self.tunes = reading | {
            "turn": first + turns,
            "turns": turns * (len(self._spectra) + 1) // 2,
            "settled": bool(settled),
        }

    def _synchrotron_tune(self) -> float:
        """The ring's synchrotron tune now: its RF as set, or as a ramp's program has it, at the beam's
        energy; 0 without synchrotron motion."""
        if self._compaction is None:
            return 0.0
        values, program = self.values, self._schedule.program
        if program is not None:
            _, now = program.values(np.array([self._turn]))
            values = values | {key: float(v[0]) for key, v in now.items()}
        return synchrotron_tune(self.lattice, self.branch, self._compaction, values, self._pc)


def _matched(session, options: Options, where: str) -> Matching:
    """A bunch's matching to a session's ring: its one-turn map about its closed orbit."""
    orbit = session.orbit(OrbitRequest(options=options))
    closed = np.array([orbit.x[-1], orbit.px[-1], orbit.y[-1], orbit.py[-1], orbit.zeta[-1], orbit.delta[-1]])
    return ring_matching(session, closed, options, where)


#: The species whose synchrotron radiation a ring tracks unless its run says otherwise (the user,
#: 2026-11-11): electrons and positrons. Protons and ions radiate little, and are tracked without it.
RADIATING_SPECIES = frozenset({"electron", "positron"})


def default_effects(lattice: Lattice, branch: str, engine: str) -> frozenset[Effect]:
    """What acts in a ring unless its run says otherwise: the RF, and for electrons and positrons
    synchrotron radiation (mean damping, and quantum excitation with it) where the engine tracks it.
    Not whether the ring ramps or has pulsed kickers: a run, or a task, states its effects to differ."""
    conditions = lattice.initial_conditions(branch)
    species = conditions.reference.species_ref if conditions and conditions.reference else None
    return frozenset({Effect.LONGITUDINAL}) | (
        _radiation(engine) if species in RADIATING_SPECIES else frozenset()
    )


def _radiation(engine: str) -> frozenset[Effect]:
    """The synchrotron radiation an engine tracks: mean damping, and quantum excitation with it."""
    effects = find_engine(engine).capabilities().effects
    wanted = (Effect.RADIATION_DAMPING, Effect.QUANTUM_EXCITATION)
    return frozenset(e for e in wanted if effects.get(e) is Support.NATIVE)


def _bunch_summary(bunch: np.ndarray) -> dict[str, Any]:
    """What an extracted bunch is like: particles, rms emittances (m rad, at the ring's start, with
    dispersion), momentum spread and offset, bunch length (m)."""
    if len(bunch) < 2:
        return {"particles": len(bunch)}

    def emittance(u, up):
        u, up = u - u.mean(), up - up.mean()
        return float(math.sqrt(max((u * u).mean() * (up * up).mean() - (u * up).mean() ** 2, 0.0)))

    return {
        "particles": len(bunch),
        "emittance_x": emittance(bunch[:, 0], bunch[:, 1]),
        "emittance_y": emittance(bunch[:, 2], bunch[:, 3]),
        "sigma_delta": float(bunch[:, 5].std()),
        "delta": float(bunch[:, 5].mean()),
        "sigma_zeta": float(bunch[:, 4].std()),
    }


def run_ring(
    lattice: Lattice, branch: str, directory: str | Path, **options: Any
) -> RingRun:  # pragma: no cover - a convenience for notebooks
    """Start a :class:`RingRun` (see its arguments) and return it, tracking."""
    return RingRun(lattice, branch, directory, **options).start()
