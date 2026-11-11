"""A ring's pulsed kickers: the bumps that take a beam into it and out of it (ADR 0019).

The EIN's BAR stacks the linac's bunches into one off-axis: three pulsed kickers make a bump that
brings the stored bunch close to the septum's knife for one turn while the next bunch comes out of the
septum beside it, and another program of the same kickers takes the merged bunch over the knife into
the ETL (Lobach et al., NIM A 2026, §4.3, Fig. 7). Their pulses are 220 ns half-sines and the BAR's
turn is 122 ns, so a pulse centred on the bunch has ended when the bunch comes round again.

A :class:`RingPulses` holds what the machine's designers decided, as people edit it in a machine
folder (``pulses/<name>.yaml``): the ring, the route its beam comes in and goes out by, the pulses'
shape, length and pulse-to-pulse jitter, and for each program (``injection``, ``extraction``) the
kicks. Each kick's pulse peaks as the bunch passes its kicker: on the passage nearest the bunch's at
the septum, or ``turn`` passages before or after it, ``delay`` seconds late. :func:`waveform` gives
the pulse as a function of time, so a kicker's setting on every turn is its waveform where the bunch
passes it (``eicvibe.virtual.pulses``).
"""

import math
from enum import StrEnum
from typing import Any

from pydantic import Field

from ..lattice import ElementKind, Lattice
from ..lattice._base import DomainModel, Label, NonNegativeReal, PositiveReal, Real

PROGRAMS = ("injection", "extraction")


class PulseShape(StrEnum):
    HALF_SINE = "half-sine"
    """A half period of a sine, from zero to zero over the pulse's ``width`` (a resonant discharge)."""


class Kick(DomainModel):
    """One kicker's pulse in a program."""

    kicker: Label = Field(description="The kicker's name in the ring")
    parameter: str = Field(
        "Kn0L", description="What it sets: Kn0L means MagneticMultipoleP.Kn0L (horizontal; Ks0L vertical)"
    )
    peak: Real = Field(description="The setting at the pulse's peak, in the lattice's units (rad for Kn0L)")
    turn: int = Field(
        0,
        description="Peaks on the bunch's passage nearest its passage at the septum, or this many before (-)",
    )
    delay: Real = Field(0.0, description="s: the peak after the bunch passes the kicker")

    @property
    def path(self) -> str:
        """The lattice parameter it sets, in full."""
        return self.parameter if "." in self.parameter else f"MagneticMultipoleP.{self.parameter}"


class PulseAim(DomainModel):
    """What a program's kicks are found to do, by tracking on the lattice (``eicvibe pulses --solve``)."""

    separation: NonNegativeReal | None = Field(
        None,
        description="Injection: a closed bump that puts the stored orbit this far (m) inside the injected "
        "beam where it lands (three kickers)",
    )
    onto_axis: bool = Field(
        False,
        description="Extraction: the stored bunch's centre into the line on its axis, past its patches "
        "(two kickers)",
    )
    vary: tuple[Label, ...] = Field(
        (), description="The kickers whose peaks are found; the others keep theirs (by default: all)"
    )


class PulseProgram(DomainModel):
    """The kicks that make one event: a bunch injected, or the stored bunch extracted."""

    kicks: tuple[Kick, ...] = Field(min_length=1)
    description: str = ""
    aim: PulseAim | None = None

    def varied(self) -> tuple[Kick, ...]:
        """The kicks whose peaks its aim finds."""
        names = (
            set(self.aim.vary) if self.aim is not None and self.aim.vary else {k.kicker for k in self.kicks}
        )
        return tuple(k for k in self.kicks if k.kicker in names)


class RingPulses(DomainModel):
    """A ring's pulsed kickers: their waveform and their programs (see the module)."""

    name: Label
    branch: Label = Field(description="The ring's branch name")
    route: Label = Field(
        description="The route (routes.yaml) that brings the beam to the ring and takes it on: the "
        "injected beam comes down its branches before the ring, the extracted one goes into the next"
    )
    shape: PulseShape = PulseShape.HALF_SINE
    width: PositiveReal = Field(description="s: the pulse's length, from zero to zero")
    jitter: NonNegativeReal = Field(0.0, description="The rms of each pulse's peak, relative, pulse to pulse")
    injection: PulseProgram | None = None
    extraction: PulseProgram | None = None
    source: dict[str, Any] = Field(default_factory=dict, description="Where the numbers came from")

    def program(self, which: str) -> PulseProgram:
        program = getattr(self, which) if which in PROGRAMS else None
        if program is None:
            raise ValueError(f"{self.branch} has no {which} pulses")
        return program

    def waveform(self, tau: float) -> float:
        """The pulse at ``tau`` s from its peak, as a fraction of the peak."""
        return waveform(self.shape, self.width, tau)


def waveform(shape: PulseShape, width: float, tau: float) -> float:
    """A pulse ``width`` s long at ``tau`` s from its peak, as a fraction of the peak: a half sine is
    cos(pi tau / width) within half its width of the peak, and nothing outside."""
    if shape is PulseShape.HALF_SINE:
        return math.cos(math.pi * tau / width) if abs(tau) < width / 2 else 0.0
    raise ValueError(f"no pulse shape {shape}")


def pulse_problems(pulses: RingPulses, lattice: Lattice, routes=()) -> list[str]:
    """What keeps a ring's pulses from running: the ring, its route, and each kick's kicker."""
    where = f"pulses {pulses.name}"
    if pulses.branch not in {b.name for b in lattice.branches}:
        return [f"{where}: no branch {pulses.branch}"]
    layout = lattice.layout(pulses.branch)
    if not layout.periodic:
        return [f"{where}: {pulses.branch} is not a ring"]
    problems = []
    route = next((r for r in routes if r.name == pulses.route), None)
    if route is None:
        problems.append(f"{where}: no route {pulses.route}")
    elif layout.id not in {s.branch for s in route.segments}:
        problems.append(f"{where}: route {pulses.route} does not pass through {pulses.branch}")
    elif route.segments[0].branch == layout.id and pulses.injection is not None:
        problems.append(f"{where}: route {pulses.route} starts in {pulses.branch}: nothing to inject")
    if pulses.injection is None and pulses.extraction is None:
        problems.append(f"{where}: it has neither injection nor extraction pulses")
    by_name = {p.name: p for p in layout.placements}
    for which in PROGRAMS:
        program = getattr(pulses, which)
        for kick in program.kicks if program is not None else ():
            placed = by_name.get(kick.kicker)
            if placed is None:
                problems.append(f"{where}: {which}: no {kick.kicker} in {pulses.branch}")
            elif placed.kind not in (ElementKind.KICKER, ElementKind.MULTIPOLE):
                problems.append(f"{where}: {which}: {kick.kicker} is a {placed.kind.value}, not a kicker")
        kickers = [(k.kicker, k.path) for k in program.kicks] if program is not None else []
        if len(set(kickers)) != len(kickers):
            problems.append(f"{where}: {which}: a kicker's setting appears twice")
        aim = program.aim if program is not None else None
        if aim is not None:
            if missing := sorted(set(aim.vary) - {k.kicker for k in program.kicks}):
                problems.append(
                    f"{where}: {which}: its aim varies {', '.join(missing)}, which it does not kick"
                )
            if which == "injection" and aim.separation is None:
                problems.append(f"{where}: injection: its aim needs a separation")
            if which == "extraction" and not aim.onto_axis:
                problems.append(f"{where}: extraction: its aim is onto the line's axis (onto_axis: true)")
    return problems
