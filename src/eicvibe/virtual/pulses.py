"""A ring's pulsed kickers turn by turn: a program fired for one event, as the bunch sees it (ADR 0019).

A kicker's pulse is a function of time (:meth:`RingPulses.waveform`), and the bunch passes the kicker
once a turn, so on each turn it sees the waveform where it passes. A :class:`Firing` is a program fired
for one event, a bunch injected or the stored one extracted: each kick's setting on every turn its
pulse reaches the bunch, its peak drawn with the pulses' jitter. The event's turn is the one on which
the bunch passes the septum: where the injected beam lands in the ring, or the fork the extracted beam
leaves by. A pulse as long as the BAR's (220 ns against its 122 ns turn) reaches the bunch on one turn
when it is centred on it, and on two when it comes late.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

import numpy as np

from eicvibe.domain.lattice import Lattice
from eicvibe.domain.machine.pulses import RingPulses

type Key = tuple[str, str]
"""A setting: (occurrence id, parameter)."""


@dataclass(frozen=True)
class Firing:
    """A program fired for one event: its kicks' settings, turn by turn, added to the kickers' own."""

    which: str
    """``injection`` or ``extraction``."""
    event: int
    """The turn the bunch passes the septum on."""
    values: dict[Key, dict[int, float]] = field(default_factory=dict)
    """Each kick's pulse on each turn it reaches the bunch (turns of the run)."""
    peaks: dict[Key, float] = field(default_factory=dict)
    """Each kick's peak as fired: the program's, with its jitter."""

    @property
    def first(self) -> int:
        """The first turn a pulse reaches the bunch on (the event's, if none does)."""
        return min((t for turns in self.values.values() for t in turns), default=self.event)

    @property
    def last(self) -> int:
        """The last turn a pulse reaches the bunch on (the event's, if none does)."""
        return max((t for turns in self.values.values() for t in turns), default=self.event)

    @property
    def keys(self) -> frozenset[Key]:
        return frozenset(self.values)

    def at(self, turn: int) -> dict[Key, float]:
        """The pulses the bunch sees on ``turn``: each kick's (0 where its pulse is over)."""
        return {key: turns.get(turn, 0.0) for key, turns in self.values.items()}

    def on(self, turns: Iterable[int]) -> dict[Key, np.ndarray]:
        """The pulses on each of ``turns``, per kick."""
        turns = list(turns)
        return {key: np.array([by.get(t, 0.0) for t in turns]) for key, by in self.values.items()}

    def moved(self, event: int) -> Firing:
        """The same pulses for an event on another turn."""
        shift = event - self.event
        values = {key: {t + shift: v for t, v in turns.items()} for key, turns in self.values.items()}
        return replace(self, event=event, values=values)


def fire(
    pulses: RingPulses,
    which: str,
    lattice: Lattice,
    at: str,
    event: int,
    period: float,
    rng: np.random.Generator | None = None,
) -> Firing:
    """Fire ``pulses``' ``which`` program for an event on turn ``event``, the bunch passing occurrence
    ``at`` (the septum's side where it crosses) then; ``period`` is the revolution period (s).

    The bunch passes kicker k on turn n at n T + s_k / v. A kick peaks on the passage nearest the
    bunch's at ``at``, or ``turn`` passages from it, ``delay`` s late; each turn's setting is the
    waveform where the bunch passes then. With ``rng``, each peak is off by the pulses' jitter.
    """
    program = pulses.program(which)
    layout = lattice.layout(pulses.branch)
    placed = {p.name: p for p in layout.placements}
    where = lattice.placement(at)
    circumference = layout.length
    s_event = where.s_enter
    reach = math.ceil((pulses.width / 2 + max((abs(k.delay) for k in program.kicks), default=0.0)) / period)
    values: dict[Key, dict[int, float]] = {}
    peaks: dict[Key, float] = {}
    for kick in program.kicks:
        kicker = placed[kick.kicker]
        middle = 0.5 * (kicker.s_enter + kicker.s_exit)
        nearest = event + round((s_event - middle) / circumference)
        peak_turn = nearest + kick.turn
        peak = kick.peak * (1.0 + pulses.jitter * rng.standard_normal()) if rng is not None else kick.peak
        key = (kicker.id, kick.path)
        turns = range(peak_turn - reach, peak_turn + reach + 1)
        seen = {t: peak * pulses.waveform((t - peak_turn) * period - kick.delay) for t in turns}
        values[key] = {t: v for t, v in seen.items() if v != 0.0}
        peaks[key] = float(peak)
    return Firing(which, event, values, peaks)
