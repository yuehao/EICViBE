"""How a beam crosses into a ring and out of it: the turns a pulsed bump injects or extracts on (ADR 0019).

A route that stores its beam in a ring (an accumulator, ``stored`` in routes.yaml) brings the injected
beam down its branches before the ring to where it lands in the ring, and takes the extracted beam from
the ring's fork into the branch after it. On the turn of an injection or an extraction the ring's turn is
tracked in parts, with the kickers at that turn's pulses (:mod:`.pulses`), the bunches crossing where the
lattice's forks and patches say:

- **injection**: the stored bunch goes round from the ring's start to where the injected beam lands
  (the septum's exit); the injected bunch, sent down the lines before the ring, joins it there, and both
  go on to the ring's end;
- **extraction**: the stored bunch goes round to the fork the extracted beam leaves by (the septum's
  entrance). A particle inside the ring's aperture there stays in the ring; the others go into the line,
  where the line's aperture (the septum's knife, seen from the line) takes those that hit the knife.

Apertures (``ApertureP``) act in these passes, in the lines and in the ring's parts, at their elements'
ends: the septum's knife, seen from each beam. The engines do not apply apertures yet (ADR 0006), so on
other turns nothing does. :class:`Injector` makes the bunches sent down the lines, as a route run's are.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import Field

from eicvibe.domain.lattice import Lattice, Route, Segment
from eicvibe.domain.lattice._base import DomainModel
from eicvibe.domain.lattice.parameters import ApertureLocation, ApertureP, ApertureShape
from eicvibe.engines.contracts import Options, TwissInit

from .matching import twiss_bunch

if TYPE_CHECKING:
    from eicvibe.domain.machine import RingPulses
    from eicvibe.store.beams import DeliveredBeam

    from .ring import Beam

TRACKING = "tracking"
"""Where a pass's losses in the engine's own tracking are counted (not at an aperture)."""


class Jitter(DomainModel):
    """Shot-to-shot jitter of the injected bunch's centroid, rms."""

    x: float = Field(5e-5, ge=0, description="m")
    px: float = Field(5e-6, ge=0)
    y: float = Field(5e-5, ge=0, description="m")
    py: float = Field(5e-6, ge=0)
    delta: float = Field(1e-4, ge=0)
    seed: int = 3


class Injector:
    """The bunches an injector sends where a route starts: a sample of the beam it delivers there (ADR
    0012), or a Gaussian matched to the optics there, each moved by the shot-to-shot jitter."""

    def __init__(
        self, beam: Beam, jitter: Jitter, start: TwissInit | None = None, pool: np.ndarray | None = None
    ):
        if start is None and pool is None:
            raise ValueError("an injector sends a delivered beam (pool) or one matched to optics (start)")
        self.beam, self.jitter, self.start, self.pool = beam, jitter, start, pool
        self._bunches = np.random.default_rng(beam.seed)
        self._jitter = np.random.default_rng(jitter.seed)

    def bunch(self) -> np.ndarray:
        """The next bunch (rows of x, px, y, py, zeta, delta)."""
        j, t = self.jitter, self.start
        offset = self._jitter.standard_normal(5) * [j.x, j.px, j.y, j.py, j.delta]
        if self.pool is not None:  # a sample of the delivered beam, moved by the jitter
            count = min(self.beam.particles, len(self.pool))
            particles = self.pool[self._bunches.choice(len(self.pool), size=count, replace=False)]
            return particles + np.insert(offset, 4, 0.0)
        centre = np.array([t.x, t.px, t.y, t.py, t.zeta, t.delta]) + np.insert(offset, 4, 0.0)
        return twiss_bunch(self._bunches, self.beam, t, centre)


def delivered_at(lattice: Lattice, route: Route, beams: Mapping[str, DeliveredBeam]) -> DeliveredBeam | None:
    """The beam an injector delivers where a route starts, of ``beams`` by branch name (a machine
    folder's, ADR 0012): the one at the start of the route's first branch. None without one, or where
    the route starts further on."""
    first = route.segments[0]
    layout = lattice.layout(first.branch)
    return beams.get(layout.branch.name) if layout.placements[0].id == first.start else None


def ring_transfer(
    lattice: Lattice,
    ring: str,
    pulses: RingPulses | None,
    routes: Mapping[str, Route],
    beams: Mapping[str, DeliveredBeam],
) -> dict[str, Any]:
    """What a :class:`~.ring.RingRun` takes for a ring's pulsed kickers: its ``pulses``, the ``route``
    they name (of ``routes``, by name) and the beam ``delivered`` where that starts. Nothing without
    pulses. A ValueError where the pulses' route is missing."""
    if pulses is None:
        return {}
    if pulses.route not in routes:
        name = lattice.branch(ring).name
        raise ValueError(f"{name}'s pulses need the route {pulses.route}, which the machine does not have")
    route = routes[pulses.route]
    return {"pulses": pulses, "route": route, "delivered": delivered_at(lattice, route, beams)}


def tracked_branches(lattice: Lattice, ring: str, route: Route | None) -> list[str]:
    """The branches a ring's run tracks, by id: the ring, and with a ``route`` for its pulses the lines
    its beam comes down and goes on in (ADR 0019)."""
    ring = lattice.layout(ring).id
    return [ring, *RingTransfer.of(lattice, route, ring).lines] if route is not None else [ring]


def inside(aperture: ApertureP, particles: np.ndarray) -> np.ndarray:
    """Which particles an aperture lets through: within its limits (a rectangle; an ellipse with all
    four limits). An inactive aperture, or a shape given by vertices, lets everything through."""
    x, y = particles[:, 0], particles[:, 2]
    keep = np.ones(len(particles), dtype=bool)
    a = aperture
    if not a.aperture_active or a.shape in (ApertureShape.VERTICES, ApertureShape.CUSTOM_SHAPE):
        return keep
    if a.shape is ApertureShape.ELLIPTICAL:
        limits = (a.x_min, a.x_max, a.y_min, a.y_max)
        if any(v is None for v in limits):
            return keep
        xc, yc = 0.5 * (a.x_min + a.x_max), 0.5 * (a.y_min + a.y_max)
        rx, ry = 0.5 * (a.x_max - a.x_min), 0.5 * (a.y_max - a.y_min)
        return ((x - xc) / rx) ** 2 + ((y - yc) / ry) ** 2 <= 1.0
    for value, low, high in ((x, a.x_min, a.x_max), (y, a.y_min, a.y_max)):
        if low is not None:
            keep &= value >= low
        if high is not None:
            keep &= value <= high
    return keep


def _checks(aperture: ApertureP | None) -> tuple[bool, bool]:
    """Whether an element's aperture acts at its entrance, and at its exit."""
    if aperture is None:
        return False, False
    where = aperture.location
    return (
        where in (ApertureLocation.ENTRANCE_END, ApertureLocation.BOTH_ENDS, ApertureLocation.EVERYWHERE),
        where in (ApertureLocation.EXIT_END, ApertureLocation.BOTH_ENDS, ApertureLocation.EVERYWHERE),
    )


@dataclass
class Pass:
    """A bunch once through part of a branch: where it came out, its centroid where it was observed,
    and what the apertures took."""

    particles: np.ndarray
    observed: list[str]
    """The observation points asked for that the part passes, in order."""
    x: np.ndarray
    y: np.ndarray
    count: np.ndarray
    """At each of them: the centroid (m; NaN where none is left) and the particles there."""
    lost: dict[str, int] = field(default_factory=dict)
    """Particles each element's aperture took, by the element's name."""
    stopped: dict[str, np.ndarray] = field(default_factory=dict)
    """Those particles, where the aperture took them."""
    kept: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    """Which of the particles given came through: ``particles`` are those, in order."""


def pass_through(
    session,
    lattice: Lattice,
    particles: np.ndarray,
    start: str,
    end: str,
    observe: Sequence[str],
    options: Options,
) -> Pass:
    """Track ``particles`` once from ``start``'s entrance to ``end``'s exit (occurrences of the session's
    branch, in order), recording their centroid at the ``observe`` points among them, the apertures acting
    at their elements' ends."""
    layout = lattice.layout(session.branch)
    ids = [p.id for p in layout.placements]
    span = layout.placements[ids.index(start) : ids.index(end) + 1]
    observed = [o for o in observe if o in {p.id for p in span}]
    xs = {o: np.nan for o in observed}
    ys = dict(xs)
    counts = dict.fromkeys(observed, 0)
    lost: dict[str, int] = {}
    stopped: dict[str, np.ndarray] = {}
    p = np.asarray(particles, dtype=float).reshape(-1, 6)
    index = np.arange(len(p))

    def track(first: int, last: int) -> None:
        nonlocal p, index
        if first > last or len(p) == 0:
            return
        points = [o for o in observed if o in {q.id for q in span[first : last + 1]}]
        t = session.track_beam(p, 1, points, options, start=span[first].id, end=span[last].id)
        for k, o in enumerate(points):
            xs[o], ys[o], counts[o] = float(t.x[k][0]), float(t.y[k][0]), int(t.count[k][0])
        gone = np.asarray(t.lost)
        if gone.any():  # lost in the engine's tracking: beyond its limits, or unstable
            lost[TRACKING] = lost.get(TRACKING, 0) + int(gone.sum())
        p, index = np.asarray(t.final)[~gone], index[~gone]

    def check(placed) -> None:
        nonlocal p, index
        keep = inside(placed.element.ApertureP, p)
        if not keep.all():
            lost[placed.name] = lost.get(placed.name, 0) + int((~keep).sum())
            stopped[placed.name] = np.vstack([stopped.get(placed.name, np.empty((0, 6))), p[~keep]])
            p, index = p[keep], index[keep]

    begin = 0
    for k, placed in enumerate(span):
        at_entrance, at_exit = _checks(placed.element.ApertureP)
        if at_entrance:
            track(begin, k - 1)
            check(placed)
            begin = k
        if at_exit:
            track(begin, k)
            check(placed)
            begin = k + 1
    track(begin, len(span) - 1)
    return Pass(
        p,
        observed,
        np.array([xs[o] for o in observed]),
        np.array([ys[o] for o in observed]),
        np.array([counts[o] for o in observed]),
        lost,
        stopped,
        index,
    )


@dataclass
class Turn:
    """A ring's turn tracked in parts: the bunch at the ring's start after it, the centroid at each
    observation point (all of the ring's, in order), and what the apertures took."""

    particles: np.ndarray
    x: np.ndarray
    y: np.ndarray
    count: np.ndarray
    lost: dict[str, int] = field(default_factory=dict)
    """Stored particles each aperture took, by element name."""
    kept: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    """Which particles ``particles`` are: on an injection turn, of the stored then the injected ones; on
    an extraction turn, of the stored ones."""
    left: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))
    """On an extraction turn, the particles that left the ring at the fork, where the line starts (before
    its first element): in the order of those entering it."""


@dataclass(frozen=True)
class RingTransfer:
    """Where a route's beam enters a ring and leaves it (see the module)."""

    lattice: Lattice
    ring: str
    """The ring's branch id."""
    route: Route
    before: tuple[Segment, ...]
    """The segments that bring the injected beam to the ring."""
    landing: str | None
    """The ring's occurrence the injected beam enters at (None: the route starts in the ring)."""
    leaving: str | None
    """The ring's fork the extracted beam leaves by (None: the route ends in the ring)."""
    after: Segment | None
    """The segment the extracted beam goes on in."""

    @classmethod
    def of(cls, lattice: Lattice, route: Route, ring: str) -> RingTransfer:
        ring = lattice.layout(ring).id
        mine = [k for k, s in enumerate(route.segments) if s.branch == ring]
        if not mine:
            raise ValueError(f"route {route.name} does not pass through {lattice.branch(ring).name}")
        first, last = mine[0], mine[-1]
        segments = route.segments
        return cls(
            lattice,
            ring,
            route,
            tuple(segments[:first]),
            segments[first].start if first > 0 else None,
            segments[last].end if last + 1 < len(segments) else None,
            segments[last + 1] if last + 1 < len(segments) else None,
        )

    @property
    def injection_route(self) -> Route:
        """The lines before the ring, as a route of their own (where its optics start)."""
        names = tuple(dict.fromkeys(self.lattice.branch(s.branch).name for s in self.before))
        return Route(
            name=f"{self.route.name} into {self.lattice.branch(self.ring).name}",
            branches=names,
            segments=self.before,
        )

    @property
    def lines(self) -> list[str]:
        """The branches besides the ring the transfer tracks in: before it, and the one after."""
        out = [s.branch for s in self.before] + ([self.after.branch] if self.after is not None else [])
        return list(dict.fromkeys(out))

    def _index(self, occurrence: str) -> int:
        return [p.id for p in self.lattice.layout(self.ring).placements].index(occurrence)

    def _occurrence(self, index: int) -> str:
        return self.lattice.layout(self.ring).placements[index].id

    def deliver(
        self, sessions: Mapping[str, object], particles: np.ndarray, options: Options
    ) -> tuple[np.ndarray, dict[str, int]]:
        """Send a bunch from the route's start down the lines before the ring: the particles where they
        land in the ring (its coordinates), and what the lines' apertures took, by element name."""
        lost: dict[str, int] = {}
        p = np.asarray(particles, dtype=float)
        for segment in self.before:
            done = pass_through(
                sessions[segment.branch], self.lattice, p, segment.start, segment.end, (), options
            )
            p = done.particles
            for name, n in done.lost.items():
                lost[name] = lost.get(name, 0) + n
        return p, lost

    def injection_turn(
        self, session, stored: np.ndarray, arriving: np.ndarray, observe: Sequence[str], options: Options
    ) -> Turn:
        """The turn a bunch is injected on: the stored bunch to where the injected one lands, which joins
        it there, and both on to the ring's end. ``session`` is at that turn's settings."""
        if self.landing is None:
            raise ValueError(
                f"route {self.route.name} brings no beam into {self.lattice.branch(self.ring).name}"
            )
        layout = self.lattice.layout(self.ring)
        land = self._index(self.landing)
        upto = (
            pass_through(
                session,
                self.lattice,
                stored,
                layout.placements[0].id,
                self._occurrence(land - 1),
                observe,
                options,
            )
            if land > 0
            else None
        )
        joined = np.vstack([upto.particles if upto is not None else stored, arriving])
        which = np.concatenate(
            [
                upto.kept if upto is not None else np.arange(len(stored)),
                len(stored) + np.arange(len(arriving)),
            ]
        )
        rest = pass_through(
            session, self.lattice, joined, self.landing, layout.placements[-1].id, observe, options
        )
        lost = upto.lost if upto is not None else {}
        return _turn(observe, [upto, rest], rest.particles, lost, which[rest.kept])

    def extraction_turn(
        self,
        session,
        line,
        stored: np.ndarray,
        observe: Sequence[str],
        options: Options,
        line_options: Options,
    ) -> tuple[Turn, np.ndarray, Pass]:
        """The turn the stored bunch is extracted on: round to the fork it leaves by, where those inside
        the ring's aperture just after the fork stay and the rest go into the line (``line``, a session
        of the branch after), through its apertures. ``session`` is at that turn's settings. The turn;
        the particles that left, in the line's coordinates at its start (past its first element, a patch
        where the line leaves off the ring's orbit); and those once through the line's segment."""
        if self.leaving is None or self.after is None:
            raise ValueError(
                f"route {self.route.name} takes no beam out of {self.lattice.branch(self.ring).name}"
            )
        layout = self.lattice.layout(self.ring)
        leave = self._index(self.leaving)
        upto = pass_through(
            session, self.lattice, stored, layout.placements[0].id, self.leaving, observe, options
        )
        p = upto.particles
        stays = np.ones(len(p), dtype=bool)
        if leave + 1 < len(layout.placements):
            following = layout.placements[leave + 1]
            if _checks(following.element.ApertureP)[0]:
                stays = inside(following.element.ApertureP, p)
        line_ids = [q.id for q in self.lattice.layout(self.after.branch).placements]
        first, last = line_ids.index(self.after.start), line_ids.index(self.after.end)
        entering = pass_through(
            line, self.lattice, p[~stays], self.after.start, self.after.start, (), line_options
        )
        out = (
            pass_through(
                line, self.lattice, entering.particles, line_ids[first + 1], self.after.end, (), line_options
            )
            if last > first
            else entering
        )
        rest = (
            pass_through(
                session,
                self.lattice,
                p[stays],
                self._occurrence(leave + 1),
                layout.placements[-1].id,
                observe,
                options,
            )
            if leave + 1 < len(layout.placements)
            else None
        )
        lost = dict(upto.lost)
        for name, n in (rest.lost if rest is not None else {}).items():
            lost[name] = lost.get(name, 0) + n
        staying = upto.kept[stays]
        kept = staying[rest.kept] if rest is not None else staying
        turn = _turn(observe, [upto, rest], rest.particles if rest is not None else p[stays], lost, kept)
        turn = replace(turn, left=p[~stays][entering.kept])
        return turn, entering.particles, out


def _turn(
    observe: Sequence[str],
    parts: list[Pass | None],
    particles: np.ndarray,
    lost: dict[str, int],
    kept: np.ndarray,
) -> Turn:
    """A turn's readings from its parts, each observation point from the part that passed it."""
    x = np.full(len(observe), np.nan)
    y = np.full(len(observe), np.nan)
    count = np.zeros(len(observe), dtype=int)
    index = {o: k for k, o in enumerate(observe)}
    for part in parts:
        if part is None:
            continue
        for o, xv, yv, c in zip(part.observed, part.x, part.y, part.count, strict=True):
            x[index[o]], y[index[o]], count[index[o]] = xv, yv, c
    return Turn(particles, x, y, count, lost, kept)
