"""Sessions, and computations that span branches or time, for any engine (ADR 0006).

An :class:`Engine` opens a :class:`Session` on one branch of a lattice: it
builds its own model once, then takes :meth:`Session.update` calls that
change parameter values in place, the way a virtual machine's settings and
hidden errors change. Values are keyed ``(occurrence id, parameter path)``,
as the power circuits produce them (``MagneticMultipoleP.Kn1``,
``BodyShiftP.x_offset``), and replace the lattice's values.

On top of sessions, and the same for every engine:

- :func:`machine_optics` computes every branch: rings from their periodic
  solution, lines from their own initial conditions or from the optics of
  the branch they fork from;
- :func:`quasi_static` follows a :class:`Program` of settings over a machine
  cycle by evaluating snapshots, an approximation that holds while settings
  change slowly compared with the beam's dynamics.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Protocol

from eicvibe.domain.lattice import (
    GROUP_TYPES,
    ElementKind,
    Lattice,
    PlacedElement,
    Route,
    Segment,
    has_fields,
    route_problems,
)
from eicvibe.geometry.floor import IDENTITY, Frame, element_motion

from .contracts import (
    BeamTrack,
    Capabilities,
    Computation,
    EngineUnavailable,
    OpticsProfile,
    OpticsRequest,
    OpticsResult,
    Options,
    OrbitRequest,
    OrbitResult,
    Ramp,
    TimeScale,
    TrackRequest,
    TrackResult,
    TwissInit,
    UnsupportedRequest,
)

type Values = Mapping[tuple[str, str], float]

#: Parameters that settings and errors change, which sessions update in place:
#: multipole strengths and rolls, RF voltage and phase, solenoid strength, and
#: an element's displacement, roll, pitch and yaw.
SETTINGS = frozenset(
    {f"MagneticMultipoleP.{p}{n}{suffix}" for p in ("Kn", "Ks") for n in range(11) for suffix in ("", "L")}
    | {f"MagneticMultipoleP.tilt{n}" for n in range(11)}
    | {
        "RFP.voltage",
        "RFP.phase",
        "SolenoidP.Ksol",
        "BodyShiftP.x_offset",
        "BodyShiftP.y_offset",
        "BodyShiftP.z_rot",
        "BodyShiftP.x_rot",
        "BodyShiftP.y_rot",
    }
)
#: A bend's own field, per length or integrated.
_DIPOLE_FIELDS = frozenset({"MagneticMultipoleP.Kn0", "MagneticMultipoleP.Kn0L"})


class Session(Protocol):
    """What callers see of an engine's session on a branch. Adapters implement it by subclassing
    :class:`~.adapter.EngineSession`, which makes the contract's checks; proxies (the worker's
    ``RemoteSession``) only match it."""

    engine: str
    branch: str

    def update(self, values: Values) -> None: ...

    def optics(self, request: OpticsRequest) -> OpticsResult: ...

    def orbit(self, request: OrbitRequest) -> OrbitResult: ...

    def track(self, request: TrackRequest) -> TrackResult: ...

    def track_beam(
        self,
        coordinates,
        turns: int,
        observe: Sequence[str],
        options: Options,
        start: str | None = None,
        end: str | None = None,
        ramps: Sequence[Ramp] = (),
        momentum: Any = None,
    ) -> BeamTrack:
        """Track particles (rows of x, px, y, py, zeta, delta) for ``turns`` turns, recording centroids.

        With ``start`` or ``end`` (occurrences), once through that part of the branch, as a line.
        With ``ramps`` (a ring's turns only), settings move turn by turn while it tracks; the session
        is left at their values after the last turn. With ``momentum`` (a ring's turns, the RF acting),
        the reference momentum moves, a synchrotron's ramp: ``pc`` (eV) during each turn; see
        :meth:`~.adapter.EngineSession.track_beam`.
        """
        ...

    def close(self) -> None: ...


class Engine(Protocol):
    """What callers see of an engine. Adapters subclass :class:`~.adapter.EngineAdapter`, and every
    registered engine passes ``tests/engines/test_conformance.py`` (ADR 0006)."""

    name: str

    def available(self) -> bool:
        """Whether the engine's software is installed (a cheap check; starting it may still fail)."""
        ...

    def capabilities(self) -> Capabilities: ...

    def open(
        self, lattice: Lattice, branch: str, options: Options | None = None, values: Values | None = None
    ) -> Session: ...


def span(occurrences: Sequence[str], start: str | None, end: str | None, engine: str) -> list[str]:
    """The occurrences from ``start`` to ``end`` (included; by default the first and last), in beam order."""
    try:
        a = occurrences.index(start) if start else 0
        b = occurrences.index(end) if end else len(occurrences) - 1
    except ValueError:
        raise UnsupportedRequest(
            engine, [f"{start if start not in occurrences else end} is not in this branch"]
        ) from None
    if b < a:
        raise UnsupportedRequest(engine, [f"{end} comes before {start}: a part of a branch runs forward"])
    return list(occurrences[a : b + 1])


def kinds_of(lattice: Lattice, branch: str) -> frozenset[ElementKind]:
    return frozenset(p.kind for p in lattice.layout(branch).placements)


def require(
    capabilities: Capabilities,
    lattice: Lattice,
    branch: str,
    options: Options,
    computation: Computation | None = None,
    time_scale: TimeScale | None = None,
) -> None:
    """Raise :class:`UnsupportedRequest` unless the engine can do this on this branch.

    Without a computation, what any computation would need: what opening a session checks.
    """
    if time_scale is None:
        periodic = lattice.layout(branch).periodic
        time_scale = TimeScale.EQUILIBRIUM if periodic else TimeScale.SINGLE_PASS
    reasons = capabilities.gaps(options, computation, time_scale, kinds_of(lattice, branch))
    reasons += beyond_lattice_engines(lattice, branch)
    if reasons:
        raise UnsupportedRequest(capabilities.engine, reasons)


def beyond_lattice_engines(lattice: Lattice, branch: str) -> list[str]:
    """What no lattice engine here models on a branch, whatever its capabilities (ADR 0012).

    An electron gun (``EGun``) starts its beam at rest at the cathode, which only tracking in time
    follows. Magnets given as fields (``BnN``, ``Bsol``) need the reference momentum at each to be
    normalized. They are how a line that accelerates its beam from a gun is described: its momentum
    along it comes from tracking the beam, slow and space-charge dominated at first, with an
    injector code.
    """
    layout = lattice.layout(branch)
    key = (lattice.digest, layout.id)
    if key not in _BEYOND:
        _BEYOND[key] = _beyond(lattice, layout.id)
    return list(_BEYOND[key])


_BEYOND: dict[tuple[str, str], tuple[str, ...]] = {}


def _beyond(lattice: Lattice, branch: str) -> tuple[str, ...]:
    layout = lattice.layout(branch)
    reasons = []
    if guns := [p.name for p in layout.placements if p.kind is ElementKind.EGUN]:
        reasons.append(
            f"{layout.branch.name} has an electron gun ({', '.join(guns)}): its beam starts at rest at the "
            "cathode, which only an injector code tracking it in time follows (ADR 0012)"
        )
    fields = [p.name for p in layout.placements if has_fields(p.element.MagneticMultipoleP)]
    fields += [p.name for p in layout.placements if p.element.SolenoidP and p.element.SolenoidP.Bsol]
    if fields:
        shown = ", ".join(fields[:3]) + (", ..." if len(fields) > 3 else "")
        reasons.append(
            f"{len(fields)} magnets of {layout.branch.name} are given as fields ({shown}): normalizing them "
            "needs the reference momentum at each, which an accelerating injector line only has from an "
            "injector code that tracks its beam (ADR 0012)"
        )
    return tuple(reasons)


def effective(placed: PlacedElement, values: Values) -> dict[str, dict[str, Any]]:
    """Parameter groups of an occurrence (definition, overrides) with ``values`` applied.

    A value of a bend's ``Kn0`` (or ``Kn0L``) gives its field, 0 included: the reference field its angle
    implies is for a bend whose field nothing gives (ADR 0003).
    """
    groups: dict[str, dict[str, Any]] = {}
    for name in GROUP_TYPES:
        group = getattr(placed.element, name, None)
        if group is not None:
            groups[name] = group.model_dump()
    for (occurrence, path), value in values.items():
        if occurrence == placed.id:
            group, _, parameter = path.partition(".")
            groups.setdefault(group, {})[parameter] = value
            if placed.kind is ElementKind.BEND and path in _DIPOLE_FIELDS:
                groups.setdefault("BendP", {})["Kn0_from_g_ref"] = False
    return groups


def initial_conditions(lattice: Lattice, branch: str) -> TwissInit | None:
    """A line's own initial optics, from its BeginningEle's TwissP (and ParticleP orbit)."""
    conditions = lattice.initial_conditions(branch)
    twiss = conditions.twiss if conditions else None
    if twiss is None or not twiss.beta_a or not twiss.beta_b:
        return None
    p = conditions.particle
    orbit = {} if p is None else {"x": p.x, "px": p.px, "y": p.y, "py": p.py, "zeta": p.z, "delta": p.pz}
    return TwissInit(
        **orbit,
        beta_x=twiss.beta_a,
        alpha_x=twiss.alpha_a,
        beta_y=twiss.beta_b,
        alpha_y=twiss.alpha_b,
        eta_x=twiss.eta_x,
        etap_x=twiss.etap_x,
        eta_y=twiss.eta_y,
        etap_y=twiss.etap_y,
    )


def machine_optics(
    engine: Engine,
    lattice: Lattice,
    *,
    values: Values | None = None,
    options: Options | None = None,
    branches: Iterable[str] | None = None,
    notes: dict[str, str] | None = None,
    inside: bool = False,
) -> dict[str, OpticsResult]:
    """Optics of every branch (or those named), by branch id.

    A ring uses its periodic solution. A line starts from its own initial
    conditions, or else from the optics at the fork that leads to its start
    in a branch computed before it, on its own axis past the patches it starts
    with (:func:`entry_orbit`). A line with neither is reported missing
    from the result rather than given invented optics.

    With ``notes``, it receives for every branch how its optics were started,
    or why it has none, and a branch the engine cannot compute is noted
    instead of stopping the others (an unavailable engine still raises).
    With ``inside``, engines that can also report the optics inside elements.
    """
    values = values or {}
    options = options or Options()
    wanted = (
        {lattice.layout(b).id for b in branches} if branches is not None else {b.id for b in lattice.branches}
    )
    results: dict[str, OpticsResult] = {}
    found: dict[str, str] = {}
    pending = [b.id for b in lattice.branches if b.id in wanted]
    progress = True
    while pending and progress:
        progress = False
        for branch in list(pending):
            layout = lattice.layout(branch)
            if beyond := beyond_lattice_engines(lattice, branch):
                pending.remove(branch)
                found[branch] = f"not for a lattice engine: {beyond[0]}"
                continue
            if layout.periodic:
                start, origin = None, "periodic solution"
            elif (start := initial_conditions(lattice, branch)) is not None:
                origin = "initial conditions"
            else:
                start, origin = _from_fork(lattice, branch, results)
            if not layout.periodic and start is None:
                if any(_lands_at_start(e) and e.from_branch in pending for e in lattice.forks_into(branch)):
                    continue  # its parent comes first
                pending.remove(branch)
                found[branch] = (
                    "no initial conditions, and no fork from a branch with optics leads to its start"
                )
                continue
            pending.remove(branch)
            progress = True
            try:
                session = engine.open(lattice, branch, options, values)
                try:
                    request = OpticsRequest(options=options, initial=start, inside=inside)
                    results[branch] = session.optics(request)
                finally:
                    session.close()
            except EngineUnavailable:
                raise
            except Exception as error:  # noqa: BLE001 - reported per branch when notes are wanted
                if notes is None:
                    raise
                found[branch] = f"failed: {error}"
                continue
            found[branch] = origin
    for branch in pending:  # waiting on a parent that never got optics
        found[branch] = "no initial conditions, and no fork from a branch with optics leads to its start"
    if notes is not None:
        notes.update(found)
    return results


def _lands_at_start(edge) -> bool:
    """Whether a fork lands where its branch starts: at the start, or at s = 0 (a septum's entrance)."""
    return edge.to_occurrence is None or edge.s_to == 0.0


def _from_fork(
    lattice: Lattice, branch: str, results: Mapping[str, OpticsResult]
) -> tuple[TwissInit | None, str]:
    """The optics at a fork into this branch's start, from a branch already computed, and its name.

    The orbit is moved onto the line's design orbit past the patches it starts with
    (:func:`entry_orbit`): where the extraction puts the beam."""
    for edge in lattice.forks_into(branch):
        if _lands_at_start(edge) and edge.from_branch in results:
            name = lattice.placement(edge.id).name
            # A fork is thin: its exit is where it is.
            there = results[edge.from_branch].at(edge.id)
            return (
                shifted(there, entry_orbit(lattice, branch, edge.to_occurrence)),
                f"fork {name} in {lattice.branch(edge.from_branch).name}",
            )
    return None, ""


def entry_orbit(lattice: Lattice, branch: str, at: str | None = None) -> dict[str, float]:
    """The orbit (x, px, y, py) at ``at`` (the branch's start when None) that the patches a line
    starts with there turn into its design orbit; zero where it starts without patches.

    A line leaving a ring is laid out from the ring's orbit by patches at its start: the
    extracted beam crosses the septum off the stored orbit, and off its slope (the EIN's ETL,
    36.2 mm and 1.75 mrad; the RTE, 15 mm and 3.1 mrad). The ring's extraction kickers put the
    beam there, so a line's optics start on its own axis past the patches. The beam's own
    trajectory, with whatever the kickers are set to, is what tracking shows (ADR 0007).

    A line whose design beam comes in elsewhere says so by the ``ParticleP`` of its
    BeginningEle: the RTE of the EIN's 18 GeV ring, whose septa steer out what its kickers
    leave (1 mm, 0.5 mrad).
    """
    placements = lattice.layout(branch).placements
    k = 0 if at is None else next(i for i, p in enumerate(placements) if p.id == at)
    given = lattice.initial_conditions(branch)
    if given is not None and given.particle is not None and k <= 1:  # at its start, or just after it
        return {name: getattr(given.particle, name) for name in ("x", "px", "y", "py")}
    frame = Frame()
    for placed in placements[k:]:
        if placed.length != 0.0:
            break
        motion = element_motion(placed.element)
        if placed.kind is not ElementKind.PATCH and motion != ((0.0, 0.0, 0.0), IDENTITY):
            break
        frame = frame.then(*motion)
    if frame == Frame():
        return {"x": 0.0, "px": 0.0, "y": 0.0, "py": 0.0}
    # The design orbit past the patches is the exit frame's axis: where that straight line
    # crosses the entrance plane, and its direction there.
    (x, y, z), axis = frame.r, (frame.w[0][2], frame.w[1][2], frame.w[2][2])
    return {"x": x - z * axis[0] / axis[2], "px": axis[0], "y": y - z * axis[1] / axis[2], "py": axis[1]}


def shifted(optics: TwissInit, orbit: Mapping[str, float]) -> TwissInit:
    """``optics`` with ``orbit`` added to its orbit."""
    if not any(orbit.values()):
        return optics
    return TwissInit(**(optics.model_dump() | {k: getattr(optics, k) + v for k, v in orbit.items()}))


def route_start(
    engine: Engine,
    lattice: Lattice,
    route: Route,
    *,
    values: Values | None = None,
    options: Options | None = None,
) -> tuple[TwissInit, str]:
    """The optics (and orbit) where a route starts, and where they come from.

    Its first branch's own initial conditions where the route starts with that branch, else the
    optics of the whole machine there: a ring's periodic solution, a line's from its own start
    or the fork it starts from.
    """
    first = route.segments[0]
    ids = [p.id for p in lattice.layout(first.branch).placements]
    at = ids.index(first.start)
    start = initial_conditions(lattice, first.branch) if at == 0 else None
    if start is not None:
        return start, f"{lattice.branch(first.branch).name}'s initial conditions"
    whole = machine_optics(engine, lattice, values=values or {}, options=options or Options())
    if first.branch not in whole:
        raise UnsupportedRequest(engine.name, [f"no optics where route {route.name} starts"])
    start = whole[first.branch].start if at == 0 else whole[first.branch].at(ids[at - 1])
    return (
        start,
        f"the optics of {lattice.branch(first.branch).name} at {lattice.placement(first.start).name}",
    )


def route_optics(
    engine: Engine,
    lattice: Lattice,
    route: Route,
    *,
    values: Values | None = None,
    options: Options | None = None,
    inside: bool = False,
    notes: dict[str, str] | None = None,
) -> OpticsResult:
    """The optics along a route: transported from its start through its segments, one pass.

    A route starts from its first branch's own initial conditions when it starts where that
    branch does, else from the optics of the whole machine there (a ring's periodic solution,
    a line's from its fork). In a ring the route carries the beam's own optics, not the ring's
    periodic ones: what an injected beam sees. In a ring the beam is stored in (the route's
    ``stored``, an accumulator) the beam has the ring's periodic optics, and leaves on them.
    Leaving a ring it is accelerated in (``accelerated``), the optics go on unchanged at the next
    branch's momentum: the ring's magnets ramp with the beam.
    Each segment starts on its branch's design orbit: an offset where a fork lands (an
    injection's) is the beam's trajectory, which tracking shows, not part of the optics; a line
    that starts with patches (an extraction line laid out off the ring's orbit) starts on its
    axis past them (:func:`entry_orbit`). A
    route whose reference momentum changes at a join is refused, unless it leaves a ring it is
    accelerated in. Positions
    ``s`` are along the route; ``branch`` is ``route:<name>``.
    """
    values = values or {}
    options = options or Options()
    if problems := route_problems(lattice, route):
        raise UnsupportedRequest(engine.name, problems)
    start, origin = route_start(engine, lattice, route, values=values, options=options)
    sessions: dict[str, Session] = {}
    periodic: dict[str, OpticsResult] = {}
    parts: list[tuple[Segment, OpticsResult]] = []
    try:
        current = start
        for k, segment in enumerate(route.segments):
            if segment.branch not in sessions:
                sessions[segment.branch] = engine.open(lattice, segment.branch, options, values)
            if segment.branch in route.stored:  # the stored beam: the ring's own optics
                if segment.branch not in periodic:
                    periodic[segment.branch] = sessions[segment.branch].optics(OpticsRequest(options=options))
                current = _entrance(lattice, periodic[segment.branch], segment)
            elif k > 0:  # on the line's design orbit past the patches it starts with (an extraction's)
                current = shifted(current, entry_orbit(lattice, segment.branch, segment.start))
            request = OpticsRequest(
                options=options, initial=current, start=segment.start, end=segment.end, inside=inside
            )
            result = sessions[segment.branch].optics(request)
            parts.append((segment, result))
            exit_optics = result.at(result.occurrences[-1])
            current = TwissInit(**(exit_optics.model_dump() | {"x": 0.0, "px": 0.0, "y": 0.0, "py": 0.0}))
    finally:
        for session in sessions.values():
            session.close()
    if notes is not None:
        stored = ", ".join(lattice.branch(b).name for b in route.stored)
        rounds = ", ".join(
            f"{n} turn{'s' if n > 1 else ''} round {lattice.branch(b).name}" for b, n in route.turns
        )
        faster = ", ".join(lattice.branch(b).name for b in route.accelerated)
        # read as "from <origin>", as a branch's notes are
        notes[f"route:{route.name}"] = (
            origin
            + (f"; in {stored}, its periodic optics (the beam stored)" if stored else "")
            + (f"; {rounds}" if rounds else "")
            + (f"; accelerated in {faster}, its optics unchanged" if faster else "")
        )
    return _joined(lattice, route, parts)


def _entrance(lattice: Lattice, ring: OpticsResult, segment: Segment) -> TwissInit:
    """A ring's periodic optics at the entrance of a segment's first occurrence, on the axis."""
    ids = [p.id for p in lattice.layout(segment.branch).placements]
    at = ids.index(segment.start)
    optics = ring.start if at == 0 else ring.at(ids[at - 1])
    return TwissInit(**(optics.model_dump() | {"x": 0.0, "px": 0.0, "y": 0.0, "py": 0.0}))


_COLUMNS = (
    "beta_x", "alpha_x", "beta_y", "alpha_y", "mu_x", "mu_y", "eta_x", "etap_x", "eta_y", "etap_y",
    "x", "px", "y", "py",
)  # fmt: skip
_PROFILE = ("beta_x", "alpha_x", "beta_y", "alpha_y", "mu_x", "mu_y", "eta_x", "etap_x", "eta_y", "etap_y")


def _joined(lattice: Lattice, route: Route, parts: list[tuple[Segment, OpticsResult]]) -> OpticsResult:
    """The segments' optics as one result along the route."""
    occurrences: list[str] = []
    s: list[float] = []
    columns: dict[str, list[float]] = {name: [] for name in _COLUMNS}
    profile: dict[str, list[float]] = {name: [] for name in ("s", *_PROFILE)}
    index: list[int] = []
    offset = 0.0
    for segment, result in parts:
        placed = {p.id: p for p in lattice.layout(segment.branch).placements}
        origin = placed[segment.start].s_enter
        first = len(occurrences)
        occurrences += result.occurrences
        s += [offset + v - origin for v in result.s]
        for name in _COLUMNS:
            columns[name] += getattr(result, name)
        if result.profile is not None:
            points = result.profile
            skip = 0 if not profile["s"] else 1  # a segment's first point is the previous one's last
            profile["s"] += [offset + v - origin for v in points.s[skip:]]
            for name in _PROFILE:
                profile[name] += getattr(points, name)[skip:]
            index += [first + k for k in points.index]
        offset += placed[segment.end].s_exit - origin
    head = parts[0][1]
    return OpticsResult(
        engine=head.engine,
        fidelity=head.fidelity,
        effects=head.effects,
        branch=f"route:{route.name}",
        periodic=False,
        occurrences=tuple(occurrences),
        s=tuple(s),
        **{name: tuple(values) for name, values in columns.items()},
        start=head.start,
        method=head.method,
        profile=OpticsProfile(index=tuple(index), **{k: tuple(v) for k, v in profile.items()})
        if all(r.profile is not None for _, r in parts)
        else None,
    )


class Program:
    """Settings that change in time: for each (occurrence, parameter), (time, value) points.

    Values between points are interpolated linearly and held beyond the ends.
    """

    def __init__(self, points: Mapping[tuple[str, str], Iterable[tuple[float, float]]]) -> None:
        self.points = {key: sorted(series) for key, series in points.items()}
        for key, series in self.points.items():
            if not series:
                raise ValueError(f"program {key}: no points")

    def at(self, time: float) -> dict[tuple[str, str], float]:
        values = {}
        for key, series in self.points.items():
            if time <= series[0][0]:
                values[key] = series[0][1]
            elif time >= series[-1][0]:
                values[key] = series[-1][1]
            else:
                for (t0, v0), (t1, v1) in zip(series, series[1:], strict=False):
                    if t0 <= time <= t1:
                        values[key] = v0 + (v1 - v0) * (time - t0) / (t1 - t0) if t1 > t0 else v1
                        break
        return values


def quasi_static(
    session: Session,
    program: Program,
    times: Iterable[float],
    compute: Callable[[Session], Any] | None = None,
) -> list[tuple[float, Any]]:
    """Evaluate ``compute`` (by default the optics) at each time of a slowly changing program.

    A cycle approximated by snapshots: right while settings change slowly
    compared with the beam's dynamics (a synchrotron ramp turn by turn);
    wrong for fast programs such as kicker pulses, which need tracking.
    """
    compute = compute or (lambda s: s.optics(OpticsRequest()))
    results = []
    for time in times:
        session.update(program.at(time))
        results.append((time, compute(session)))
    return results
