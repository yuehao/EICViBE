"""A ring's pulse programs' kicks, found by tracking to their aims (``eicvibe pulses --solve``, ADR 0019).

A program's aim (``pulses/<name>.yaml``) says what its kicks do; this finds their peaks on the
lattice, without RF and radiation (in the one turn a bump stands they change neither the orbit nor
the energy):

- **injection** (``separation``): a closed bump of three kickers on the turn the bunch comes in. The
  stored orbit stands ``separation`` inside the injected beam where it lands (the injected beam's
  design trajectory, tracked down the lines before the ring through their patches) and closes after
  the last kicker.
- **extraction** (``onto_axis``): the stored bunch's centre crosses into the line on its axis (where
  the line's patches put it), from the design orbit, each kick on its own turn (``turn``: -1 the
  passage before the one it leaves on). Two kickers are found.

Kicks the aim does not vary keep their peaks.
"""

from collections.abc import Mapping

import numpy as np

from eicvibe.domain.lattice import Lattice, Route
from eicvibe.domain.machine import RingPulses

from .transfer import RingTransfer, pass_through


def solve_pulses(
    lattice: Lattice, routes: Mapping[str, Route], pulses: RingPulses, *, engine: str = "xsuite"
) -> RingPulses:
    """``pulses`` with the peaks its programs' aims find (see the module); programs without an aim stay."""
    from eicvibe.engines import engine as find_engine
    from eicvibe.engines.contracts import Options

    if pulses.route not in routes:
        raise ValueError(f"pulses {pulses.name}: no route {pulses.route}")
    transfer = RingTransfer.of(lattice, routes[pulses.route], pulses.branch)
    ring = lattice.layout(pulses.branch)
    options, model = Options(), find_engine(engine)
    sessions = {b: model.open(lattice, b, options) for b in (ring.id, *transfer.lines)}
    found: dict[str, dict[str, float]] = {}
    try:
        if pulses.injection is not None and pulses.injection.aim is not None:
            found["injection"] = _injection(lattice, transfer, sessions, pulses, options)
        if pulses.extraction is not None and pulses.extraction.aim is not None:
            found["extraction"] = _extraction(lattice, transfer, sessions, pulses, options)
    finally:
        for session in sessions.values():
            session.close()
    data = pulses.model_dump()
    for which, peaks in found.items():
        for kick in data[which]["kicks"]:
            kick["peak"] = peaks.get(kick["kicker"], kick["peak"])
    if found:
        data["source"] = {
            **data["source"],
            "kicks": f"eicvibe pulses --solve ({engine}) on the lattice files",
        }
    return RingPulses.model_validate(data)


def _keys(lattice: Lattice, pulses: RingPulses, kicks) -> list[tuple[str, str]]:
    by_name = {p.name: p.id for p in lattice.layout(pulses.branch).placements}
    return [(by_name[k.kicker], k.path) for k in kicks]


def _injection(lattice, transfer, sessions, pulses: RingPulses, options) -> dict[str, float]:
    from eicvibe.engines.contracts import OrbitRequest

    program = pulses.injection
    varied = program.varied()
    if len(varied) != 3:
        raise ValueError(
            f"pulses {pulses.name}: a closed injection bump finds three kicks, not {len(varied)}"
        )
    ring = lattice.layout(pulses.branch)
    session = sessions[ring.id]
    ids = [p.id for p in ring.placements]
    landed, _ = transfer.deliver(sessions, np.zeros((1, 6)), options)
    injected = float(landed[0, 0])
    stored = injected - np.sign(injected) * program.aim.separation
    at = ids.index(transfer.landing) - 1  # the exit of the element the beam lands after
    fixed = {
        k: kick.peak for k, kick in zip(_keys(lattice, pulses, program.kicks), program.kicks, strict=True)
    }
    keys = _keys(lattice, pulses, varied)

    def orbit(kicks) -> np.ndarray:
        session.update(fixed | dict(zip(keys, kicks, strict=True)))
        o = session.orbit(OrbitRequest(options=options))
        return np.column_stack([o.x, o.px])

    session.update(dict.fromkeys(fixed, 0.0))
    flat = np.column_stack([(o := session.orbit(OrbitRequest(options=options))).x, o.px])

    def miss(kicks) -> np.ndarray:  # the bump's height where the beam lands, and its closure
        bump = orbit(kicks) - flat
        return np.array([bump[at, 0] - stored, *bump[-1]])

    peaks = _solve(miss, 3, f"pulses {pulses.name}: the injection bump")
    session.update(dict.fromkeys(fixed, 0.0))
    return {k.kicker: float(v) for k, v in zip(varied, peaks, strict=True)}


def _extraction(lattice, transfer, sessions, pulses: RingPulses, options) -> dict[str, float]:
    program = pulses.extraction
    varied = program.varied()
    if len(varied) != 2:
        raise ValueError(f"pulses {pulses.name}: onto the line's axis finds two kicks, not {len(varied)}")
    ring = lattice.layout(pulses.branch)
    session, line = sessions[ring.id], sessions[transfer.after.branch]
    keys = _keys(lattice, pulses, program.kicks)
    turns = sorted({k.turn for k in program.kicks})
    if turns[-1] > 0:
        raise ValueError(f"pulses {pulses.name}: an extraction kick after the turn the bunch leaves on")

    def lands(values) -> np.ndarray:  # where the stored bunch's centre comes into the line
        peaks = {k.kicker: k.peak for k in program.kicks} | dict(
            zip((k.kicker for k in varied), values, strict=True)
        )
        p = np.zeros((1, 6))
        for turn in range(turns[0], 1):
            session.update(
                {
                    key: (peaks[k.kicker] if k.turn == turn else 0.0)
                    for key, k in zip(keys, program.kicks, strict=True)
                }
            )
            if turn < 0:
                p = np.asarray(session.track_beam(p, 1, (), options).final)
        p = pass_through(session, lattice, p, ring.placements[0].id, transfer.leaving, (), options).particles
        p = pass_through(line, lattice, p, transfer.after.start, transfer.after.start, (), options).particles
        return p[0, :2]

    peaks = _solve(lands, 2, f"pulses {pulses.name}: the extraction onto the line's axis")
    session.update(dict.fromkeys(keys, 0.0))
    return {k.kicker: float(v) for k, v in zip(varied, peaks, strict=True)}


def _solve(miss, unknowns: int, what: str) -> np.ndarray:
    """Newton's method from zero, with finite differences of 1e-6."""
    kicks = np.zeros(unknowns)
    for _ in range(8):
        r = miss(kicks)
        if np.abs(r).max() < 1e-10:
            break
        jacobian = np.column_stack([(miss(kicks + 1e-6 * e) - r) / 1e-6 for e in np.eye(unknowns)])
        kicks = kicks - np.linalg.solve(jacobian, r)
    if np.abs(miss(kicks)).max() > 1e-8:
        raise ValueError(f"{what} does not converge")
    return kicks
