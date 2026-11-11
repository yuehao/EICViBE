"""A ring's pulse programs' kicks found to their aims (``eicvibe pulses --solve``, ADR 0019), on the toy
accumulator: a closed injection bump with the stored orbit a given distance inside the injected beam,
and an extraction onto the line's axis with a kick a turn early."""

import numpy as np
import pytest

pytest.importorskip("xtrack")

from eicvibe.domain.machine import Kick, PulseAim, PulseProgram, RingPulses, pulse_problems  # noqa: E402
from eicvibe.engines import engine  # noqa: E402
from eicvibe.engines.contracts import Options, OrbitRequest  # noqa: E402
from eicvibe.virtual import RingTransfer, pass_through  # noqa: E402
from eicvibe.virtual.bumps import solve_pulses  # noqa: E402
from tests.virtual.accumulator import accumulator, pulses, route  # noqa: E402


def aimed(**programs) -> RingPulses:
    data = pulses(injection=(0.0, 0.0, 0.0), extraction=0.0, early=1e-3).model_dump()
    for which, aim in programs.items():
        data[which]["aim"] = aim
    return RingPulses.model_validate(data)


def test_the_injection_bump_closes_with_the_stored_orbit_inside_the_injected_beam():
    lattice = accumulator()
    found = solve_pulses(lattice, {"fill": route(lattice)}, aimed(injection={"separation": 0.012}))
    assert "eicvibe pulses --solve" in found.source["kicks"]
    assert found.extraction.kicks == aimed().extraction.kicks  # no aim: as it was
    transfer = RingTransfer.of(lattice, route(lattice), "ring")
    ring = lattice.layout("ring")
    ids = [p.id for p in ring.placements]
    names = {p.name: p.id for p in ring.placements}
    session = engine("xsuite").open(lattice, ring.id, Options())
    flat = session.orbit(OrbitRequest())
    session.update({(names[k.kicker], k.path): k.peak for k in found.injection.kicks})
    bumped = session.orbit(OrbitRequest())
    exit_ = ids.index(transfer.landing) - 1  # where the injected beam lands: the septum's exit
    lines = {b: engine("xsuite").open(lattice, b, Options()) for b in transfer.lines}
    landed, _ = transfer.deliver(lines, np.zeros((1, 6)), Options())
    assert bumped.x[exit_] - flat.x[exit_] == pytest.approx(landed[0, 0] - 0.012, abs=1e-9)
    assert (bumped.x[-1] - flat.x[-1], bumped.px[-1] - flat.px[-1]) == pytest.approx((0, 0), abs=1e-9)


def test_the_extraction_lands_the_bunch_on_the_lines_axis_with_a_kick_a_turn_early():
    """K_3, after the septum, a turn early, and K_1 at the ring's start: their phases at the septum differ
    (K_2, 1 m before it, would give the bunch about the angle it gives it offset). K_2 stays off."""
    lattice = accumulator()
    program = PulseProgram(
        kicks=(
            Kick(kicker="K_1", peak=0.0),
            Kick(kicker="K_2", peak=0.0),
            Kick(kicker="K_3", peak=0.0, turn=-1),
        ),
        aim=PulseAim(onto_axis=True, vary=("K_1", "K_3")),
    )
    data = aimed().model_dump() | {"extraction": program.model_dump()}
    found = solve_pulses(lattice, {"fill": route(lattice)}, RingPulses.model_validate(data))
    kicks = {k.kicker: k for k in found.extraction.kicks}
    assert kicks["K_3"].turn == -1 and kicks["K_2"].peak == 0.0
    assert 1e-3 < abs(kicks["K_1"].peak) < 0.02 and 1e-3 < abs(kicks["K_3"].peak) < 0.02
    transfer = RingTransfer.of(lattice, route(lattice), "ring")
    ring = lattice.layout("ring")
    names = {p.name: p.id for p in ring.placements}
    session = engine("xsuite").open(lattice, ring.id, Options())
    line = engine("xsuite").open(lattice, transfer.after.branch, Options())
    key = {n: (names[n], "MagneticMultipoleP.Kn0L") for n in kicks}
    session.update({key[n]: kicks[n].peak if n == "K_3" else 0.0 for n in kicks})  # the turn before
    p = np.asarray(session.track_beam(np.zeros((1, 6)), 1, (), Options()).final)
    session.update({key[n]: kicks[n].peak if n != "K_3" else 0.0 for n in kicks})  # the turn it leaves on
    p = pass_through(session, lattice, p, ring.placements[0].id, transfer.leaving, (), Options()).particles
    p = pass_through(line, lattice, p, transfer.after.start, transfer.after.start, (), Options()).particles
    assert p[0, :2] == pytest.approx([0.0, 0.0], abs=1e-9)


def test_an_aim_is_checked_with_the_machine():
    lattice = accumulator()
    data = aimed().model_dump()
    data["injection"]["aim"] = {"vary": ["K_9"]}
    data["extraction"]["aim"] = {"separation": 0.01}
    problems = pulse_problems(RingPulses.model_validate(data), lattice, [route(lattice)])
    assert problems == [
        "pulses ring: injection: its aim varies K_9, which it does not kick",
        "pulses ring: injection: its aim needs a separation",
        "pulses ring: extraction: its aim is onto the line's axis (onto_axis: true)",
    ]
    with pytest.raises(ValueError, match="finds three kicks, not 2"):
        solve_pulses(
            lattice,
            {"fill": route(lattice)},
            aimed(injection=PulseAim(separation=0.01, vary=("K_1", "K_2")).model_dump()),
        )
