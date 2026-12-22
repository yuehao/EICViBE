"""The design reference along a branch (ADR 0023): a line's cavities raise it by what the reference
particle gains at its own RF phase, unless the lattice gives ``dE_ref``; a ring keeps one all round."""

import math

import pytest

from eicvibe.domain.lattice import (
    SPECIES,
    LatticeBuilder,
    SequentialIds,
    branch_reference,
    route_problems,
    route_through,
)
from eicvibe.domain.lattice.conventions import SPEED_OF_LIGHT
from eicvibe.domain.machine.power import rigidity_at

MASS = SPECIES["electron"].mass
P0 = 100e6
E0 = math.hypot(P0, MASS)


def linac(**rf):
    """Quadrupoles either side of a cavity, 100 MeV/c electrons; a line to fork into after it."""
    b = LatticeBuilder("linac", ids=SequentialIds())
    b.define("START", "BeginningEle", ReferenceP={"species_ref": "electron", "pc_ref": P0})
    b.define("D", "Drift", length=1.0)
    b.define("Q", "Quadrupole", length=0.2, MagneticMultipoleP={"Kn1": 2.0})
    b.define("CAV", "RFCavity", length=0.5, RFP={"frequency": 1.3e9} | rf)
    b.define("M", "Marker")
    b.add_branch("line", "linac", ["START", "D", "Q", "CAV", "Q", "D", "M"])
    return b


@pytest.mark.parametrize(
    ("rf", "gain"),
    [
        ({"voltage": 50e6}, 50e6),  # phase 0 is the crest (ACCELERATING)
        ({"voltage": 50e6, "phase": math.pi / 3}, 25e6),
        ({"voltage": 50e6, "zero_phase": "BELOW_TRANSITION", "phase": math.pi / 2}, 50e6),
        ({"voltage": 50e6, "zero_phase": "ABOVE_TRANSITION", "phase": -math.pi / 6}, 25e6),
        ({"gradient": 20e6, "L_active": 0.4}, 8e6),
        ({"gradient": 20e6}, 10e6),  # over its length
        ({"voltage": 50e6, "dE_ref": 30e6}, 30e6),  # the lattice's own, as PALS has it
        ({"voltage": 50e6, "dE_ref": 0.0}, 0.0),
    ],
)
def test_a_lines_cavity_raises_its_reference_by_the_reference_particles_gain_at_its_phase(rf, gain):
    lattice = linac(**rf).build()
    along = branch_reference(lattice, "line")
    first, cavity, second = (lattice.placement(n, branch="line").id for n in ("Q_1", "CAV_1", "Q_2"))
    assert along.accelerates is bool(gain)
    assert along.gains() == ({cavity: pytest.approx(gain, abs=1e-6)} if gain else {})
    assert along.energy_in(cavity) == E0 and along.energy_out(cavity) == pytest.approx(E0 + gain, abs=1e-6)
    p1 = math.sqrt((E0 + gain) ** 2 - MASS**2)
    assert along.pc_end == pytest.approx(p1, rel=1e-12)
    # The magnets after it are normalized to the momentum there: their fields, their currents.
    assert rigidity_at(lattice, first) == pytest.approx(P0 / SPEED_OF_LIGHT, rel=1e-12)
    assert rigidity_at(lattice, second) == pytest.approx(p1 / SPEED_OF_LIGHT, rel=1e-12)


def test_the_reference_reaches_the_lines_end_earlier_than_a_particle_that_kept_its_speed():
    """Electrons from 100 to 150 MeV: 1/beta - 1 is 1.31e-5 before, 5.81e-6 after the cavity's middle."""
    lattice = linac(voltage=50e6).build()
    along = branch_reference(lattice, "line")
    slow, fast = (1.0 / along.beta(e) for e in (E0, E0 + 50e6))
    after = 0.25 + 0.2 + 1.0  # the cavity's second half, a quadrupole, a drift
    assert along.delays()[-1] == pytest.approx(after * (slow - fast) / SPEED_OF_LIGHT, rel=1e-9)


def test_a_rings_reference_is_the_same_all_round():
    b = LatticeBuilder("ring", ids=SequentialIds())
    b.define("START", "BeginningEle", ReferenceP={"species_ref": "electron", "pc_ref": P0})
    b.define("D", "Drift", length=1.0)
    b.define("CAV", "RFCavity", length=0.5, RFP={"harmon": 2, "voltage": 1e6, "phase": 0.3})
    b.define("PUSH", "RFCavity", length=0.5, RFP={"harmon": 2, "voltage": 1e6, "dE_ref": 1e5})
    b.add_branch("ring", "periodic", ["START", "D", "CAV", "D"])
    b.add_branch("pushed", "periodic", ["START", "D", "PUSH", "D"])
    lattice = b.build()
    assert not branch_reference(lattice, "ring").accelerates  # its RF makes up for losses, or ramps it
    with pytest.raises(ValueError, match="the same all round; its dE_ref"):
        branch_reference(lattice, "pushed")


def test_a_cavity_that_takes_the_reference_below_rest_is_refused():
    lattice = linac(voltage=200e6, phase=math.pi).build()
    with pytest.raises(ValueError, match="below its rest energy"):
        branch_reference(lattice, "line")


@pytest.mark.parametrize(("next_pc", "problem"), [(None, False), (P0, True)])
def test_a_route_joins_a_line_that_accelerates_at_the_momentum_it_reaches(next_pc, problem):
    b = linac(voltage=50e6)
    p1 = math.sqrt((E0 + 50e6) ** 2 - MASS**2)
    b.define("NEXT", "BeginningEle", ReferenceP={"species_ref": "electron", "pc_ref": next_pc or p1})
    b.define("D2", "Drift", length=1.0)
    b.add_branch("next", "linac", ["NEXT", "D2"])
    b.add_fork("line", "next", after="M_1")
    lattice = b.build()
    route = route_through(lattice, "on", ["line", "next"])
    problems = route_problems(lattice, route)
    assert bool(problems) is problem
    if problem:
        assert "reference momentum changes from line (0.15 GeV/c) to next (0.1 GeV/c)" in problems[0]
