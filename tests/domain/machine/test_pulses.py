"""A ring's pulsed kickers (ADR 0019): the waveform, and what keeps a ring's pulses from running."""

import math

import pytest

from eicvibe.domain.machine import Kick, PulseProgram, PulseShape, RingPulses, pulse_problems, waveform
from tests.virtual.accumulator import accumulator, pulses, route


def test_a_half_sine_pulse_peaks_at_its_middle_and_ends_half_its_width_away():
    width = 220e-9
    assert waveform(PulseShape.HALF_SINE, width, 0.0) == 1.0
    assert waveform(PulseShape.HALF_SINE, width, width / 4) == pytest.approx(math.cos(math.pi / 4))
    assert waveform(PulseShape.HALF_SINE, width, -width / 4) == pytest.approx(math.cos(math.pi / 4))
    assert waveform(PulseShape.HALF_SINE, width, width / 2) == 0.0
    # The BAR's: the bunch comes round 122 ns later, when a pulse centred on it has ended.
    assert waveform(PulseShape.HALF_SINE, width, 122e-9) == 0.0


def test_a_kick_sets_a_magnetic_multipole_unless_it_says_which_group():
    assert Kick(kicker="k", peak=1e-3).path == "MagneticMultipoleP.Kn0L"
    assert Kick(kicker="k", peak=1e-3, parameter="Ks0L").path == "MagneticMultipoleP.Ks0L"
    assert Kick(kicker="k", peak=1e-3, parameter="KickerP.hkick").path == "KickerP.hkick"


def test_pulses_run_on_a_ring_whose_route_brings_the_beam_and_whose_kickers_exist():
    lattice = accumulator()
    routes = [route(lattice)]
    assert pulse_problems(pulses(), lattice, routes) == []
    assert pulse_problems(pulses(), lattice, []) == ["pulses ring: no route fill"]

    wrong = RingPulses(
        name="ring",
        branch="ring",
        route="fill",
        width=2e-7,
        injection=PulseProgram(kicks=(Kick(kicker="QF_1", peak=1e-3), Kick(kicker="K_9", peak=1e-3))),
    )
    assert pulse_problems(wrong, lattice, routes) == [
        "pulses ring: injection: QF_1 is a Quadrupole, not a kicker",
        "pulses ring: injection: no K_9 in ring",
    ]
    assert pulse_problems(RingPulses(name="x", branch="inj", route="fill", width=2e-7), lattice, routes) == [
        "pulses x: inj is not a ring"
    ]
    nothing = RingPulses(name="x", branch="ring", route="fill", width=2e-7)
    assert pulse_problems(nothing, lattice, routes) == [
        "pulses x: it has neither injection nor extraction pulses"
    ]
    with pytest.raises(ValueError, match="ring has no extraction pulses"):
        nothing.program("extraction")
