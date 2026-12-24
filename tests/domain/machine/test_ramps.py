"""A ring's ramp profile (ADR 0013): the designers' energy waveform, their RF table, and the checks."""

import math

import numpy as np
import pytest

from eicvibe.domain.lattice import SPECIES, LatticeBuilder, SequentialIds
from eicvibe.domain.machine import (
    EnergyRamp,
    RampProfile,
    RfProgram,
    ramp_problems,
    ramp_timing,
    ramp_voltage,
)

MASS = 510998.95069
#: The RCS parameter database's 9 GeV ramp ("9GeV Lat"), and its turn: 1506.934 m at the speed of light.
RCS = EnergyRamp(injection=0.75e9, extraction=9e9, linear_end=8.813e9, rate=86.25e9, smooth_turns=4000)
PERIOD = 1506.934 / 299_792_458.0


def test_the_waveform_is_the_designers_sheet():
    shape = RCS.shape(PERIOD)
    # The sheet's own numbers ("9GeV Lat", cells I3 to I9 and B11 to B13).
    assert (shape.a1, shape.rate, shape.b, shape.c) == pytest.approx(
        (0.17967632294472197, 4.8171494805694326e-05, 3.010718425355895e-12, -3.763398031694869e-16),
        rel=1e-12,
    )
    assert (shape.linear, shape.end) == pytest.approx((16597.905099324144, 862.6586267080731), rel=1e-12)
    assert RCS.turns(PERIOD) * PERIOD == pytest.approx(0.1078734713797391, rel=1e-12)  # its t2, in s
    ends = [RCS.energy(n, PERIOD) for n in (-5.0, 0.0, RCS.turns(PERIOD), 1e6)]
    assert ends == pytest.approx([0.75e9, 0.75e9, 9e9, 9e9])


def test_its_joins_are_smooth_to_the_second_derivative():
    shape = RCS.shape(PERIOD)
    for join in (shape.start, shape.start + shape.linear):
        e = [RCS.energy(join + k * 1e-2, PERIOD) for k in (-2.0, -1.0, 0.0, 1.0, 2.0)]
        slopes = np.diff(e)
        assert slopes[0] == pytest.approx(slopes[-1], rel=1e-6)  # no kink
    linear = [RCS.energy(shape.start + n, PERIOD) for n in (10.0, 11.0)]
    assert np.diff(linear)[0] == pytest.approx(RCS.rate * PERIOD, rel=1e-12)  # 86.25 GeV/s


def test_a_waveform_whose_smooth_start_overruns_its_linear_end_is_refused():
    with pytest.raises(ValueError, match="energies must rise"):
        EnergyRamp(injection=1e9, extraction=2e9, linear_end=3e9, rate=1e10, smooth_turns=10)
    slow = EnergyRamp(injection=1e9, extraction=2e9, linear_end=1.001e9, rate=1e12, smooth_turns=10_000)
    with pytest.raises(ValueError, match="beyond the linear ramp's end"):
        slow.turns(PERIOD)


def test_the_rf_program_interpolates_and_holds_its_ends():
    rf = RfProgram(time=(0.0, 1.0), voltage=(1e6, 3e6), phase=(0.0, 0.5))
    assert [rf.at(t) for t in (-1.0, 0.5, 2.0)] == [(1e6, 0.0), (2e6, 0.25), (3e6, 0.5)]
    with pytest.raises(ValueError, match="times must increase"):
        RfProgram(time=(0.0, 0.0), voltage=(1e6, 1e6), phase=(0.0, 0.0))
    with pytest.raises(ValueError, match="2 phase values for 3 times"):
        RfProgram(time=(0.0, 1.0, 2.0), voltage=(1.0, 1.0, 1.0), phase=(0.0, 0.0))


def test_a_program_for_another_ramp_is_read_by_its_energies():
    """The EIN's 18 GeV RF sheet was computed for a shorter ring: it is ahead of the ramp."""
    table = {"time": (0.0, 0.04, 0.09), "voltage": (1e6, 5e6, 9e6), "phase": (0.0, 0.2, 0.6)}
    rf = RfProgram(by="energy", energy=(0.75e9, 4.75e9, 9e9), **table)
    assert rf.at(0.09, 2.75e9) == pytest.approx((3e6, 0.1))  # the energy's, whatever the time
    assert (rf.at(0.0, 0.7e9), rf.at(0.0, 9.5e9)) == ((1e6, 0.0), (9e6, 0.6))
    with pytest.raises(ValueError, match="needs the beam's"):
        rf.at(0.05)
    with pytest.raises(ValueError, match="needs them"):
        RfProgram(by="energy", **table)
    with pytest.raises(ValueError, match="to increase"):
        RfProgram(by="energy", energy=(0.75e9, 0.75e9, 9e9), **table)

    lattice, ramp = ring(), profile(rf=rf)
    assert ramp_problems(ramp, lattice) == []
    by_time = " ".join(ramp_problems(profile(rf=RfProgram(energy=rf.energy, **table)), lattice))
    assert "before the energy program reaches extraction" in by_time and "was computed for" in by_time
    timing = ramp_timing(ramp, lattice)
    when = RCS.time(4.75e9, PERIOD)
    assert RCS.energy(when / PERIOD, PERIOD) == pytest.approx(4.75e9, rel=1e-9)
    assert timing.at_time(when)["voltage"] == pytest.approx(5e6, rel=1e-9)
    assert ramp_voltage(ramp, lattice) == pytest.approx((9e6, RCS.turns(PERIOD) * PERIOD), rel=1e-6)
    short = RfProgram(by="energy", energy=(0.75e9, 4e9, 8e9), **table)
    assert "read by its energies, goes from 0.75 to 8 GeV" in ramp_problems(profile(rf=short), lattice)[0]


def ring(pc: float = math.sqrt(0.75e9**2 - MASS**2), cavity: bool = True, species: str = "electron"):
    b = LatticeBuilder("r", ids=SequentialIds())
    b.define("BEG", "BeginningEle", ReferenceP={"species_ref": species, "pc_ref": pc})
    b.define("D", "Drift", length=1506.934)
    b.define("CAV", "RFCavity", RFP={"harmon": 2971, "voltage": 1e6})
    b.add_branch("rcs", "periodic", ["BEG", "D", *(["CAV"] if cavity else [])])
    b.add_branch("line", "linac", ["BEG", "D"])
    return b.build()


def profile(**changes) -> RampProfile:
    turns = RCS.turns(PERIOD)
    times = np.linspace(0.0, turns * PERIOD, 50)
    energies = [RCS.energy(t / PERIOD, PERIOD) for t in times]
    fields = {
        "name": "rcs",
        "branch": "rcs",
        "energy": RCS,
        "rf": RfProgram(time=tuple(times), voltage=(1e6,) * 50, phase=(0.1,) * 50, energy=tuple(energies)),
        "flattop": 0.01,
    }
    return RampProfile(**(fields | changes))


def test_a_ramp_is_checked_against_its_ring():
    lattice = ring()
    good = profile()
    assert ramp_problems(good, lattice) == []
    # Electrons: their turns are the sheet's turns at the speed of light, to 2e-7.
    timing = ramp_timing(good, lattice)
    assert timing.unit == pytest.approx(PERIOD)
    assert timing.flattop_turn == math.ceil(RCS.turns(PERIOD))
    assert timing.extraction_turn == timing.flattop_turn + round(0.01 / PERIOD)
    assert timing.times[timing.flattop_turn] == pytest.approx(timing.flattop_turn * PERIOD, rel=1e-6)
    at = timing.at(0)
    assert at["pc"] == pytest.approx(math.sqrt(0.75e9**2 - MASS**2)) and at["voltage"] == 1e6
    assert "no branch elsewhere" in ramp_problems(profile(branch="elsewhere"), lattice)[0]
    assert "line is not a ring" in ramp_problems(profile(branch="line"), lattice)[0]
    assert "no RF cavities" in ramp_problems(good, ring(cavity=False))[0]
    assert "not the injection energy" in ramp_problems(good, ring(pc=1e9))[0]
    short = RfProgram(time=(0.0, 0.05), voltage=(1e6, 1e6), phase=(0.0, 0.0))
    assert "before the energy program reaches extraction" in ramp_problems(profile(rf=short), lattice)[0]
    other = good.rf.model_dump() | {"energy": tuple(1.01 * e for e in good.rf.energy)}
    assert "was computed for" in ramp_problems(profile(rf=RfProgram(**other)), lattice)[0]


def test_a_beam_below_the_speed_of_light_turns_slower_early_in_its_ramp():
    """Protons from 1.2 to 10 GeV (beta 0.62 to 0.996): each turn lasts the revolution period at the energy
    it starts with, so the ramp has fewer turns than the waveform's unit of time counts (L / c), the
    first ones 1.6 times as long, and each turn's programs are the waveform's at the time it starts."""
    mass = SPECIES["proton"].mass
    energy = EnergyRamp(injection=1.2e9, extraction=10e9, linear_end=9.8e9, rate=86.25e9, smooth_turns=4000)
    times = np.linspace(0.0, energy.turns(PERIOD) * PERIOD, 50)
    rf = RfProgram(time=tuple(times), voltage=(1e6,) * 50, phase=tuple(np.linspace(0.1, 0.5, 50)))
    proton = RampProfile(name="p", branch="rcs", energy=energy, rf=rf, flattop=0.01)
    lattice = ring(pc=math.sqrt(1.2e9**2 - mass**2), species="proton")
    assert ramp_problems(proton, lattice) == []
    timing = ramp_timing(proton, lattice)

    def period(e: float) -> float:
        return 1506.934 / (299_792_458.0 * math.sqrt(1.0 - (mass / e) ** 2))

    assert timing.times[1] == pytest.approx(period(1.2e9)) and timing.times[1] / PERIOD == pytest.approx(
        1.6041, abs=1e-4
    )
    steps = np.diff(timing.times[: timing.flattop_turn + 1])
    assert (np.diff(steps) <= 1e-15).all()  # shorter and shorter as it speeds up
    end = energy.turns(PERIOD) * PERIOD
    assert timing.times[timing.flattop_turn - 1] < end <= timing.flattop_time
    # Fewer turns than the waveform's units: the integral of dt / T(E(t)), to a turn.
    t = np.linspace(0.0, end, 200_001)
    turns = np.trapezoid([1.0 / period(energy.energy(x / PERIOD, PERIOD)) for x in t], t)
    assert (
        abs(timing.flattop_turn - turns) < 1.0 and timing.flattop_turn < math.ceil(energy.turns(PERIOD)) - 100
    )
    assert timing.extraction_turn == timing.flattop_turn + round(0.01 / period(10e9))
    middle = timing.at(5000)
    assert middle["time"] == timing.times[5000]
    assert middle["energy"] == pytest.approx(energy.energy(timing.times[5000] / PERIOD, PERIOD))
    assert middle["voltage"] == 1e6 and middle["phase"] == pytest.approx(rf.at(timing.times[5000])[1])
    assert middle["period"] == pytest.approx(period(middle["energy"]))
