"""BPM data from real systems and its analysis: the reference the virtual rings' data must match."""

import math
import os
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
import pytest

from eicvibe.diagnostics import (
    NO_BEAM,
    VALID,
    PlaneData,
    TurnByTurn,
    amplitudes,
    closed_orbit,
    read_hdf5,
    read_sdds,
    read_sdds_page,
    tune,
    tune_of,
    write_hdf5,
    write_sdds,
)
from eicvibe.diagnostics.analysis import pickups_spectrum, strongest_line

SDDS = Path(
    os.environ.get(
        "EICVIBE_SDDS_TBT",
        "/Users/haoyue/Research/studentwork/Fung/RHIC_BPM/Error analysis/TBT_Data/"
        "data_Wed_Sep__4_19_08_18_2024",
    )
)
HDF5 = Path(
    os.environ.get(
        "EICVIBE_HDF5_TBT",
        "/Users/haoyue/Research/AI/Bayesian_Inference/NSLSII_BPM_MCMC/TbT20191024/op20191024_01.h5",
    )
)


def oscillation(turns: int, tune: float, amplitude: float = 1.0, phase: float = 0.0) -> np.ndarray:
    return amplitude * np.cos(2 * math.pi * tune * np.arange(turns) + phase)


def synthetic(turns: int = 1000) -> TurnByTurn:
    rng = np.random.default_rng(3)
    x = np.array([oscillation(turns, 0.31, 1.0, k) + 0.2 * k for k in range(6)]) + rng.normal(
        0, 0.01, (6, turns)
    )
    y = np.array([oscillation(turns, 0.18, 0.5, k) for k in range(5)])
    x[2, 100:] = np.nan  # one BPM loses the beam
    status = np.where(np.isnan(x), NO_BEAM, VALID)
    return TurnByTurn(
        ring="test",
        x=PlaneData(tuple(f"b{k}" for k in range(6)), np.arange(6.0), x, np.ones_like(x), status),
        y=PlaneData(
            tuple(f"b{k}" for k in range(5)), np.arange(5.0), y
        ),  # a single-plane BPM: b5 reads x only
        first_turn=0,
        time=datetime(2026, 10, 8, 12, 0, 0, 250000, tzinfo=UTC),
        source="synthetic",
    )


def test_a_tune_is_found_to_1e4_through_a_drift_and_noise():
    rng = np.random.default_rng(1)
    signal = oscillation(1024, 0.2345, 0.3) + np.linspace(0, 2, 1024) + rng.normal(0, 0.02, 1024)
    assert tune_of(signal) == pytest.approx(0.2345, abs=1e-4)
    # A strong low line (a synchrotron sideband) wins unless it is excluded.
    sideband = signal + oscillation(1024, 0.012, 1.0)
    assert tune_of(sideband) == pytest.approx(0.012, abs=1e-3)
    assert tune_of(sideband, low=0.05) == pytest.approx(0.2345, abs=1e-4)
    assert math.isnan(tune_of(np.full(64, np.nan)))


def test_many_pickups_together_give_the_tune_however_small_the_motion_is():
    signals = np.array([oscillation(1024, 0.2345, 1.0, k) + 5 * oscillation(1024, 0.012) for k in range(4)])
    assert strongest_line(pickups_spectrum(signals), 1024) == pytest.approx(0.012, abs=1e-3)
    for size in (1.0, 1e-170, 1e-300):  # damped for hours: its square is below the smallest number
        spectrum = pickups_spectrum(size * signals)
        assert strongest_line(spectrum, 1024, low=0.05) == pytest.approx(0.2345, abs=1e-4)
    for nothing in (0.0, np.nan):  # no tune, not a tune of 0
        assert math.isnan(strongest_line(pickups_spectrum(np.full((4, 1024), nothing)), 1024))


def test_analysis_reads_any_acquisition():
    tbt = synthetic()
    assert tune(tbt, "x") == pytest.approx(0.31, abs=2e-4) and tune(tbt, "y") == pytest.approx(0.18, abs=2e-4)
    x, _ = closed_orbit(tbt)
    assert x[4] == pytest.approx(0.8, abs=0.01)
    assert amplitudes(tbt.y)[0] == pytest.approx(0.5, rel=0.01)
    assert tbt.select(["b5", "b0"]).y.bpms == ("b0",)  # b5 has no vertical reading
    assert tbt.window(10, 100).first_turn == 10 and tbt.window(10, 100).turns == 100
    with pytest.raises(ValueError, match="2 BPMs, 3 s values"):
        PlaneData(("a", "b"), np.zeros(3), np.zeros((2, 4)))


def test_an_hdf5_file_reads_back_as_written(tmp_path):
    tbt = synthetic()
    tbt = replace(
        tbt, revolution_period=1e-6, metadata={"events": [{"turn": 3, "kind": "kick"}], "n": np.int64(2)}
    )
    write_hdf5(tbt, tmp_path / "tbt.h5")
    back = read_hdf5(tmp_path / "tbt.h5")
    for plane in "xy":
        a, b = tbt.plane(plane), back.plane(plane)
        assert a.bpms == b.bpms and np.array_equal(a.s, b.s)
        assert np.array_equal(a.position, b.position, equal_nan=True)
    assert np.array_equal(back.x.intensity, tbt.x.intensity) and np.array_equal(back.x.status, tbt.x.status)
    assert back.y.intensity is None and back.y.status is None  # what was not there is not made up
    assert (back.ring, back.first_turn, back.time, back.revolution_period, back.source) == (
        "test",
        0,
        tbt.time,
        1e-6,
        "synthetic",
    )
    assert back.metadata == {"events": [{"turn": 3, "kind": "kick"}], "n": 2}


def test_an_hdf5_file_of_matrices_reads_in_mm(tmp_path):
    with h5py.File(tmp_path / "matrices.h5", "w") as f:
        f["x0"] = np.full((3, 8), 2e6)  # nm
        f["y0"] = np.full((3, 8), -1e6)
        f["comment"] = b"pinger"
    tbt = read_hdf5(tmp_path / "matrices.h5")
    assert tbt.x.bpms == ("bpm001", "bpm002", "bpm003") and np.isnan(tbt.x.s).all()
    assert tbt.x.position == pytest.approx(np.full((3, 8), 2.0)) and tbt.y.position[0, 0] == -1.0
    assert tbt.metadata == {"comment": "pinger"}
    named = read_hdf5(tmp_path / "matrices.h5", bpms=["a", "b", "c"], s=[0.0, 1.0, 2.0])
    assert named.y.bpms == ("a", "b", "c") and named.y.s[2] == 2.0
    with h5py.File(tmp_path / "empty.h5", "w") as f:
        f["other"] = np.zeros(3)
    with pytest.raises(ValueError, match="no turn-by-turn data"):
        read_hdf5(tmp_path / "empty.h5")


def test_the_sdds_layout_round_trips(tmp_path):
    tbt = synthetic()
    write_sdds(tbt, tmp_path / "tbt.sdds")
    back = read_sdds(tmp_path / "tbt.sdds")
    assert back.x.bpms == tbt.x.bpms and back.y.bpms == tbt.y.bpms
    assert back.time == tbt.time
    valid = tbt.x.status == VALID
    assert back.x.position[valid] == pytest.approx(tbt.x.position[valid], abs=1e-9)
    assert np.array_equal(back.x.status, tbt.x.status)  # the lost readings say so
    assert back.y.position == pytest.approx(tbt.y.position, abs=1e-9)
    assert back.x.intensity == pytest.approx(tbt.x.intensity, rel=1e-8)  # 1 nC, not rounded to 0


def test_the_sdds_layout_keeps_a_sum_signal_of_a_few_nc_or_a_real_systems_counts(tmp_path):
    """The layout has the A and B signals in 16-bit whole numbers; a virtual ring's charge is a few nC."""

    def written(x: np.ndarray, y: np.ndarray | None, **metadata) -> tuple[TurnByTurn, dict]:
        planes = [PlaneData(("a", "b"), np.arange(2.0), np.zeros((2, 3)), intensity) for intensity in (x, y)]
        tbt = TurnByTurn("test", *planes, first_turn=0, time=None, metadata=metadata)
        write_sdds(tbt, tmp_path / "sum.sdds")
        return read_sdds(tmp_path / "sum.sdds"), read_sdds_page(tmp_path / "sum.sdds")

    charge = np.array([[1.7, 1.7, 0.85], [1.7, 0.0123, np.nan]])
    back, page = written(charge, charge / 2)
    step = 1.7 / 65534
    assert back.x.intensity == pytest.approx(np.nan_to_num(charge), abs=0.51 * step)
    assert back.y.intensity == pytest.approx(np.nan_to_num(charge) / 2, abs=0.51 * step)
    assert page["columns"]["arawX"].dtype.kind == "i" and page["columns"]["arawX"].max() == 32767
    assert np.abs(page["columns"]["arawX"] - page["columns"]["brawX"]).max() <= 1  # split evenly
    write_sdds(back, tmp_path / "again.sdds")  # in the same counts: nothing is lost by writing it again
    assert np.array_equal(read_sdds(tmp_path / "again.sdds").x.intensity, back.x.intensity)

    counts = np.array([[1201.0, 1203.0, 0.0], [-7.0, 65534.0, 3.0]])  # a real system's, odd ones too
    back, page = written(counts, counts, sumPerCount=1.0)
    assert np.array_equal(back.x.intensity, counts) and page["parameters"]["sumPerCount"] == 1.0
    back, _ = written(counts * 10, None, sumPerCount=1.0)  # more than its counts can hold: other ones
    assert back.x.intensity == pytest.approx(counts * 10, abs=10)
    assert not back.y.intensity.any()

    # A file without the parameter, as the real ones are: its counts are the sum signal.
    text = (tmp_path / "sum.sdds").read_text(encoding="latin-1").splitlines()
    names = [line for line in text if line.startswith("&parameter")]
    position = next(k for k, line in enumerate(names) if "sumPerCount" in line)
    body = text.index("! page number 1") + 1
    del text[body + position], text[text.index(names[position])]
    (tmp_path / "plain.sdds").write_text("\n".join(text), encoding="latin-1")
    plain, page = read_sdds(tmp_path / "plain.sdds"), read_sdds_page(tmp_path / "plain.sdds")
    assert "sumPerCount" not in page["parameters"]
    assert np.array_equal(
        plain.x.intensity.T.reshape(-1), page["columns"]["arawX"] + page["columns"]["brawX"]
    )


@pytest.mark.skipif(not SDDS.exists(), reason="no SDDS turn-by-turn file here")
def test_a_real_sdds_acquisition(tmp_path):
    tbt = read_sdds(SDDS)
    assert tbt.ring == "Blue" and tbt.time.year == 2024
    assert (len(tbt.x.bpms), tbt.x.turns, len(tbt.y.bpms)) == (168, 1024, 167)
    assert tbt.x.bpms[:2] == ("g6-bx", "bo6-b1") and tbt.x.s[1] == pytest.approx(25.0237827)
    assert tune(tbt, "x") == pytest.approx(0.3005, abs=1e-3)  # the ring's .695, seen as 1 - q
    write_sdds(tbt, tmp_path / "again.sdds")
    again = read_sdds(tmp_path / "again.sdds")
    assert again.x.position == pytest.approx(tbt.x.position, abs=1e-6)
    assert np.array_equal(again.y.status, tbt.y.status)
    assert np.array_equal(again.x.intensity, tbt.x.intensity)  # its own counts, odd ones too


@pytest.mark.skipif(not HDF5.exists(), reason="no HDF5 turn-by-turn file of matrices here")
def test_a_real_hdf5_acquisition_of_matrices():
    tbt = read_hdf5(HDF5)
    assert tbt.x.position.shape == (180, 2000)
    assert "pinger" in tbt.metadata["comment"]
    assert (tune(tbt, "x"), tune(tbt, "y")) == pytest.approx(
        (0.2185, 0.2603), abs=2e-3
    )  # the ring's 33.22, 16.26
