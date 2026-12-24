"""The RCS parameter database's ramp (ADR 0013), read from the workbook in the EIN folder."""

import math
import os
from pathlib import Path

import numpy as np
import pytest

from eicvibe.domain.machine import RampProfile
from eicvibe.importers.rcs_database import read_rcs_ramp
from eicvibe.store import read_ramps, write_machine
from eicvibe.store.cli import main
from tests.domain.machine.test_ramps import ring

FOLDER = Path(os.environ.get("EICVIBE_EIN_FOLDER", "/Users/haoyue/Research/EIC/virtual_accelerator/EIN"))
DATABASE = "parameter_databases/03_RCS Parameter Database.xlsx"
SHEETS = {"energy_sheet": "9GeV Lat", "rf_sheet": "RF Ramp 9GeV Lat"}  # the 40-cell ring's (EIN import.yaml)
pytestmark = pytest.mark.skipif(not (FOLDER / DATABASE).is_file(), reason="no RCS parameter database")


@pytest.fixture(scope="module")
def ramp():
    return read_rcs_ramp(FOLDER / DATABASE, **SHEETS, branch="rcs", name="rcs")


def test_the_9gev_ramp_is_the_sheets_waveform_and_rf_table(ramp):
    energy = ramp.energy
    assert (energy.injection, energy.extraction, energy.linear_end, energy.rate, energy.smooth_turns) == (
        0.75e9,
        9e9,
        8.813e9,
        86.25e9,
        4000,
    )
    assert (ramp.porch, ramp.flattop, ramp.cycle) == pytest.approx((0.01, 0.01, 1.0))  # a 1 Hz cycle
    rf = ramp.rf
    assert len(rf.time) == 144 and rf.time[-1] == pytest.approx(0.10782, abs=1e-5)
    # 1.698 MV at injection (the VA's pinned value) to 15.9 MV, the synchronous phase to 52.5 degrees
    assert (rf.voltage[0], rf.voltage[-1]) == pytest.approx((1.6976e6, 15.917e6), rel=1e-4)
    assert (math.degrees(max(rf.phase)), math.degrees(rf.phase[-1])) == pytest.approx(
        (52.48, 52.09), abs=0.01
    )
    # The RF table was computed for this waveform: its energies agree to 2e-6.
    period = 1506.934 / 299_792_458.0
    mine = np.array([energy.energy(t / period, period) for t in rf.time])
    assert np.max(np.abs(mine - rf.energy) / mine) < 2e-6
    assert ramp.source["sheets"] == ["9GeV Lat", "RF Ramp 9GeV Lat"] and len(ramp.source["sha256"]) == 64


def test_the_18gev_rf_sheet_is_another_ramps_and_read_by_its_energies():
    """The 80-cell ring's RF sheet was computed for a ring 1421.3 m around, its energy sheet for 1507.0 m."""
    sheets = {"energy_sheet": "18GeV", "rf_sheet": "RF Ramp 18 GeV", "branch": "rcs", "name": "rcs"}
    ramp = read_rcs_ramp(FOLDER / DATABASE, **sheets, rf_by="energy")
    energy, rf = ramp.energy, ramp.rf
    assert (energy.injection, energy.extraction, energy.rate) == (0.75e9, 18e9, 172.5e9)

    def worst(length):
        period = length / 299_792_458.0
        mine = np.array([energy.energy(t / period, period) for t in rf.time])
        return np.max(np.abs(mine - rf.energy) / mine)

    assert worst(1421.2) < 1e-4 and worst(1507.015) > 0.04
    # by the energy its voltage is one straight line, 1.12 MV at injection to 129.4 MV
    assert rf.by == "energy"
    assert (rf.at(0.0, 0.75e9)[0], rf.at(0.0, 18e9)[0]) == pytest.approx((1.12e6, 129.4e6), rel=1e-3)
    e, v = np.array(rf.energy), np.array(rf.voltage)
    line = np.polyfit(e[e > 2e9], v[e > 2e9], 1)
    assert np.max(np.abs(np.polyval(line, e[e > 2e9]) - v[e > 2e9])) < 10.0


def test_another_sheet_must_be_there(ramp):
    with pytest.raises(ValueError, match="no sheet 'RF Ramp 7GeV'"):
        read_rcs_ramp(FOLDER / DATABASE, **(SHEETS | {"rf_sheet": "RF Ramp 7GeV"}), branch="rcs", name="rcs")


def test_the_ramp_joins_a_machine_folder_and_nothing_else_changes(tmp_path, ramp):
    """``eicvibe import FOLDER --ramps``, by the folder's recipe."""
    folder = tmp_path / "machine"
    write_machine(folder, ring())
    (folder / "import.yaml").write_text(
        f"format: eicvibe-import 1\nname: ring\ndesigns: {FOLDER}\n"
        "branches: {rcs: {file: ring.madx, kind: ring}}\n"
        f"ramps:\n  rcs: {{branch: rcs, workbook: {DATABASE}, "
        "energy_sheet: 9GeV Lat, rf_sheet: RF Ramp 9GeV Lat}\n"
    )
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    main(["import", str(folder), "--ramps"])  # then the folder's check: this one's EIC names are stale
    after = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    assert {p.name for p in set(after) - set(before)} == {"rcs.yaml", "rcs.csv"}
    assert all(after[p] == data for p, data in before.items())
    source = ramp.source | {"path": os.path.relpath((FOLDER / DATABASE).resolve(), folder.resolve())}
    assert read_ramps(folder) == {"rcs": RampProfile(**(ramp.model_dump() | {"source": source}))}
