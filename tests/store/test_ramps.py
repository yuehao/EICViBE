"""Ramp profiles in a machine folder (ADR 0013): ramps/<name>.yaml and its RF table, read back exactly."""

import pytest

from eicvibe.domain.machine import RfProgram, describe_machine
from eicvibe.store import FileError, check_machine, load_machine, read_ramps, write_machine, write_ramp
from tests.domain.machine.test_ramps import profile, ring


def ramp_problems(folder) -> list[str]:
    return [p for p in check_machine(folder) if p.startswith("ramps:")]  # a folder without naming rules


def test_a_ramp_profile_reads_back_exactly_and_is_checked_with_the_machine(tmp_path):
    folder = tmp_path / "machine"
    write_machine(folder, ring())
    written = write_ramp(folder, profile())
    assert [p.relative_to(folder).as_posix() for p in written] == ["ramps/rcs.yaml", "ramps/rcs.csv"]
    assert read_ramps(folder) == {"rcs": profile()}
    machine = load_machine(folder)
    assert machine.ramps["rcs"].energy.extraction == 9e9 and ramp_problems(folder) == []

    # a table computed for another ramp, read by its energies
    by_energy = profile(rf=RfProgram(**(profile().rf.model_dump() | {"by": "energy"})))
    write_ramp(folder, by_energy)
    assert "rf_by: energy" in (folder / "ramps" / "rcs.yaml").read_text()
    assert read_ramps(folder) == {"rcs": by_energy} and ramp_problems(folder) == []

    write_ramp(folder, profile(name="other", branch="line"))
    assert ramp_problems(folder) == ["ramps: ramp other: line is not a ring"]
    write_ramp(folder, profile(name="other", branch="nowhere"))
    with pytest.raises(FileError, match="ramps of no branch of the lattice: nowhere"):
        load_machine(folder)


def test_a_ramp_beyond_its_cavities_range_is_a_problem_and_a_new_machine_covers_its_ramps(tmp_path):
    lattice, strong = ring(), profile()
    rf = strong.rf.model_dump() | {"voltage": (*(1e6,) * 30, *(5e6,) * 20)}  # the design's is 1 MV
    strong = profile(rf=RfProgram(**rf))
    folder = tmp_path / "machine"
    write_machine(folder, lattice, describe_machine(lattice))
    assert "rcs/CAV_1: {voltage: [0.0, 2.0]" in (folder / "devices" / "rf.yaml").read_text()
    write_ramp(folder, profile())
    assert ramp_problems(folder) == []
    write_ramp(folder, strong)
    when = strong.rf.time[30] * 1e3
    assert ramp_problems(folder) == [
        f"ramps: ramp rcs: CAV_1 needs 5 MV at {when:.4g} ms, beyond its range (to 2 MV)"
    ]
    # A machine described with its ramps starts with cavities that reach them.
    covered = tmp_path / "covered"
    write_machine(covered, lattice, describe_machine(lattice, ramps=[strong]))
    write_ramp(covered, strong)
    assert "voltage: [0.0, 10.0]" in (covered / "devices" / "rf.yaml").read_text()
    assert ramp_problems(covered) == []


def test_a_ramp_file_without_its_table_says_so(tmp_path):
    folder = tmp_path / "machine"
    write_machine(folder, ring())
    write_ramp(folder, profile())
    (folder / "ramps" / "rcs.csv").write_text("time,voltage\n0,1\n")
    with pytest.raises(FileError, match="needs the columns phase"):
        read_ramps(folder)
