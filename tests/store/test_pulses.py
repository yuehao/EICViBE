"""A ring's pulses in a machine folder (ADR 0019): pulses/<name>.yaml, read back exactly, checked."""

import pytest

from eicvibe.store import FileError, check_machine, load_machine, read_pulses, write_machine, write_pulses
from eicvibe.store.machine import write_routes_file
from tests.virtual.accumulator import accumulator, pulses


def pulse_problems(folder) -> list[str]:
    return [p for p in check_machine(folder) if p.startswith("pulses:")]


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "machine"
    write_machine(folder, accumulator())
    write_routes_file(
        folder / "routes.yaml", {"fill": {"branches": ["inj", "ring", "ext"], "stored": ["ring"]}}
    )
    return folder


def test_a_rings_pulses_read_back_exactly_and_are_checked_with_the_machine(folder):
    written = write_pulses(folder, pulses(early=1e-3, jitter=0.01, source={"kicks": "a test"}))
    assert written.relative_to(folder).as_posix() == "pulses/ring.yaml"
    text = written.read_text()
    assert "shape: half-sine" in text and "turn: -1" in text and "delay:" not in text  # defaults left out
    assert read_pulses(folder) == {"ring": pulses(early=1e-3, jitter=0.01, source={"kicks": "a test"})}
    assert load_machine(folder).pulses["ring"].extraction.kicks[1].turn == -1
    assert pulse_problems(folder) == []

    (folder / "pulses" / "ring.yaml").write_text(text.replace("kicker: K_2", "kicker: QF_1"))  # in both
    assert pulse_problems(folder) == [
        "pulses: pulses ring: injection: QF_1 is a Quadrupole, not a kicker",
        "pulses: pulses ring: extraction: QF_1 is a Quadrupole, not a kicker",
    ]
    (folder / "pulses" / "ring.yaml").write_text(text.replace("branch: ring", "branch: nowhere"))
    with pytest.raises(FileError, match="pulses of no branch of the lattice: nowhere"):
        load_machine(folder)


def test_a_pulse_file_that_is_not_one_says_so(folder):
    (folder / "pulses").mkdir()
    (folder / "pulses" / "ring.yaml").write_text("branch: ring\nroute: fill\nwidth: -1\n")
    with pytest.raises(FileError, match="not a ring's pulses"):
        read_pulses(folder)


def test_a_programs_aim_reads_back(folder):
    from eicvibe.domain.machine import RingPulses

    data = pulses(early=1e-3).model_dump()
    data["injection"]["aim"] = {"separation": 0.012}
    data["extraction"]["aim"] = {"onto_axis": True, "vary": ["K_2", "K_3"]}
    aimed = RingPulses.model_validate(data)
    text = write_pulses(folder, aimed).read_text()
    assert "aim: {separation: 0.012}" in text and "aim: {onto_axis: true, vary: [K_2, K_3]}" in text
    assert read_pulses(folder) == {"ring": aimed}
    assert pulse_problems(folder) == []
