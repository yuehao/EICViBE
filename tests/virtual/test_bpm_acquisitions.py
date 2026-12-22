"""What a BPM offers (ADR 0022): its acquisitions, in the diagnostics file, and what a commissioning task
asks of them, on the toy accumulator."""

import numpy as np
import pytest

pytest.importorskip("xtrack")

from eicvibe.domain.lattice import ElementKind  # noqa: E402
from eicvibe.domain.machine import Acquisition, MachineDescription, describe_machine  # noqa: E402
from eicvibe.store import check_machine, load_machine, write_machine, write_pulses  # noqa: E402
from eicvibe.virtual import BpmHistory  # noqa: E402
from eicvibe.virtual.tasks import run_task  # noqa: E402
from tests.virtual.accumulator import accumulator, pulses  # noqa: E402

#: The ring's BPMs: turn by turn, 256 kept, 1 um; averaged over 50 turns, 10 kept, 0.2 um.
RING = (
    Acquisition(name="turn-by-turn", buffer=256, resolution=0.001),
    Acquisition(name="average", turns=50, buffer=10, resolution=0.0),
)


def folder_with_bpm_types(tmp_path):
    lattice = accumulator()
    described = describe_machine(lattice).model_dump()
    ring = lattice.layout("ring").id
    for bpm in described["bpms"]:
        bpm["type"] = "ring" if lattice.placement(bpm["occurrence"]).branch_id == ring else None
    described["bpm_types"] = {"ring": RING, "default": (Acquisition(name="turn-by-turn", buffer=64),)}
    folder = tmp_path / "machine"
    write_machine(folder, lattice, MachineDescription.model_validate(described))
    write_pulses(folder, pulses(injection=None, early=1e-6))
    (folder / "tasks").mkdir()
    return folder


def task(folder, name: str, bpms: str) -> None:
    (folder / "tasks" / f"{name}.yaml").write_text(
        "kind: ring\nengine: xsuite\neffects: []\nring: ring\nturns: 300\n"
        "beam: {particles: 20, emittance_x: 1.0e-9, emittance_y: 1.0e-9}\n"
        "events: [{turn: 40, do: kick, x: 1.0e-4}]\n"
        f"diagnostics:\n  bpms:\n{bpms}"
    )


def test_each_bpm_offers_its_electronics_acquisitions_and_the_files_keep_them(tmp_path):
    folder = folder_with_bpm_types(tmp_path)
    machine = load_machine(folder)
    description = machine.description
    text = (folder / "devices" / "diagnostics.yaml").read_text()
    assert "bpm_types:" in text and "type: ring" in text
    ring = [b for b in description.bpms if b.type == "ring"]
    line = [b for b in description.bpms if b.type is None]
    assert ring and line
    assert description.acquisitions(ring[0]) == RING
    assert [a.name for a in description.acquisitions(line[0])] == ["turn-by-turn"]  # the default type's
    assert check_machine(folder) == [p for p in check_machine(folder) if not p.startswith("tasks:")]


def test_a_task_records_what_it_asks_of_the_bpms_that_offer_it(tmp_path):
    folder = folder_with_bpm_types(tmp_path)
    task(
        folder,
        "asked",
        "    - {select: [ring/BPM_1, ring/BPM_2], acquisition: turn-by-turn, readings: 128}\n"
        "    - {select: all, acquisition: average}\n",
    )
    done = run_task(folder, "asked", tmp_path / "runs")
    history = BpmHistory.open(done.directory)
    lattice = load_machine(folder).lattice
    ring_bpms = [p.name for p in lattice.layout("ring").placements if p.kind is ElementKind.INSTRUMENT]
    assert len(history.info.bpms) == len(ring_bpms)  # the averaged ones are every BPM of the ring
    [averaging] = history.info.averages
    assert (averaging.turns, averaging.buffer) == (50, 10) and len(averaging.bpms) == len(ring_bpms)
    averaged = history.averaged("average")
    assert averaged.turns == 6 and averaged.metadata["first_turns"] == [0, 50, 100, 150, 200, 250]
    # Each reading is the mean of its 50 turns: the turn-by-turn readings' mean, but for their noise (each
    # BPM's own, 1 um a turn: 0.14 um in the mean).
    tbt = history.turn_by_turn(250, 50)
    assert averaged.x.position[:, -1] == pytest.approx(np.nanmean(tbt.x.position, axis=1), abs=7e-4)
    # The kick's capture, as the request has it: two BPMs, 128 turns, the kick as far into them.
    [capture] = [c for c in history.captures() if c["kind"] == "kick"]
    [path] = [p for p in done.exports if p.parent.name == "captures" and p.name.startswith(capture["id"])]
    from eicvibe.diagnostics import read_hdf5

    cut = read_hdf5(path)
    assert cut.x.bpms == tuple(history.info.bpms[:2]) and cut.turns == 128
    into = capture["trigger"] - capture["first"]
    assert cut.first_turn - capture["first"] == into - round(into * 128 / capture["turns"])
    assert (done.directory / "averages" / "average.h5").is_file()


def test_a_task_cannot_ask_for_what_a_bpm_does_not_offer(tmp_path):
    folder = folder_with_bpm_types(tmp_path)
    task(folder, "long", "    - {select: [ring/BPM_1], acquisition: turn-by-turn, readings: 512}\n")
    task(folder, "fast", "    - {select: all, acquisition: fast}\n")
    task(folder, "nobody", "    - {select: [ring/QF*], acquisition: average}\n")
    problems = [p for p in check_machine(folder) if p.startswith("tasks:")]
    assert problems == [
        "tasks: fast: ring/BPM_1 offers no fast (it offers turn-by-turn, average)",
        "tasks: long: ring/BPM_1 keeps 256 turn-by-turn readings; 512 are asked for",
        "tasks: nobody: no BPM of ring matches ('ring/QF*',)",
    ]
    with pytest.raises(ValueError, match="keeps 256 turn-by-turn readings"):
        run_task(folder, "long", tmp_path / "runs")


def test_a_bpm_of_no_declared_type_or_an_acquisition_named_twice_is_refused():
    from pydantic import ValidationError

    from eicvibe.domain.machine import Bpm

    lattice = accumulator()
    bpm = next(p.id for p in lattice.layout("ring").placements if p.kind is ElementKind.INSTRUMENT)
    with pytest.raises(ValidationError, match="BPMs of no bpm_types entry: button"):
        MachineDescription(lattice=lattice.name, bpms=(Bpm(occurrence=bpm, type="button"),))
    twice = (Acquisition(name="tbt", buffer=8), Acquisition(name="tbt", turns=2, buffer=8))
    with pytest.raises(ValidationError, match="an acquisition named twice"):
        MachineDescription(lattice=lattice.name, bpm_types={"x": twice})
