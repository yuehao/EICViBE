"""Commissioning tasks (ADR 0021): one simulation each, everything it does stated in its task file, run on
the toy accumulator's and the demo ring's machine folders."""

import math

import numpy as np
import pytest

pytest.importorskip("xtrack")

from eicvibe.api.demo import demo_lattice  # noqa: E402
from eicvibe.domain.lattice import ElementKind  # noqa: E402
from eicvibe.store import FileError, load_machine, write_machine, write_pulses, write_ramp  # noqa: E402
from eicvibe.store.beams import DeliveredBeam, write_beam  # noqa: E402
from eicvibe.store.machine import Setting, write_settings  # noqa: E402
from eicvibe.store.tasks import read_task, task_names  # noqa: E402
from eicvibe.virtual import BpmHistory  # noqa: E402
from eicvibe.virtual.tasks import run_task  # noqa: E402
from tests.virtual.accumulator import accumulator, pulses  # noqa: E402
from tests.virtual.test_ring import demo_ramp  # noqa: E402

FILL = """\
kind: ring
description: two bunches in by the injection line, the merged beam out into the extraction line
engine: xsuite
effects: []
ring: ring
turns: 260
beam: {particles: 20, emittance_x: 1.0e-9, emittance_y: 1.0e-9}
injection: {path: [inj], pulses: ring}
extraction: {into: ext, pulses: ring}
events:
  - {turn: 60, do: inject}
  - {turn: 37, do: kick, x: 1.0e-5}
  - {turn: 200, do: extract}
diagnostics: {buffer_turns: 128, slow_period: 0}
"""

SHOTS = """\
kind: transport
engine: xsuite
path: {branches: [ext]}
shots: 3
rate: 100
beam: {from: fill}
"""


@pytest.fixture
def toy(tmp_path):
    folder = tmp_path / "machine"
    write_machine(folder, accumulator())
    write_pulses(folder, pulses(early=1e-6))
    (folder / "tasks").mkdir()
    (folder / "tasks" / "fill.yaml").write_text(FILL)
    (folder / "tasks" / "shots.yaml").write_text(SHOTS)
    return folder


def test_a_ring_task_injects_extracts_and_hands_its_bunch_on_at_the_turns_it_says(toy, tmp_path):
    runs = tmp_path / "runs"
    assert task_names(toy) == ["fill", "shots"]
    done = run_task(toy, "fill", runs)
    history = BpmHistory.open(done.directory)
    events = {(e["kind"], e["turn"]) for e in history.events() if e["kind"] in ("inject", "kick", "extract")}
    # The first bunch at turn 0; the second and the kick before the turns named; the extraction's K_3 a
    # turn early, so the bunch leaves the turn after.
    assert events == {("inject", 0), ("inject", 60), ("kick", 37), ("extract", 201)}
    [extract] = [e for e in history.events() if e["kind"] == "extract"]
    assert done.directory.parent == runs / "fill" and history.span()[1] == 260
    [beam] = done.outputs.values()
    assert beam.branch == "ext" and len(beam.particles) == extract["particles"] > 0
    assert beam.charge == pytest.approx(1e-9 / 20 * len(beam.particles))
    assert (done.directory / "outputs" / "beams" / "ext.yaml").is_file()
    assert done.exports and all(p.suffix == ".h5" for p in done.exports)  # its captures, as HDF5
    # Exported beside the run's own files of them, which the history still reads.
    from eicvibe.diagnostics import read_hdf5

    captures = {c["id"]: c for c in history.captures()}
    assert {p.name for p in done.exports} == {f"{ident}-all.h5" for ident in captures}
    for path in done.exports:
        exported, kept = read_hdf5(path), history.capture(path.name.removesuffix("-all.h5"))
        assert exported.first_turn == kept.first_turn and exported.turns == kept.turns
        assert np.array_equal(exported.x.position, kept.x.position, equal_nan=True)


def test_a_task_keeps_its_delivered_beams_charge_unless_it_gives_one(toy, tmp_path):
    bunch = np.random.default_rng(5).standard_normal((12, 6)) * [1e-4, 1e-5, 1e-4, 1e-5, 1e-3, 1e-4]
    write_beam(toy, DeliveredBeam("inj", bunch, 1.7e-9, 1e9, {"code": "test"}))
    fill = FILL.replace("beam: {particles: 20,", "beam: {delivered: inj, particles: 20,")
    for given, charge in (("", 1.7e-9), (" charge: 0.5e-9,", 0.5e-9)):
        (toy / "tasks" / "fill.yaml").write_text(fill.replace("particles: 20,", f"particles: 20,{given}"))
        done = run_task(toy, "fill", tmp_path / "runs")
        # Two bunches of 12 particles (all the delivered beam has), as the ring's BPMs read them ...
        assert done.history.turn_by_turn(150, 1).x.intensity[0, 0] == pytest.approx(2e9 * charge)
        # ... and as the task hands them on, to the next one's BPMs.
        [beam] = done.outputs.values()
        assert len(beam.particles) > 0 and beam.charge == pytest.approx(charge * len(beam.particles) / 12)
        shots = run_task(toy, "shots", tmp_path / "runs")
        assert shots.history.turn_by_turn(0, 1).x.intensity[0, 0] == pytest.approx(beam.charge * 1e9)


def test_a_transport_task_starts_with_another_tasks_output(toy, tmp_path):
    runs = tmp_path / "runs"
    with pytest.raises(ValueError, match="task fill has no run with outputs"):
        run_task(toy, "shots", runs)
    [handed] = run_task(toy, "fill", runs).outputs.values()
    done = run_task(toy, "shots", runs)
    history = BpmHistory.open(done.directory)
    assert history.info.unit == "shot" and history.span()[1] == 3
    tbt = history.turn_by_turn(0, 3)
    assert np.isfinite(tbt.x.position).all()  # the extracted bunch, down the line, shot after shot
    # All of it each shot (fewer particles than a shot samples), handed on where the line starts: before
    # its patch, so that the patch moves it once (the line's axis is 30 mm out of the ring's). The BPM
    # reads what the bunch tracked from the line's start gives.
    assert tbt.x.intensity == pytest.approx(handed.charge * 1e9)
    lattice = load_machine(toy).lattice
    bpm = lattice.placement("BPM_1", branch="ext").id
    from eicvibe.engines import engine
    from eicvibe.engines.contracts import Options

    tracked = engine("xsuite").open(lattice, "ext").track_beam(handed.particles, 1, [bpm], Options())
    # mm: within the BPM's gain and offset errors (1 %, 0.1 mm); the patch twice would put it 30 mm off.
    assert tbt.x.position[0] == pytest.approx(1e3 * float(tracked.x[0, 0]), abs=1.0)


def test_a_ramp_task_ramps_when_it_says(tmp_path):
    """The demo ring with its RF on the stable side (an operating mode) ramps at turn 100: the flattop
    250 turns on, extraction 50 after."""
    folder = tmp_path / "machine"
    lattice = demo_lattice()
    write_machine(folder, lattice)
    write_ramp(folder, demo_ramp(lattice))
    cavity = next(p.id for p in lattice.layout("ring").placements if p.kind is ElementKind.RFCAVITY)
    write_settings(
        folder, "stable", [Setting(cavity, "RFP.phase", math.pi / 2)], lattice, "the RF's stable side"
    )
    (folder / "tasks").mkdir()
    up = (
        "kind: ramp\nengine: xsuite\nfidelity: fast\nmode: stable\nring: ring\nramp: demo\nturns: 450\n"
        "beam: {particles: 16}\nevents: [{turn: 100, do: ramp}]\n"
    )
    (folder / "tasks" / "up.yaml").write_text(up)
    (folder / "tasks" / "flat.yaml").write_text(up + "effects: [longitudinal]\n")
    done = run_task(folder, "up", tmp_path / "runs")
    kinds = [(e["kind"], e["turn"]) for e in BpmHistory.open(done.directory).events()]
    assert [k for k in kinds if k[0] in ("ramp", "flattop", "extract")] == [
        ("ramp", 100),
        ("flattop", 350),
        ("extract", 400),
    ]
    assert load_machine(folder).ramps["demo"].name == "demo"
    # Its electrons radiate, as electrons do unless a task says otherwise; ramping has nothing to do with
    # it. A task that turns the radiation off ramps all the same: its RF program, which makes up for the
    # radiation loss, then gives the bunch more than the reference, and the bunch keeps up a little ahead.
    assert set(done.history.info.effects) == {"longitudinal", "radiation_damping", "quantum_excitation"}
    flat = run_task(folder, "flat", tmp_path / "runs")
    assert flat.history.info.effects == ["longitudinal"]
    [extract] = [e for e in flat.history.events() if e["kind"] == "extract"]
    assert extract["turn"] == 400 and extract["particles"] == 16  # none lost
    assert abs(extract["delta"]) < 3e-3


def test_a_task_says_what_it_lacks(toy):
    tasks = toy / "tasks"
    for text, wrong in (
        ("kind: transport\npath: {branches: [ext]}\n", "gives its path and its shots"),
        ("kind: ring\nring: ring\n", "gives its ring and its turns"),
        ("kind: ring\nring: ring\nturns: 9\nramp: demo\n", "only a ramp task does"),
        ("kind: ring\nring: ring\nturns: 9\nbeam: {delivered: inj}\n", "comes by its `injection`"),
        (
            "kind: ring\nring: ring\nturns: 9\nevents: [{turn: 3, do: extract}]\n",
            "needs the task's extraction",
        ),
        (
            "kind: ring\nring: ring\nturns: 9\ninjection: {path: [inj], pulses: a}\n"
            "extraction: {into: ext, pulses: b}\n",
            "programs of one pulse file",
        ),
    ):
        (tasks / "bad.yaml").write_text(text)
        with pytest.raises(FileError, match=wrong):
            read_task(toy, "bad")


def test_the_folder_check_reads_the_tasks(toy):
    from eicvibe.store import check_machine

    def tasks() -> list[str]:  # the toy folder has no routes.yaml, which its pulses name: not the tasks'
        return [p for p in check_machine(toy) if p.startswith("tasks: ")]

    assert tasks() == []
    (toy / "tasks" / "odd.yaml").write_text(
        "kind: transport\npath: {branches: [inj, nowhere]}\nshots: 1\nbeam: {delivered: none}\n"
    )
    assert tasks() == ["tasks: odd: no branch nowhere", "tasks: odd: no beams/none"]
    (toy / "tasks" / "odd.yaml").write_text("kind: sometimes\n")
    [problem] = tasks()
    assert "not a commissioning task" in problem


def test_a_task_has_its_routes_mode_unless_it_gives_one(toy, tmp_path):
    from eicvibe.store import check_machine
    from eicvibe.store.machine import write_routes

    lattice = load_machine(toy).lattice
    quad = next(p for p in lattice.layout("ext").placements if p.kind is ElementKind.QUADRUPOLE)
    write_routes(toy, {"ring": {"branches": ["inj", "ring", "ext"], "stored": ["ring"], "mode": "hot"}})
    k1 = quad.element.MagneticMultipoleP.Kn1
    write_settings(
        toy, "hot", [Setting(quad.id, "MagneticMultipoleP.Kn1", 1.5 * k1)], lattice, "the line stronger"
    )
    text = SHOTS.replace("beam: {from: fill}", "beam: {particles: 50}")
    where = {}
    for name, line in (("own", ""), ("hot", "mode: hot\n"), ("design", "mode: design\n")):
        (toy / "tasks" / f"{name}.yaml").write_text(text + line)
        done = run_task(toy, name, tmp_path / "runs")
        where[name] = done.history.turn_by_turn(0, 3).x.position
    assert np.array_equal(where["own"], where["hot"]) and not np.array_equal(where["own"], where["design"])
    (toy / "tasks" / "odd.yaml").write_text(text + "mode: cold\n")
    assert "tasks: odd: no settings/cold.yaml" in check_machine(toy)
