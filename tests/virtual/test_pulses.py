"""A ring's pulsed kickers (ADR 0019): a program fired turn by turn, the schedule carrying it, the turns a
bunch crosses the septum, and an accumulator run that injects and extracts on its pulses."""

from contextlib import contextmanager

import numpy as np
import pytest

pytest.importorskip("xtrack")

from eicvibe.domain.machine import describe_machine  # noqa: E402
from eicvibe.engines import engine  # noqa: E402
from eicvibe.engines.contracts import Options  # noqa: E402
from eicvibe.store import write_beam, write_machine, write_pulses  # noqa: E402
from eicvibe.store.beams import DeliveredBeam  # noqa: E402
from eicvibe.virtual import Beam, BpmHistory, RingRun, RingTransfer, fire, pass_through  # noqa: E402
from eicvibe.virtual.schedule import Schedule  # noqa: E402
from tests.virtual.accumulator import (  # noqa: E402
    KNIFE,
    OFFSET,
    THICKNESS,
    accumulator,
    period,
    pulses,
    route,
)


@pytest.fixture(scope="module")
def toy():
    lattice = accumulator()
    return lattice, route(lattice), RingTransfer.of(lattice, route(lattice), "ring")


@contextmanager
def opened(lattice, branch: str):
    session = engine("xsuite").open(lattice, branch)
    try:
        yield session
    finally:
        session.close()


def kicker(lattice, name: str) -> tuple[str, str]:
    [placed] = [p for p in lattice.layout("ring").placements if p.name == name]
    return placed.id, "MagneticMultipoleP.Kn0L"


def test_a_pulse_centred_on_the_bunch_kicks_it_once_and_a_late_one_on_the_next_turn_too(toy):
    lattice, _, transfer = toy
    t = period()
    centred = fire(pulses(injection=(1e-3, 2e-3, 3e-3)), "injection", lattice, transfer.landing, 10, t)
    assert centred.values == {kicker(lattice, f"K_{n}"): {10: n * 1e-3} for n in (1, 2, 3)}
    assert (centred.first, centred.last, centred.event) == (10, 10, 10)
    # 0.164 of a turn late (the BAR's 20 ns of its 122 ns): 96 % on the turn, 11 % on the next.
    late = fire(
        pulses(injection=(1e-3, 0, 0), delay=0.164 * t), "injection", lattice, transfer.landing, 10, t
    )
    seen = late.values[kicker(lattice, "K_1")]
    assert seen == pytest.approx(
        {10: 1e-3 * np.cos(np.pi * 0.164 / 1.8), 11: 1e-3 * np.cos(np.pi * 0.836 / 1.8)}
    )
    assert seen[11] == pytest.approx(0.112e-3, abs=1e-6)
    # A kick a turn early fires on the bunch's passage before the event: the event waits for it.
    out = fire(pulses(early=2e-3), "extraction", lattice, transfer.leaving, 10, t)
    assert out.values[kicker(lattice, "K_3")] == {9: 2e-3} and out.first == 9
    assert out.moved(20).values[kicker(lattice, "K_3")] == {19: 2e-3}


def test_each_pulse_is_off_by_the_jitter_drawn_for_it(toy):
    lattice, _, transfer = toy
    draws = [
        fire(
            pulses(injection=(1e-3, 1e-3, 1e-3), jitter=0.01),
            "injection",
            lattice,
            transfer.landing,
            0,
            period(),
            rng,
        )
        for rng in (np.random.default_rng(1), np.random.default_rng(1), np.random.default_rng(2))
    ]
    assert draws[0].peaks == draws[1].peaks != draws[2].peaks
    assert all(abs(v / 1e-3 - 1) < 0.05 for d in draws for v in d.peaks.values())


def test_the_schedule_gives_a_kicker_its_setting_and_pulse_and_leaves_it_at_its_setting(toy):
    lattice, _, transfer = toy
    k = kicker(lattice, "K_1")
    s = Schedule({k: 5e-5}, design=lambda key: 0.0, to_engine=dict)
    s.change(0, {k: 1e-4}, 0)  # its own setting, a step
    firing = fire(
        pulses(injection=(1e-3, 0, 0), delay=0.164 * period()),
        "injection",
        lattice,
        transfer.landing,
        10,
        period(),
    )
    s.pulses.append(firing)
    _, ramps = s.window(5, 10)  # turns 5 to 14
    [ramp] = [r for r in ramps if k in r.start]
    expected = np.full(10, 1e-4)
    expected[5:7] += [firing.values[k][10], firing.values[k][11]]
    assert (
        np.asarray(ramp.fraction) == pytest.approx(expected)
        and ramp.start == {k: 0.0}
        and ramp.end == {k: 1.0}
    )
    own = {key: s.value(key, 11) for key in firing.keys}  # K_1's 1e-4; K_2's and K_3's none
    assert s.at(11) == (None, pytest.approx({key: own[key] + firing.values[key].get(11, 0.0) for key in own}))
    s.advance(12)
    assert s.pulses == [firing]  # turn 12, back at its setting, is yet to go to the engine
    _, ramps = s.window(12, 4)
    assert [np.asarray(r.fraction) for r in ramps if k in r.start][0] == pytest.approx(np.full(4, 1e-4))
    s.advance(16)
    assert s.pulses == [] and s.window(16, 4)[1] == []


def test_a_kicker_whose_pulse_ends_without_beam_is_due_at_its_setting(toy):
    lattice, _, transfer = toy
    k = kicker(lattice, "K_1")
    s = Schedule({k: 5e-5}, design=lambda key: 0.0, to_engine=dict)
    firing = fire(pulses(injection=(1e-3, 0, 0)), "injection", lattice, transfer.landing, 10, period())
    s.pulses.append(firing)
    assert s.advance(11) == {} and s.pulses  # the beam is lost on the pulse's turn: the engine is left at it
    assert s.advance(40, tracked=False) == {key: (5e-5 if key == k else 0.0) for key in firing.keys}
    assert s.pulses == []


def test_a_pulse_owns_its_kicker_over_a_change_still_ramping_in(toy):
    lattice, _, transfer = toy
    k = kicker(lattice, "K_1")
    s = Schedule({}, design=lambda key: 0.0, to_engine=dict)
    s.change(0, {k: 1e-4}, 100)  # ramping in over 100 turns
    s.pulses.append(
        fire(pulses(injection=(1e-3, 0, 0)), "injection", lattice, transfer.landing, 50, period())
    )
    _, ramps = s.window(49, 3)
    [ramp] = [r for r in ramps if k in r.start]  # one ramp moves it: the pulse's, with its setting
    assert np.asarray(ramp.fraction) == pytest.approx([s.value(k, 49), s.value(k, 50) + 1e-3, s.value(k, 51)])


def test_apertures_take_what_hits_the_knife_at_the_ends_they_act_at(toy):
    lattice, _, transfer = toy
    with opened(lattice, "ring") as ring, opened(lattice, "inj") as inj:
        ids = [p.id for p in lattice.layout("ring").placements]
        septum = ids.index(transfer.landing) - 1
        bunch = np.zeros((3, 6))
        bunch[:, 0] = [0.0, KNIFE - 1e-3, KNIFE + 1e-3]  # at the septum's entrance (no angle: a drift)
        done = pass_through(ring, lattice, bunch, ids[septum], ids[septum + 1], [], Options())
        assert done.lost == {"SEPT_1": 1} and done.stopped["SEPT_1"][0, 0] == pytest.approx(KNIFE + 1e-3)
        assert sorted(done.particles[:, 0]) == pytest.approx([0.0, KNIFE - 1e-3])
        # The injected beam comes out of the line's side of the septum: inside the knife's outer face
        # (25 mm out in the ring, -5 mm in the line), it is lost on the knife.
        line = transfer.before[0]
        arriving = np.zeros((2, 6))
        arriving[:, 0] = [0.0, KNIFE + THICKNESS - OFFSET - 1e-3]
        landed, lost = transfer.deliver({line.branch: inj}, arriving, Options())
        assert lost == {"ISEPT_1": 1} and landed[0, 0] == pytest.approx(OFFSET)


def test_on_an_injection_turn_the_bunch_joins_the_stored_one_where_it_lands(toy):
    lattice, _, transfer = toy
    observe = [p.id for p in lattice.layout("ring").placements if p.name.startswith("BPM")]
    with opened(lattice, "ring") as ring:
        stored, arriving = np.zeros((4, 6)), np.zeros((3, 6))
        arriving[:, 0] = OFFSET
        turn = transfer.injection_turn(ring, stored, arriving, observe, Options())
    ids = [p.id for p in lattice.layout("ring").placements]
    before = [ids.index(o) < ids.index(transfer.landing) for o in observe]
    assert list(turn.count) == [4 if b else 7 for b in before]  # the BPMs after it see both
    assert len(turn.particles) == 7 and turn.lost == {} and turn.kept.tolist() == list(range(7))
    after = observe[before.index(False)]
    assert turn.x[observe.index(after)] == pytest.approx(3 * OFFSET / 7, rel=0.05)  # the centroid of both


def test_on_an_extraction_turn_what_the_bump_takes_over_the_knife_goes_into_the_line(toy):
    lattice, _, transfer = toy
    observe = [p.id for p in lattice.layout("ring").placements if p.name.startswith("BPM")]
    k2 = kicker(lattice, "K_2")
    ids = [p.id for p in lattice.layout("ring").placements]
    with opened(lattice, "ring") as ring, opened(lattice, "ext") as ext:
        ring.update({k2: -0.03})
        stored = np.zeros((41, 6))
        stored[:, 1] = np.linspace(-4e-3, 4e-3, 41)  # spread out, so that the bump takes some over the knife
        at_fork = pass_through(ring, lattice, stored, ids[0], transfer.leaving, (), Options()).particles[:, 0]
        turn, entering, out = transfer.extraction_turn(ring, ext, stored, observe, Options(), Options())
        on_axis, _, _ = transfer.extraction_turn(ring, ext, np.zeros((1, 6)), observe, Options(), Options())
    over, on_knife = at_fork > KNIFE, (at_fork > KNIFE) & (at_fork < KNIFE + THICKNESS)
    assert 0 < over.sum() < 41 and on_knife.any()
    assert len(entering) == over.sum()  # beyond the knife's inner face: out of the ring
    assert out.lost == {"ESEPT_1": on_knife.sum()} and len(out.particles) == (over & ~on_knife).sum()
    assert len(turn.particles) + sum(turn.lost.values()) == (~over).sum()  # the rest stay, or hit it leaving
    assert set(turn.kept) <= set(np.flatnonzero(~over))  # which they are, of those stored
    assert np.sort(entering[:, 0]) == pytest.approx(np.sort(at_fork[over]) - OFFSET)  # in the line's frame
    assert len(on_axis.particles) == 0  # the bunch's centre leaves: about 30 mm out


def run(toy, folder, program, turns: int, values=None, delivered=None, charge=None) -> RingRun:
    lattice, fill, _ = toy
    return RingRun(
        lattice,
        "ring",
        folder,
        engine="xsuite",
        effects=frozenset(),
        beam=Beam(particles=20, emittance_x=1e-9, emittance_y=1e-9, charge=charge),
        delivered=delivered,
        turns=turns,
        buffer_turns=128,
        chunk=64,
        pulses=program,
        route=fill,
        values=values,
    )


def test_an_accumulator_adds_each_bunch_its_line_brings_to_the_stored_one(toy, tmp_path):
    lattice = toy[0]
    q1, q2 = (
        (p.id, "MagneticMultipoleP.Kn1")
        for p in lattice.layout("inj").placements
        if p.name[:2] in ("Q1", "Q2")
    )
    # The line's settings go to the line, not the ring's session, which takes no other branch's.
    ring = run(
        toy, tmp_path / "run", pulses(), 200, values={q1: 0.31}
    ).start()  # the first bunch, on its pulses
    ring.wait(60)
    ring.update({q2: -0.29}, reason="the line's quadrupole")  # at once, as a line's magnets settle
    # On a turn of its own, not whenever the wait returns: the turns around it stay in the buffer.
    ring.plan(150, "inject")
    ring.wait()
    ring.stop()
    assert ring.error is None and ring.values[q2] == -0.29
    history = BpmHistory.open(tmp_path / "run")
    injected = [e for e in history.events() if e["kind"] == "inject"]
    assert [(e["turn"] > 0, e["particles"], e["stored"]) for e in injected] == [
        (False, 20, 0),
        (True, 20, 20),
    ]
    assert injected[0]["kicks"] == {"K_1": 1e-4, "K_2": 0.0, "K_3": 0.0}  # its peaks, without jitter
    assert history.info.pulses["injection"][0] == {"kicker": "K_1", "peak": 1e-4}
    assert history.info.beam["injected"]["route"] == "fill"
    second = injected[1]["turn"]
    tbt = history.turn_by_turn(second - 2, 4)
    lattice, _, transfer = toy
    ids = [p.id for p in lattice.layout("ring").placements]
    after = [k for k, o in enumerate(history.info.occurrences) if ids.index(o) > ids.index(transfer.landing)]
    # The BPMs after where it lands read twice the charge from that turn on; those before, from the next.
    assert tbt.x.intensity[after[0]].tolist() == pytest.approx([1.0, 1.0, 2.0, 2.0])
    assert tbt.x.intensity[0].tolist() == pytest.approx([1.0, 1.0, 1.0, 2.0])


def delivered(lattice, charge: float, particles: int = 12) -> DeliveredBeam:
    """A small bunch delivered at the injection line's start."""
    sizes = [1e-4, 1e-5, 1e-4, 1e-5, 1e-3, 1e-4]
    bunch = np.random.default_rng(5).standard_normal((particles, 6)) * sizes
    pc = lattice.initial_conditions(lattice.layout("inj").id).reference.pc_ref
    return DeliveredBeam("inj", bunch, charge, pc, {"code": "test"})


def test_an_accumulator_holds_the_charge_of_the_beam_delivered_to_it(toy, tmp_path):
    """Each bunch is a sample of the delivered beam (12 particles, fewer than the 20 sampled), at its
    charge, unless the run's beam gives one of its own."""
    beam = delivered(toy[0], 1.7e-9)
    for own, charge in ((None, 1.7), (0.5e-9, 0.5)):
        folder = tmp_path / str(own)
        ring = run(toy, folder, pulses(), 100, delivered=beam, charge=own)
        ring.plan(50, "inject")
        with ring:
            ring.wait()
        assert ring.error is None and ring.sent == 12
        history = BpmHistory.open(folder)
        assert [e["particles"] for e in history.events() if e["kind"] == "inject"] == [12, 12]
        intensity = history.turn_by_turn(0, 100).x.intensity[0]
        assert intensity[45] == pytest.approx(charge) and intensity[95] == pytest.approx(2 * charge)
        told = history.info.beam
        assert told["charge"] == pytest.approx(charge * 1e-9)
        assert told["injected"]["delivered"]["charge"] == 1.7e-9
    # A ring whose bunches do not come down the lines has Gaussians of its own, whatever is delivered.
    ring = run(toy, tmp_path / "own", pulses(injection=None), 32, delivered=beam)
    assert (ring.sent, ring.charge) == (20, 1e-9)


def test_a_ring_extracts_its_stored_bunch_into_the_line_after_it(toy, tmp_path):
    ring = run(toy, tmp_path / "run", pulses(injection=None, early=1e-6), 400).start()  # a matched bunch
    ring.wait(50)
    ring.extract()
    ring.wait()
    ring.stop()
    assert ring.error is None
    history = BpmHistory.open(tmp_path / "run")
    [extract] = [e for e in history.events() if e["kind"] == "extract"]
    assert (extract["into"], extract["left"], extract["particles"], extract["remaining"]) == (
        "ext",
        20,
        20,
        0,
    )
    assert abs(extract["x"]) < 0.006 and extract["kicks"] == {"K_2": -0.03, "K_3": 1e-6}
    assert extract["turn"] > 50  # a turn after the command at the earliest: K_3 fires a turn before
    assert (history.turn_by_turn(395, 5).x.intensity == 0).all()  # the ring is empty


def test_a_machines_pulsed_ring_runs_so_from_the_command_line_a_notebook_and_the_service(
    toy, tmp_path, capsys, monkeypatch
):
    """Its bunches come down the lines, samples of the beam delivered there, wherever it is started."""
    monkeypatch.setattr("eicvibe.virtual.ring.default_effects", lambda *_: frozenset())  # it has no RF
    import eicvibe.notebook as ev
    from eicvibe.va import Role, User, VirtualAccelerator, load_source
    from eicvibe.virtual.__main__ import main

    lattice, folder = toy[0], tmp_path / "machine"
    write_machine(folder, lattice, describe_machine(lattice))
    write_pulses(folder, pulses())
    write_beam(folder, delivered(lattice, 1.7e-9))
    (folder / "routes.yaml").write_text("routes:\n  fill: {branches: [inj, ring, ext], stored: [ring]}\n")

    def injected(run) -> tuple:
        info = BpmHistory.open(run).info
        return info.pulses and info.pulses["name"], info.beam.get("injected", {}).get("delivered", {}).get(
            "charge"
        )

    [q1] = [p.name for p in lattice.layout("inj").placements if p.name.startswith("Q1")]
    command = ["ring", str(folder), "--branch", "ring", "--engine", "xsuite", "--fidelity", "fast"]
    command += ["--particles", "8", "--turns", "32"]
    line = ["--set", f"{q1}:MagneticMultipoleP.Kn1=0.31"]  # a line's setting: the run tracks it too
    main([*command, *line, "--out", str(tmp_path / "command")])
    said = capsys.readouterr().out
    assert "injecting along the route fill (inj, ring, ext), on its pulses" in said
    assert "delivered at inj (12 particles" in said
    assert injected(tmp_path / "command") == ("ring", 1.7e-9)
    assert 0.31 in BpmHistory.open(tmp_path / "command").info.values.values()
    main([*command, "--no-pulses", "--out", str(tmp_path / "matched")])
    assert injected(tmp_path / "matched") == (None, None)

    machine = ev.machine(folder)
    options = {"engine": "xsuite", "fidelity": ev.Fidelity.FAST, "beam": ev.Beam(particles=8), "turns": 32}
    for pulsed, expected in ((True, ("ring", 1.7e-9)), (False, (None, None))):
        ring = ev.start_ring(machine, "ring", tmp_path / f"notebook {pulsed}", pulses=pulsed, **options)
        ring.wait(32)
        ring.stop()
        assert injected(tmp_path / f"notebook {pulsed}") == expected

    va = VirtualAccelerator(load_source(folder), tmp_path / "state")
    admin = User("root", Role.ADMIN)
    made = va.create(admin, name="Acc", kind="ring", target="ring", engine="xsuite", fidelity="fast")
    ring = va._run(va._instance(made["id"]).spec, {})
    assert ring.pulses.name == "ring" and ring.delivered.charge == 1.7e-9
    va.close()

    # Pulses whose route is gone: told so, and what to do.
    (folder / "routes.yaml").write_text("routes: {}\n")
    with pytest.raises(SystemExit, match="need the route fill.*--no-pulses"):
        main([*command, "--out", str(tmp_path / "none")])
