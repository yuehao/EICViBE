"""A machine's states tell the truth: failed when its run ends by itself, stopped when it is stopped as it
starts, and running with every setting written meanwhile."""

import errno
import threading
import time
from contextlib import contextmanager
from datetime import datetime

import pytest

pytest.importorskip("xtrack")

from eicvibe.api.demo import write_demo  # noqa: E402
from eicvibe.va import Role, User, VirtualAccelerator, load_source, service  # noqa: E402
from eicvibe.va.service import Conflict  # noqa: E402

ADMIN = User("root", Role.ADMIN)


@pytest.fixture
def va(tmp_path):
    made = VirtualAccelerator(load_source(write_demo(tmp_path / "files")), tmp_path / "state")
    yield made
    made.close()


def ring(va) -> str:
    return va.create(ADMIN, name="Ring", kind="ring", target="ring", engine="xsuite", fidelity="fast",
                     particles=4, rate=20000)["id"]  # fmt: skip


def wait(va, machine: str, state: str, timeout: float = 60.0) -> dict:
    deadline = time.monotonic() + timeout
    while (found := va.machine(machine))["state"] != state:
        assert found["state"] != "failed", found["error"]
        assert time.monotonic() < deadline, f"{found['state']}: {found['error']}"
        time.sleep(0.02)
    return found


class FakeRun:
    """A run whose engine takes until ``opened`` is set to start, and that tracks until stopped."""

    engine, run_id, warnings, turn, cycle, tunes = "xsuite", "fake", [], 0, None, None

    def __init__(self, values):
        self.values = dict(values)
        self.opening, self.opened = threading.Event(), threading.Event()
        self.ended, self.stops, self.updates, self.error = threading.Event(), 0, [], None

    def start(self):
        self.opening.set()
        assert self.opened.wait(30)

    def update(self, values, **note):
        self.updates.append((dict(values), note))
        self.values |= values

    def join(self, timeout=None):
        return self.ended.wait(timeout)

    def stop(self, timeout=None):
        self.stops += 1
        self.ended.set()


@contextmanager
def slow_start(va, monkeypatch):
    """The machine's runs are fakes: the list of those made."""
    runs = []

    def make(spec, live):
        settings = va._machine_settings(spec.mode)
        runs.append(FakeRun(va._for(spec, settings.start_values(live))))
        return runs[-1]

    monkeypatch.setattr(va, "_run", make)
    yield runs
    for run in runs:
        run.opened.set()


def until(condition, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def corrector(va, machine: str) -> str:
    return next(c for c in va._machine_settings(None).settings if c.endswith(":sp:h"))


def test_a_run_that_ends_by_itself_leaves_the_machine_failed_and_it_starts_again(va, monkeypatch):
    """A full disk, as an engine that dies is started again by the run itself (ADR 0007)."""
    machine = ring(va)
    va.start(ADMIN, machine)
    run_id = wait(va, machine, "running")["run"]
    run = va._instance(machine).run
    full = OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(run._writer, "append", lambda *_, **__: (_ for _ in ()).throw(full))
    failed = wait(va, machine, "failed")
    assert "No space left on device" in failed["error"] and failed["run"] is None
    entry = next(a for a in va.store.actions(machine=machine) if a["action"] == "failed")
    assert entry["detail"]["run"] == run_id and entry["detail"]["error"] == failed["error"]
    va.start(ADMIN, machine)
    again = wait(va, machine, "running")
    assert again["error"] is None and again["run"] != run_id
    va.stop(ADMIN, machine)
    assert wait(va, machine, "stopped")["error"] is None


def test_what_is_written_while_a_machine_starts_reaches_its_run(va, monkeypatch):
    machine = ring(va)
    channel = corrector(va, machine)
    [key] = va._machine_settings(None).settings[channel].keys
    with slow_start(va, monkeypatch) as runs:
        va.write(ADMIN, machine, {channel: 0.1})
        va.start(ADMIN, machine)
        until(lambda: runs and runs[0].opening.is_set())
        run = runs[0]
        before = run.values[key]
        va.write(ADMIN, machine, {channel: 0.3})  # the engine is opening, with 0.1
        assert run.updates == []
        run.opened.set()
        until(lambda: run.updates)
        [(values, _)] = run.updates
        assert values == {key: pytest.approx(3 * before)} and before
        va.write(ADMIN, machine, {channel: 0.2})  # from now on, at once
        assert run.values[key] == pytest.approx(2 * before) and len(run.updates) == 2


def test_a_machine_stopped_while_it_starts_does_not_run(va, monkeypatch):
    machine = ring(va)
    with slow_start(va, monkeypatch) as runs:
        va.start(ADMIN, machine)
        until(lambda: runs and runs[0].opening.is_set())
        with pytest.raises(Conflict, match="starting"):
            va.start(ADMIN, machine)
        va.stop(ADMIN, machine)
        assert va.machine(machine)["state"] == "stopping"
        runs[0].opened.set()
        wait(va, machine, "stopped")
        assert runs[0].stops == 1 and va._instance(machine).run is None
        assert "running" not in [a["action"] for a in va.store.actions(machine=machine)]
        va.start(ADMIN, machine)  # and it can start again
        until(lambda: len(runs) == 2)
        runs[1].opened.set()
        wait(va, machine, "running")


def test_a_run_that_cannot_start_closes_what_it_opened_and_says_why(va, monkeypatch):
    machine = ring(va)
    with slow_start(va, monkeypatch) as runs:
        monkeypatch.setattr(FakeRun, "start", lambda self: (_ for _ in ()).throw(OSError("no space left")))
        va.start(ADMIN, machine)
        assert wait(va, machine, "failed")["error"] == "OSError: no space left"
        assert runs[0].stops == 1


def test_a_machines_proposals_are_computed_with_its_own_engine(va, monkeypatch):
    from eicvibe.operations import model

    asked = []

    class Asked(model.MachineModel):
        def __init__(self, *_, engine, worker, **__):
            asked.append((engine, worker.name))
            raise RuntimeError("the engine stopped")

    monkeypatch.setattr(model, "MachineModel", Asked)
    common = {"kind": "ring", "target": "ring", "fidelity": "fast"}
    for name in ("trackpad", "xsuite"):
        machine = va.create(ADMIN, name=name, engine=name, **common)["id"]
        with pytest.raises(ValueError, match="could not be computed in the model.*the engine stopped"):
            va.propose(ADMIN, machine, {"operation": "tune_move", "dqx": 0.01})
    assert asked == [("trackpad", "trackpad"), ("xsuite", "xsuite")]


def test_a_service_closing_while_a_machine_starts_leaves_no_run(tmp_path, monkeypatch):
    va = VirtualAccelerator(load_source(write_demo(tmp_path / "files")), tmp_path / "state")
    machine = ring(va)
    with slow_start(va, monkeypatch) as runs:
        va.start(ADMIN, machine)
        until(lambda: runs and runs[0].opening.is_set())
        closing = threading.Thread(target=va.close)
        closing.start()
        until(lambda: va._instance(machine).state == "stopped")
        runs[0].opened.set()
        closing.join(20)
        assert not closing.is_alive() and runs[0].stops == 1


def test_runs_started_within_a_second_have_folders_of_their_own(va, monkeypatch):
    class Still(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 22, 12, 0, 0, tzinfo=tz)

    spec = va._instance(ring(va)).spec
    monkeypatch.setattr(service, "datetime", Still)
    found = []
    for _ in range(3):
        run = va._run(spec, {})
        run.directory.mkdir(parents=True)  # as it starts
        found.append(run.run_id)
        assert run.directory.name == run.run_id
    assert found == [f"ring-20261222T120000{again}" for again in ("", "-2", "-3")]
