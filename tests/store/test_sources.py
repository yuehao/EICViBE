"""Engineering data kept elsewhere: named, linked and asked for, never copied (ADR 0024)."""

import json
import sys
from pathlib import Path

import pytest

from eicvibe.api.catalog import Catalog
from eicvibe.api.demo import demo_lattice
from eicvibe.domain.lattice import ElementKind
from eicvibe.domain.machine import describe_machine
from eicvibe.store import FileError, check_machine, load_machine, write_machine
from eicvibe.store.cli import main as cli
from eicvibe.store.device_files import read_devices, rename_references, write_devices
from eicvibe.store.sources import take_from
from eicvibe.store.tools import ToolError, ask, compared

SOURCES = """\
# kept by hand
sources:
  parts:
    title: The parts database
    url: https://parts.example.org/items/{record}
    owner: the magnet group
    revision: C
  tables:
    title: The magnet tables
    file: ../tables.txt
    read: 2026-12-01
  model:
    title: The quadrupole's field model
    tool: quad-field
    inputs: {bore: 0.05, turns: 10}
links:
  ring/QF_*: [parts#QF 100/A]
  ring/QF_1: [tables#sheet 1/QF_1]
"""


@pytest.fixture
def folder(tmp_path):
    """The demo's machine folder; the injection line's first quadrupole has its numbers from a model."""
    lattice = demo_lattice()
    description = describe_machine(
        lattice,
        {"ring": None, "injection": None, "extraction": None},
        series={"ring": (ElementKind.BEND, ElementKind.QUADRUPOLE)},
    )
    folder = tmp_path / "demo"
    write_machine(folder, lattice, description, source={"importer": "test"})
    (folder / "sources.yaml").write_text(SOURCES)
    (tmp_path / "tables.txt").write_text("the tables")
    power = folder / "devices" / "power.yaml"
    text = power.read_text()
    [line] = [x for x in text.splitlines() if x.strip().startswith("injection/Q1_1:")]
    assert "transfer: quadrupole-placeholder, limits: [" in line
    changed = line.replace("quadrupole-placeholder", "q1-model").replace(
        ", magnets:", ", limits_from: model#Q1, magnets:"
    )
    model = "{kind: polynomial, coefficients: [0.0, 0.1], field_unit: T/m, source: design, from: model#Q1}"
    power.write_text(
        text.replace(line, changed).replace("transfer:\n", f"transfer:\n  q1-model: {model}\n", 1)
    )
    return folder


def supply(machine, key):
    return next(s for s in machine.description.supplies if s.key == key).circuits[0]


def test_a_number_says_where_it_is_recorded_and_the_files_keep_it(folder, tmp_path):
    rf = folder / "devices" / "rf.yaml"
    assert rf.read_text().count("]}") == 1
    rf.write_text(rf.read_text().replace("]}", "], from: parts#CAV-2}"))
    machine = load_machine(folder)
    circuit = supply(machine, "injection/Q1_1")
    assert circuit.magnets[0].transfer.origin == circuit.limits_from == "model#Q1"
    assert supply(machine, "injection/Q2_1").limits_from is None
    [station] = machine.description.rf
    assert station.limits_from == "parts#CAV-2"
    settings = {c.limits_from for c in machine.registry.channels if c.control_limits is not None}
    assert settings == {"model#Q1", "parts#CAV-2", None}
    write_devices(machine.description, machine.lattice, tmp_path / "again")
    assert read_devices(tmp_path / "again", machine.lattice) == machine.description
    assert check_machine(folder) == []


def test_links_go_by_magnet_or_pattern_and_follow_renames(folder):
    machine = load_machine(folder)
    names = {o.name: o.id for b in machine.lattice.branches for o in b.occurrences if b.name == "ring"}
    links = machine.sources.links
    assert links[names["QF_1"]] == ("parts#QF 100/A", "tables#sheet 1/QF_1")
    assert links[names["QF_2"]] == ("parts#QF 100/A",) and names["QD_1"] not in links
    file = folder / "sources.yaml"
    file.write_text(SOURCES + "  ring/QX_*: [parts]\n")
    assert check_machine(folder) == ["sources: links of ring/QX_*: no such occurrence"]
    assert file in rename_references(folder, {"ring/QF_1": "ring/QF_A"})
    assert "  ring/QF_A: [tables#sheet 1/QF_1]\n" in file.read_text()


def test_the_check_says_what_is_unknown_or_changed(folder, tmp_path, capsys):
    file = folder / "sources.yaml"
    assert take_from(folder, {"tables": tmp_path / "tables.txt"}) == file  # its digest was not recorded
    assert check_machine(folder) == []
    (tmp_path / "tables.txt").write_text("the tables, revised")
    [changed] = check_machine(folder)
    assert changed.startswith("sources: tables: ../tables.txt changed since its numbers were taken on 2")
    (tmp_path / "tables.txt").unlink()
    assert check_machine(folder) == []  # a colleague's computer need not have the file
    file.write_text(file.read_text().replace("  model:\n", "  modell:\n"))
    [unknown] = check_machine(folder)
    assert "sources.yaml has no source 'model' (transfer functions of 0.1 T/m/A and 1 more)" in unknown
    assert cli(["sources", str(folder)]) == 0
    said = capsys.readouterr().out
    assert "demo: 3 sources" in said and "model: not in sources.yaml" in said
    assert "../tables.txt (not on this computer)" in said and "owner the magnet group" in said


def test_taking_numbers_from_a_file_keeps_what_people_wrote(folder, tmp_path):
    file = folder / "sources.yaml"
    new = tmp_path / "Pole tips.txt"
    new.write_text("1")
    take_from(folder, {"tables": tmp_path / "tables.txt", "poles": new})
    text = file.read_text()
    assert text.startswith("# kept by hand\n") and "owner: the magnet group" in text
    sources = load_machine(folder).sources.sources
    assert sources["tables"].title == "The magnet tables" and sources["tables"].sha256
    assert (sources["poles"].title, sources["poles"].file) == ("Pole tips", "../Pole tips.txt")
    assert take_from(folder, {"tables": tmp_path / "tables.txt", "poles": new}) is None
    assert file.read_text() == text


@pytest.mark.parametrize(
    ("old", "new", "said"),
    [
        ("https://parts.example.org/items/{record}", "javascript:alert(1)", "source parts"),
        ("    file: ../tables.txt\n", "", "say where it is"),
        ("tool: quad-field", "tool: quad-field\n    command: [rm]", "command"),  # never a folder's to say
        ("  parts:\n", "  parts#1:\n", "a name has no #"),
        ("[parts#QF 100/A]", "[two words]", "links of ring/QF_"),
        ("links:\n", "link:\n", "not link"),
    ],
)
def test_a_wrong_sources_file_is_refused_with_its_place(folder, old, new, said):
    file = folder / "sources.yaml"
    assert file.read_text().count(old) == 1
    file.write_text(file.read_text().replace(old, new))
    with pytest.raises(FileError, match="sources.yaml") as error:
        load_machine(folder)
    assert said in str(error.value)


def test_the_viewer_shows_and_opens_them(folder):
    catalog = Catalog([folder], refresh_interval=0.0)
    [revision] = catalog.current()
    lattice = revision.views.lattice
    ids = {f"{b.name}/{o.name}": o.id for b in lattice.branches for o in b.occurrences}
    [record] = revision.views.occurrence(ids["ring/QF_2"]).records
    assert (record.title, record.record, record.owner) == (
        "The parts database",
        "QF 100/A",
        "the magnet group",
    )
    assert record.url == "https://parts.example.org/items/QF%20100%2FA"
    [power] = [p for d in revision.views.occurrence(ids["injection/Q1_1"]).devices for p in d.power]
    assert power.transfer.recorded.title == power.limits_recorded.title == "The quadrupole's field model"
    assert power.limits_recorded.url is None
    [power] = [p for d in revision.views.occurrence(ids["injection/Q2_1"]).devices for p in d.power]
    assert power.transfer.recorded is None and power.limits_recorded is None
    # A change of the sources alone reaches the viewer: its answers are cached by revision.
    file = folder / "sources.yaml"
    file.write_text(file.read_text().replace("the magnet group", "someone else"))
    [again] = catalog.current()
    assert again.registry_tag != revision.registry_tag
    assert again.views.occurrence(ids["ring/QF_2"]).records[0].owner == "someone else"


# -- tools -------------------------------------------------------------------------------------------------


@pytest.fixture
def tool(tmp_path, monkeypatch):
    """Makes this computer know a tool ``quad-field``: a Python script of the test's."""

    def make(script: str, timeout: float = 60.0) -> None:
        program = tmp_path / "quad_field.py"
        program.write_text(script)
        known = {"tools": {"quad-field": {"command": [sys.executable, str(program)], "timeout": timeout}}}
        (tmp_path / "tools.yaml").write_text(json.dumps(known))

    monkeypatch.setenv("EICVIBE_TOOLS", str(tmp_path / "tools.yaml"))
    return make


SATURATES = """
import json, sys
from pathlib import Path
asked = json.load(sys.stdin)
Path("scratch.txt").write_text("a field map")
assert asked["format"] == "eicvibe-tool 1" and asked["inputs"] == {"bore": 0.05, "turns": 10}
curve = {"kind": "table", "currents": [0, 5, 10], "fields": [0, 0.5, 0.9], "field_unit": "T/m"}
answers = {name: {"transfer": curve, "limits": [0, 8]} for name in asked["records"]}
print(json.dumps({"format": "eicvibe-tool 1", "revision": "v3", "records": answers}))
"""


def test_a_tools_numbers_are_shown_beside_the_folders_and_not_written(folder, tool, capsys):
    tool(SATURATES)
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    low, high = supply(load_machine(folder), "injection/Q1_1").limits
    assert high > 10
    assert cli(["sources", str(folder), "--ask", "model"]) == 0
    said = capsys.readouterr().out
    assert "model, revision v3:" in said
    assert "model#Q1: 1 T/m at 10 A here, 0.9 by the tool (-10.00%)" in said
    assert f"model#Q1: limits {low:g} to {high:g} here (injection/Q1_1), 0 to 8 by the tool" in said
    assert {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == before
    assert not Path("scratch.txt").exists()


def test_a_tool_that_agrees_or_answers_in_other_units_says_so(folder, tool):
    machine = load_machine(folder)
    low, high = supply(machine, "injection/Q1_1").limits
    same = SATURATES.replace("0.5, 0.9]", "0.5, 1.0]").replace("[0, 8]", f"[{low}, {high}]")
    tool(same)
    lines = compared(machine, "model", ask(machine, "model"))
    assert "1 by the tool (the same)" in lines[1] and lines[2].endswith("the same by the tool")
    tool(same.replace("T/m", "T"))
    assert "in T, where the folder's is in T/m" in compared(machine, "model", ask(machine, "model"))[1]


@pytest.mark.parametrize(
    ("script", "said"),
    [
        ("import sys; sys.exit('no licence')", "tool quad-field failed (1): no licence"),
        ("print('hello')", "did not answer in the format eicvibe-tool 1"),
        ('print(\'{"format": "eicvibe-tool 1", "records": {}}\')', "did not answer for Q1"),
    ],
)
def test_a_tool_that_fails_is_said(folder, tool, script, said):
    tool(script)
    with pytest.raises(ToolError) as error:
        ask(load_machine(folder), "model")
    assert said in str(error.value)


def test_a_tool_that_takes_too_long_is_stopped(folder, tool):
    tool("import time; time.sleep(60)", timeout=0.3)
    with pytest.raises(ToolError, match="did not answer within 0.3 s"):
        ask(load_machine(folder), "model")


def test_only_tools_this_computer_names_are_run(folder, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("EICVIBE_TOOLS", str(tmp_path / "none.yaml"))
    assert cli(["sources", str(folder), "--ask", "model"]) == 1
    assert "this computer has no tool 'quad-field': name its command in" in capsys.readouterr().err
    machine = load_machine(folder)
    with pytest.raises(ToolError, match="source parts is no tool's"):
        ask(machine, "parts")
    with pytest.raises(ToolError, match="no source 'nothing'"):
        ask(machine, "nothing")
