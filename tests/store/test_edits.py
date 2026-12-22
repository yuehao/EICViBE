"""Changes of a machine folder made whole or not at all: a write that fails, by whatever cause, leaves the
folder byte for byte as it was."""

import os
import stat

import pytest

from eicvibe.api.demo import demo_lattice
from eicvibe.domain.lattice import ElementKind
from eicvibe.domain.machine import describe_machine
from eicvibe.store import FileError, check_machine, edited, load_lattice, load_machine, write_machine
from eicvibe.store import edits as edits_module
from eicvibe.store.yamlio import write_file


@pytest.fixture
def folder(tmp_path):
    lattice = demo_lattice()
    description = describe_machine(
        lattice,
        {"ring": None, "injection": None, "extraction": None},
        series={"ring": (ElementKind.BEND, ElementKind.QUADRUPOLE)},
    )
    write_machine(tmp_path / "demo", lattice, description)
    return tmp_path / "demo"


def contents(folder):
    """Every file under ``folder``, hidden and left-over ones too."""
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def rename_in(path, old, new):
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


def test_an_edit_lands_whole_and_touches_nothing_else(folder):
    (folder / "build").mkdir()
    (folder / "build" / "lattice.json").write_text("{}")
    (folder / "notes.txt").write_text("mine")
    before = contents(folder)
    with edited(folder) as draft:
        assert not (draft / "build").exists() and not (draft / "notes.txt").exists()  # not the machine's
        rename_in(draft / "lattice" / "ring.yaml", "Kn1: 0.4", "Kn1: 0.41")
        (draft / "settings").mkdir()
        (draft / "settings" / "new.yaml").write_text("settings: {}\n")
        assert contents(folder) == before  # nothing before the end
    after = contents(folder)
    assert {name for name in after if after[name] != before.get(name)} == {
        "lattice/ring.yaml",
        "settings/new.yaml",
    }
    assert set(before) <= set(after) and check_machine(folder) == []


def test_an_edit_that_stops_half_way_changes_nothing(folder):
    before = contents(folder)
    with pytest.raises(RuntimeError, match="the designs' disk is gone"), edited(folder) as draft:
        (draft / "machine.yaml").write_text("")
        (draft / "lattice" / "ring.yaml").write_text("")
        raise RuntimeError("the designs' disk is gone")
    assert contents(folder) == before


def test_an_edit_that_would_not_load_is_refused_and_says_why(folder):
    before = contents(folder)
    with pytest.raises(FileError) as refused, edited(folder) as draft:
        rename_in(draft / "lattice" / "ring.yaml", "{name: COR_1,", "{name: HCOR_1,")
    message = str(refused.value)
    assert message.startswith(f"{folder}: nothing was written, as with this change the folder would not load")
    assert "devices/power.yaml: " in message and "no occurrence 'ring/COR_1'" in message
    assert "eicvibe-edit-" not in message  # the folder's own file is named, not the scratch copy's
    assert contents(folder) == before


@pytest.mark.parametrize("fails_at", [1, 2, 3])
def test_a_rename_that_fails_puts_back_those_before_it(folder, monkeypatch, fails_at):
    before = contents(folder)
    replace, calls = os.replace, []

    def failing(source, target):
        calls.append(target)
        if len(calls) == fails_at:
            raise OSError("no space left on device")
        replace(source, target)

    with pytest.raises(OSError, match="no space left"), edited(folder) as draft:
        rename_in(draft / "lattice" / "ring.yaml", "Kn1: 0.4", "Kn1: 0.41")
        (draft / "beams").mkdir()
        (draft / "lattice" / "extra.yaml").write_text("{}\n")  # a new file, put back by removing it
        rename_in(draft / "machine.yaml", "name: ", "name:  ")
        monkeypatch.setattr(edits_module.os, "replace", failing)
    assert len(calls) >= fails_at
    assert contents(folder) == before


def test_machine_yaml_comes_last(folder, monkeypatch):
    """Its presence is what makes a folder a machine folder: a new one is one only once it is whole."""
    replace, names = os.replace, []

    def noted(source, target):
        names.append(os.path.basename(target))
        replace(source, target)

    with edited(folder) as draft:
        rename_in(draft / "machine.yaml", "name: ", "name:  ")
        rename_in(draft / "naming.yaml", "tokens:", "tokens: ")
        rename_in(draft / "lattice" / "ring.yaml", "Kn1: 0.4", "Kn1: 0.41")
        monkeypatch.setattr(edits_module.os, "replace", noted)
    assert names == ["ring.yaml", "naming.yaml", "machine.yaml"]


def test_a_file_someone_saved_meanwhile_is_not_overwritten(folder):
    ring = folder / "lattice" / "ring.yaml"
    with pytest.raises(FileError, match="ring.yaml: changed while it was being replaced"):
        with edited(folder) as draft:
            rename_in(draft / "naming.yaml", "tokens:", "tokens: ")
            rename_in(draft / "lattice" / "ring.yaml", "Kn1: 0.4", "Kn1: 0.41")
            ring.write_text(ring.read_text() + "# my note\n")
            before = contents(folder)
    assert contents(folder) == before and ring.read_text().endswith("# my note\n")
    with edited(folder) as draft:  # a file the edit does not change is no conflict
        rename_in(draft / "naming.yaml", "tokens:", "tokens: ")
        ring.write_text(ring.read_text() + "# another\n")
    assert ring.read_text().endswith("# my note\n# another\n")


def test_a_file_is_written_whole_with_its_permissions_and_through_a_link(tmp_path, monkeypatch):
    path = tmp_path / "a.yaml"
    path.write_text("old\n")
    path.chmod(0o640)
    link = tmp_path / "link.yaml"
    link.symlink_to(path)
    write_file(link, "new\n")
    assert link.is_symlink() and path.read_text() == "new\n"
    assert stat.S_IMODE(path.stat().st_mode) == 0o640

    def full(_):
        raise OSError("no space left on device")

    monkeypatch.setattr("eicvibe.store.yamlio.os.fsync", full)
    with pytest.raises(OSError, match="no space left"):
        write_file(path, "half of it")
    assert path.read_text() == "new\n" and sorted(p.name for p in tmp_path.iterdir()) == [
        "a.yaml",
        "link.yaml",
    ]


def test_a_design_set_in_two_branches_is_set_in_both_or_neither(folder, monkeypatch):
    from eicvibe.store import set_design

    lattice = load_lattice(folder)
    counts = {}
    for branch in lattice.branches:
        for occurrence in branch.occurrences:
            counts[occurrence.element] = counts.get(occurrence.element, 0) + 1
    once = {
        branch.name: next(
            p.id
            for p in lattice.layout(branch.name).placements
            if counts[p.definition.id] == 1 and p.kind in (ElementKind.BEND, ElementKind.QUADRUPOLE)
        )
        for branch in lattice.branches
        if branch.name in ("injection", "extraction")
    }
    values = {(occurrence, "MagneticMultipoleP.Kn2"): 0.5 for occurrence in once.values()}
    before = contents(folder)
    replace, calls = os.replace, []

    def failing(source, target):
        calls.append(target)
        if len(calls) == 2:
            raise OSError("no space left on device")
        replace(source, target)

    with monkeypatch.context() as patched, pytest.raises(OSError, match="no space left"):
        real = edits_module._replace

        def at_the_end(*args):
            patched.setattr(edits_module.os, "replace", failing)
            real(*args)

        patched.setattr(edits_module, "_replace", at_the_end)
        set_design(folder, values, lattice)
    assert contents(folder) == before
    assert len(set_design(folder, values, lattice)) == 2
    design = load_machine(folder).lattice
    assert all(design.placement(o).element.MagneticMultipoleP.Kn2 == 0.5 for o in once.values())
