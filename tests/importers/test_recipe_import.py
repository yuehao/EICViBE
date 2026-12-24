"""A machine folder from its design files by its import recipe (ADR 0020), on a toy machine."""

import math

import pytest

pytest.importorskip("cpymad.madx")

from eicvibe.domain.lattice import SPECIES  # noqa: E402
from eicvibe.domain.machine import assemble_registry  # noqa: E402
from eicvibe.importers.machine import (  # noqa: E402
    assemble,
    describe,
    recipe_of,
    repository,
    update_machine,
    write_new_machine,
)
from eicvibe.store import FileError, check_machine, load_machine, name_ids  # noqa: E402
from eicvibe.store.recipe import read_recipe  # noqa: E402
from tests.importers.toy_machine import INJ, RECIPE, toy  # noqa: E402


@pytest.fixture
def machine(tmp_path):
    return toy(tmp_path)


def connections(lattice):
    return {
        (lattice.branch(e.from_branch).name, lattice.branch(e.to_branch).name): (
            e.to_occurrence and lattice.placement(e.to_occurrence).name,
            e.to_side.value,
        )
        for e in lattice.forks
    }


def test_the_recipe_says_which_file_makes_which_branch_and_how_they_join(machine):
    lattice = assemble(machine).lattice
    assert {b.name: b.kind.value for b in lattice.branches} == {
        "inj": "linac",
        "ring": "periodic",
        "ext": "linac",
        "dump": "linac",
    }
    assert lattice.branch(lattice.root_branch).name == "inj"  # the first branch
    assert connections(lattice) == {
        ("inj", "ring"): ("septum", "exit"),  # the injected beam lands at the septum's exit
        ("ring", "ext"): ("extraction_offset", "entrance"),  # the patch the line starts with
        ("ring", "dump"): (None, "entrance"),
    }
    ring = [p.name for p in lattice.layout("ring").placements]
    assert ring.index("fork_ring_to_dump") == ring.index("mk") + 1  # after the marker after QINJ
    assert ring.index("fork_ring_to_ext") == ring.index("septum") - 1  # before the septum
    # Cut: the injection line through mark.end, the extraction line from after mark.start.
    assert [p.name for p in lattice.layout("inj").placements][-1] == "mark.end"
    assert [p.name for p in lattice.layout("ext").placements][:3] == [
        "ext_start",
        "extraction_offset",
        "eseptum",
    ]
    [septum] = lattice.shared_components
    roles = {t.role: lattice.placement(t.occurrence).name for t in septum.traversals}
    assert septum.name == "toy_septum"
    assert roles == {"injection": "iseptum", "circulation": "septum", "extraction": "eseptum"}
    assert lattice.diagnose() == ()


def test_a_septum_gets_its_patches_field_and_knife(machine):
    lattice = assemble(machine).lattice
    injected = lattice.placement("injection_offset", branch="inj").element.PatchP
    extracted = lattice.placement("extraction_offset", branch="ext").element.PatchP
    # From the injected orbit (30 mm out on the exit face, at e2 toward the stored one) to the stored one.
    assert (injected.x_offset, injected.y_rot) == pytest.approx((-0.03 * math.cos(0.002), 0.002), abs=1e-6)
    assert (extracted.x_offset, extracted.y_rot) == pytest.approx((0.03, 0.002), abs=1e-12)
    assert "a test" in lattice.placement("injection_offset", branch="inj").element.MetaP.description
    for name, branch in (("iseptum", "inj"), ("eseptum", "ext")):
        bend = lattice.placement(name, branch=branch).element
        assert bend.MagneticMultipoleP.Kn0 == pytest.approx(bend.BendP.angle_ref / bend.length)
        assert not bend.BendP.Kn0_from_g_ref  # its supply at 0 A means no field
    stored = lattice.placement("septum", branch="ring").element.ApertureP
    assert (stored.x_max, stored.thickness, stored.location.value) == (0.02, 0.002, "BOTH_ENDS")
    injection = lattice.placement("iseptum", branch="inj").element.ApertureP
    extraction = lattice.placement("eseptum", branch="ext").element.ApertureP
    # The plate's outer face, 22 mm out, in the lines' coordinates (30 mm out): -8 mm.
    assert (injection.x_min, injection.location.value) == (pytest.approx(-0.008), "EXIT_END")
    assert (extraction.x_min, extraction.location.value) == (pytest.approx(-0.008), "ENTRANCE_END")


def test_corrections_and_additions_go_onto_the_definitions(machine):
    lattice = assemble(machine).lattice
    start = lattice.layout("ring").placements[0].element.ReferenceP
    mass = SPECIES["electron"].mass
    assert start.pc_ref == pytest.approx(math.sqrt(2.0e9**2 - mass**2))  # 2 GeV total in place of 1
    cavity = lattice.placement("cav", branch="ring").element
    assert (cavity.RFP.voltage, cavity.RFP.phase) == (3.0e5, pytest.approx(math.pi))
    assert cavity.MetaP.description == "above transition"
    quads = [p for p in lattice.layout("ring").placements if p.kind.value == "Quadrupole"]
    assert {
        p.name: p.element.BoreP.radius if p.element.BoreP else None for p in quads if p.name == "qinj"
    } == {
        "qinj": None  # ring.q[fd] matches qf and qd only
    }
    assert {p.element.BoreP.radius for p in quads if p.name != "qinj"} == {0.03}


def in_place(folder, *changes):
    """The toy imported with ``in_place`` changes."""
    lines = "".join(f"  - {c}\n" for c in changes).replace("{", "{{").replace("}", "}}")
    return assemble(toy(folder, RECIPE.replace("devices:\n", f"in_place:\n{lines}devices:\n"))).lattice


def test_magnets_take_another_length_or_go_with_nothing_else_moved(tmp_path, machine):
    def middles(lattice, branch):
        return {
            p.name: (p.s_enter + p.s_exit) / 2
            for p in lattice.layout(branch).placements
            if p.kind.value != "Drift"
        }

    design = assemble(machine).lattice
    ours = in_place(tmp_path / "a", "{elements: inj.q1, remove: true}", '{elements: "*.q?", length: 0.4}')
    # In order: q1 is gone when the pattern is looked at; every other quadrupole of one letter and a
    # digit or a letter has the new length, wherever it is placed.
    assert "inj.q1" not in {e.name for e in ours.elements}
    lengths = {p.name: p.length for b in ("inj", "ring", "ext") for p in ours.layout(b).placements}
    assert (lengths["q2"], lengths["q3"], lengths["qf_1"], lengths["qd_4"]) == (0.4, 0.4, 0.4, 0.4)
    assert lengths["qinj"] == 0.5
    for branch in ("inj", "ring", "ext"):
        before, after = middles(design, branch), middles(ours, branch)
        assert set(before) - set(after) == ({"q1"} if branch == "inj" else set())
        assert after == pytest.approx({name: before[name] for name in after}, abs=1e-12)
        assert ours.layout(branch).length == pytest.approx(design.layout(branch).length, abs=1e-12)


def test_a_drift_placed_twice_changes_only_beside_the_magnet():
    from eicvibe.domain.lattice import BranchKind, LatticeBuilder
    from eicvibe.importers.machine import fit_in_place
    from eicvibe.store.recipe import InPlace

    builder = LatticeBuilder("line")
    builder.define("a.gap", "Drift", length=0.2, tags=("PIPE",), ApertureP={"x_max": 0.02})
    builder.define("a.k1", "Kicker", length=0.3)
    builder.define("a.k2", "Kicker", length=0.3)
    builder.define("a.q", "Quadrupole", length=0.3)
    builder.add_branch("a", BranchKind.LINAC)
    for element, name in (
        ("a.gap", "gap_1"), ("a.k1", "k1"), ("a.gap", "gap_2"), ("a.k2", "k2"), ("a.gap", "gap_3"),
        ("a.q", "q"), ("a.gap", "gap_4"),
    ):  # fmt: skip
        builder.append("a", element, name=name)
    fit_in_place(builder, InPlace(elements="a.k?", length=0.36))
    lattice = builder.build()
    line = {p.name: p for p in lattice.layout("a").placements}
    # Between the two magnets the drift gives twice; the one beside neither keeps the shared definition.
    assert [round(line[f"gap_{k}"].length, 12) for k in (1, 2, 3, 4)] == [0.17, 0.14, 0.17, 0.2]
    assert [line[f"gap_{k}"].definition.name for k in (1, 2, 3, 4)] == [
        "a.gap_1", "a.gap_2", "a.gap_3", "a.gap",
    ]  # fmt: skip
    assert line["gap_2"].element.ApertureP.x_max == 0.02 and line["gap_2"].tags == {"PIPE"}
    assert line["q"].s_enter == pytest.approx(1.2) and lattice.layout("a").length == pytest.approx(1.7)
    with pytest.raises(ValueError, match=r"a\.q: no room: a/gap_3 is 180 mm short"):
        fit_in_place(builder, InPlace(elements="a.q", length=1.0))


def test_a_change_in_place_that_cannot_be_made_says_why(tmp_path):
    with pytest.raises(ValueError, match="in_place: inj.nothing matches no element"):
        in_place(tmp_path / "a", "{elements: inj.nothing, remove: true}")
    with pytest.raises(ValueError, match="ring/mk has no drift beside it"):  # right after QINJ
        in_place(tmp_path / "b", "{elements: ring.mk, length: 0.1}")
    for k, wrong in enumerate(("{elements: inj.q1}", "{elements: inj.q1, length: 0.2, remove: true}")):
        with pytest.raises(FileError, match="in_place gives a length, or remove: true"):
            in_place(tmp_path / f"c{k}", wrong)


def test_the_floor_can_stay_with_a_ring_and_place_the_first_branch_back_from_it(tmp_path):
    from eicvibe.geometry.floor import floor_geometry

    def starts(lattice):
        geometry = floor_geometry(lattice)
        return {
            name: geometry.branches[lattice.layout(name).id].frames[0].entrance for name in ("inj", "ring")
        }

    by_line = assemble(toy(tmp_path / "a")).lattice
    by_ring = assemble(toy(tmp_path / "b", RECIPE.replace("branches:\n", "floor: ring\nbranches:\n"))).lattice
    assert by_ring.branch(by_ring.root_branch).name == "inj"  # still the default branch
    line, ring = starts(by_line), starts(by_ring)
    assert line["inj"].r == (0.0, 0.0, 0.0)  # by default the line starts where its file puts it
    assert ring["ring"].r == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)  # the ring stays at its own
    assert ring["ring"].angles == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)
    # The line starts where it must to land on the ring: the same place relative to it as by default.
    relative = line["ring"].inverse().compose(line["inj"])
    floor = by_ring.layout("inj").placements[0].element.FloorP
    assert (floor.x, floor.y, floor.z) == pytest.approx(relative.r, abs=1e-8)
    assert (floor.theta, floor.phi, floor.psi) == pytest.approx(relative.angles, abs=1e-11)
    with pytest.raises(ValueError, match="floor: no branch 'rings'"):
        assemble(toy(tmp_path / "c", RECIPE.replace("branches:\n", "floor: rings\nbranches:\n")))


def test_the_floor_can_be_a_survey_frame_tied_at_one_element(tmp_path):
    """``floor: {at: ...}`` moves the machine as one body so that the element's exit is where a survey
    has it; a line that changes before it then moves only its start."""
    from eicvibe.domain.lattice import LatticeBuilder
    from eicvibe.geometry.floor import floor_geometry
    from eicvibe.importers.machine import on_floor

    def frames(lattice):
        geometry = floor_geometry(lattice)
        placed = lattice.placement("mon", branch="ext")
        starts = {n: geometry.branches[lattice.layout(n).id].frames[0].entrance for n in ("inj", "ring")}
        return geometry.branches[placed.branch_id].frames[placed.index].exit, starts

    tie = "floor:\n  at: ext.mon\n  x: 12.5\n  z: -3.25\n  theta: 0.7\nbranches:\n"  # recipes are formatted
    folder = toy(tmp_path / "a", RECIPE.replace("branches:\n", tie))
    tied = assemble(folder).lattice
    mon, starts = frames(tied)
    assert mon.r == pytest.approx((12.5, 0.0, -3.25), abs=1e-8)
    assert mon.angles == pytest.approx((0.7, 0.0, 0.0), abs=1e-11)
    # One body: the ring is where it was relative to the line's start, as by default.
    _, by_line = frames(assemble(toy(tmp_path / "b")).lattice)
    relative = by_line["inj"].inverse().compose(by_line["ring"])
    moved = starts["inj"].inverse().compose(starts["ring"])
    assert moved.r == pytest.approx(relative.r, abs=1e-8)
    assert moved.angles == pytest.approx(relative.angles, abs=1e-11)

    builder = LatticeBuilder.from_lattice(tied)
    drift = next(e for e in tied.elements if e.name == "inj.drift_0")
    builder.update_element(drift.name, length=drift.length + 0.25)
    longer = on_floor(builder.build(), recipe_of(folder))
    mon_after, after = frames(longer)
    assert mon_after.r == pytest.approx(mon.r, abs=1e-8)  # the tie stays, and the ring with it
    assert after["ring"].r == pytest.approx(starts["ring"].r, abs=1e-8)
    assert math.dist(after["inj"].r, starts["inj"].r) == pytest.approx(0.25, abs=1e-8)  # back along it

    refused = (("ring.qf", r"'ring.qf' is placed \d+ times, not once"), ("ext.mons", "is no element"))
    for at, message in refused:
        with pytest.raises(ValueError, match=message):
            assemble(toy(tmp_path / at, RECIPE.replace("branches:\n", tie.replace("ext.mon", at))))


def test_a_recipe_naming_nothing_says_so(tmp_path):
    machine = toy(tmp_path, RECIPE.replace("ring.q[fd]", "ring.qx"))
    with pytest.raises(ValueError, match="'ring.qx' matches no element"):
        assemble(machine)


def test_a_new_folder_then_an_import_again_shows_what_changed(machine):
    assembled = assemble(machine)
    recipe = recipe_of(machine)
    write_new_machine(machine, assembled, recipe)
    loaded = load_machine(machine)
    assert loaded.lattice == name_ids(assembled.lattice)
    assert loaded.source["importer"] == "eicvibe.importers.machine" and len(loaded.source["files"]) == 4
    assert check_machine(machine) == []
    # The files' paths are the folder's own, as the two may be cloned or copied elsewhere together.
    for entry in loaded.source["files"].values():
        assert entry["path"].startswith("../designs/") and (machine / entry["path"]).is_file()
    assert update_machine(machine, assembled) == ()  # the design files have not changed
    ring = machine / "lattice" / "ring.yaml"
    text = ring.read_text()
    assert "ring.qf: {kind: Quadrupole, length: 0.5, MagneticMultipoleP: {Kn1: 0.4}" in text
    ring.write_text(text.replace("MagneticMultipoleP: {Kn1: 0.4}", "MagneticMultipoleP: {Kn1: 0.41}", 1))
    changes = update_machine(machine, assembled)
    assert [(c.entity, c.field) for c in changes] == [("element", "MagneticMultipoleP.Kn1")]
    power = (machine / "devices" / "power.yaml").read_text()
    update_machine(machine, assembled, write=True)  # the design files win
    assert load_machine(machine).lattice == name_ids(assembled.lattice)
    assert (machine / "devices" / "power.yaml").read_text() == power  # devices are not touched
    assert (machine / "import.yaml").read_text() == RECIPE.format(designs="../designs")  # nor the recipe


def contents(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_a_first_import_that_fails_leaves_no_machine_and_can_be_run_again(machine, monkeypatch):
    """Its beams and ramps come last: a folder left without them was taken for a whole one."""
    from eicvibe.importers import machine as importing
    from eicvibe.store import is_machine

    before = contents(machine)
    assembled = assemble(machine)

    def broken(*_):
        raise ValueError("the ramp's workbook has no such sheet")

    with monkeypatch.context() as patched:
        patched.setattr(importing, "ramps", broken)
        with pytest.raises(ValueError, match="no such sheet"):
            write_new_machine(machine, assembled)
    assert contents(machine) == before and not is_machine(machine)
    written = write_new_machine(machine, assembled)
    assert all(p.is_file() and p.is_relative_to(machine) for p in written) and check_machine(machine) == []
    assert (machine / "measurements").is_dir()  # reserved, though empty


def test_an_import_that_would_leave_a_supply_without_its_magnet_is_refused(machine, capsys):
    """The design drops a quadrupole the power file has a supply for: nothing is written until the
    device files are made for it, where the folder was left half replaced and did not load."""
    from eicvibe.store.cli import main

    write_new_machine(machine, assemble(machine))
    design = machine.parent / "designs" / "madx" / "inj.madx"
    text = design.read_text()
    design.write_text(text.replace("  Q1, AT=1.15; Q2, AT=2.15;", "  Q1, AT=1.15;"))
    before = contents(machine)
    assert main(["import", str(machine), "--write"]) == 1
    said = capsys.readouterr().err
    assert "nothing was written" in said and "devices/power.yaml: " in said and "'inj/q2'" in said
    assert contents(machine) == before and check_machine(machine) == []
    power = machine / "devices" / "power.yaml"
    lines = power.read_text().splitlines(keepends=True)
    kept = [line for line in lines if not line.strip().startswith("inj/q2:")]
    assert len(kept) == len(lines) - 1
    power.write_text("".join(kept))
    assert main(["import", str(machine), "--write"]) == 0  # its supply taken out first
    assert not any(p.name == "q2" for p in load_machine(machine).lattice.layout("inj").placements)


def test_a_renumbered_line_is_imported_by_the_renames_given(machine, capsys):
    """The design adds a quadrupole between two and calls it q2, the old q2 q3: told so, the import keeps
    the old one's id, its supply and what people set there; by name, they would go to the new one."""
    from eicvibe.store.cli import main

    write_new_machine(machine, assemble(machine))
    before = {p.name: p.id for p in load_machine(machine).lattice.layout("inj").placements}
    power = machine / "devices" / "power.yaml"
    [line] = [text for text in power.read_text().splitlines() if text.strip().startswith("inj/q2:")]
    limits = line[line.index("limits:") : line.index("]") + 1]
    power.write_text(power.read_text().replace(line, line.replace(limits, "limits: [-7.0, 7.0]")))
    design = machine.parent / "designs" / "madx" / "inj.madx"
    text = design.read_text().replace("ISEPTUM:", "Q3: QUADRUPOLE, L=0.3, K1=-0.3;\nISEPTUM:", 1)
    text = text.replace("Q2: QUADRUPOLE, L=0.3, K1=-0.3;", "Q2: QUADRUPOLE, L=0.2, K1=0.1;")
    design.write_text(text.replace("Q2, AT=2.15;", "Q2, AT=1.65; Q3, AT=2.2;"))  # moved 5 cm, too

    whole = contents(machine)
    for wrong, said in (
        ("inj/q2", "takes branch/old=new"),
        ("inj/q9=q3", "the folder has no inj/q9"),
        ("inj/q2=q9", "the import has no inj/q9"),
        ("inj/q2=iseptum", "inj/q2 is a Quadrupole, inj/iseptum a Bend"),
    ):
        assert main(["import", str(machine), "--write", "--devices", "--renamed", wrong]) == 1
        assert said in capsys.readouterr().err and contents(machine) == whole

    main(["import", str(machine), "--write", "--devices", "--renamed", "inj/q2=q3"])
    after = {p.name: p.id for p in load_machine(machine).lattice.layout("inj").placements}
    assert after["q3"] == before["q2"] and after["q1"] == before["q1"]
    assert after["q2"] not in before.values()
    [now] = [text for text in power.read_text().splitlines() if text.strip().startswith("inj/q3:")]
    assert "limits: [-7.0, 7.0]" in now and "inj/q3" in now and "inj/q2" not in power.read_text()


def test_a_delivered_beam_may_be_carried_to_the_branchs_optics(machine, capsys):
    """The design starts the line with another beam than the one there is: the particles are carried to
    it (``optics: branch``), and ``--beams`` writes them again after a change."""
    import numpy as np

    from eicvibe.store.cli import main

    designs = machine.parent / "designs"
    rng = np.random.default_rng(1)
    columns = rng.standard_normal((500, 6)) * [1e-3, 0.2, 5e-4, 0.1, 1e-3, 2.0] + [0, 0, 0, 0, 0, 1000.0]
    np.savetxt(designs / "beam.dat", columns)
    (designs / "start.bmad").write_text("BEGINNING[BETA_A] = 2.0\nBEGINNING[BETA_B] = 9.0\n")
    recipe = (machine / "import.yaml").read_text()
    recipe = recipe.replace("end_at: mark.end}", "end_at: mark.end, initial: start.bmad}")
    beams = "beams:\n  inj: {parmela: beam.dat, charge: 1.0e-9}\n"
    (machine / "import.yaml").write_text(recipe + beams)
    write_new_machine(machine, assemble(machine))

    def beta():
        p = load_machine(machine).beams["inj"].particles
        x, px = (p[:, i] - p[:, i].mean() for i in (0, 1))
        return np.mean(x * x) / np.sqrt(np.mean(x * x) * np.mean(px * px) - np.mean(x * px) ** 2)

    assert beta() != pytest.approx(2.0, rel=0.1)
    assert "optics" not in load_machine(machine).beams["inj"].source
    kept = {k: v for k, v in contents(machine).items() if not k.startswith(("beams/", "import"))}
    (machine / "import.yaml").write_text(recipe + beams.replace("1.0e-9", "1.0e-9, optics: branch"))
    assert main(["import", str(machine), "--beams"]) == 0
    assert "wrote" in capsys.readouterr().out
    assert beta() == pytest.approx(2.0, rel=0.02)  # with the part that goes with delta
    assert "carried" in load_machine(machine).beams["inj"].source["optics"]
    assert {k: v for k, v in contents(machine).items() if not k.startswith(("beams/", "import"))} == kept


def test_new_monitors_become_bpms_unless_the_recipe_tags_them_as_other_instruments(machine):
    write_new_machine(machine, assemble(machine), recipe_of(machine))
    designs = machine.parent / "designs" / "madx"
    ext = (designs / "ext.madx").read_text()
    ext = ext.replace("MON: MONITOR;", "MON: MONITOR;\nMON2: MONITOR;\nCOL: MONITOR, L=0.2;")
    ext = ext.replace("MON, AT=3.0;", "MON, AT=3.0; MON2, AT=3.5; COL, AT=4.2;")
    (designs / "ext.madx").write_text(ext)
    recipe = (machine / "import.yaml").read_text()
    tagged = recipe.replace("elements:\n", "elements:\n  ext.col: {tags: [COLLIMATOR]}\n")
    (machine / "import.yaml").write_text(tagged)
    update_machine(machine, assemble(machine), write=True, devices=True)
    bpms = (machine / "devices" / "diagnostics.yaml").read_text()
    assert "ext/mon2" in bpms and "ext/col" not in bpms
    assert check_machine(machine) == []


def test_the_device_files_start_as_the_recipe_says(machine):
    assembled = assemble(machine)
    recipe = read_recipe(machine)
    registry = assemble_registry(assembled.lattice, describe(assembled, recipe))
    assert {d.name.split("-")[0] for d in registry.devices} == {"tij", "tr", "tex", "tdu"}
    # The ring's bends and quadrupoles in strings; the septum one magnet, its supply its lines' bends'.
    strings = {c.name: len(c.magnets) for c in registry.circuits if c.series}
    assert strings == {"ring.b": 8, "ring.qd": 4, "ring.qf+ring.qinj": 4}  # same length and strength
    [septum] = [d for d in registry.devices if d.name.startswith("tr-sptm")]
    setting = registry.channel(f"{septum.name}:sp")
    [magnet] = registry.circuit(setting.binding.circuit).magnets
    assert {assembled.lattice.placement(o).name for o in magnet.occurrences} == {"iseptum", "eseptum"}
    assert not [p for p in registry.naming_problems(repository(recipe)) if "area" in p]


def test_a_folder_without_a_recipe_or_with_a_wrong_one_says_so(tmp_path):
    with pytest.raises(FileError, match="no import recipe"):
        recipe_of(tmp_path)
    (tmp_path / "import.yaml").write_text("format: eicvibe-import 1\nname: x\nbranches: {a: {kind: ring}}\n")
    with pytest.raises(FileError, match=r"not an import recipe: branches\.a\.file: Field required"):
        read_recipe(tmp_path)
    (tmp_path / "import.yaml").write_text(
        "format: eicvibe-import 1\nname: x\nbranches: {a: {file: a.madx}}\n"
        "connections: [{fork: {from: a, to: b}, septum: {name: s, ring: a/x, injection: b/y, offset: 1}}]\n"
    )
    with pytest.raises(FileError, match="a connection is a fork or a septum"):
        read_recipe(tmp_path)


def test_the_folder_check_reads_the_recipe(machine):
    write_new_machine(machine, assemble(machine))
    recipe = machine / "import.yaml"
    text = recipe.read_text()
    recipe.write_text(text.replace("  dump: {file", "  dumped: {file"))
    assert check_machine(machine) == ["import: it makes branch dumped, which the lattice files do not have"]
    recipe.write_text(text.replace("format: eicvibe-import 1", "format: eicvibe-import 9"))
    [problem] = check_machine(machine)
    assert problem.startswith("import: ") and "not an import recipe: format" in problem


def with_mode(folder, line, names="q*"):
    """The toy imported with a mode ``hot`` from another file of its injection line."""
    recipe = RECIPE + (
        "modes:\n  hot:\n    description: The line at other strengths.\n    strengths:\n"
        f'      - {{{{branch: inj, names: "{names}", file: madx/hot.madx}}}}\n'
    )
    machine = toy(folder, recipe)
    (folder / "designs" / "madx" / "hot.madx").write_text(line)
    return machine


def test_an_operating_mode_comes_from_another_design_file_of_its_line(tmp_path, capsys):
    from eicvibe.importers.machine import mode_changes
    from eicvibe.store import mode_values
    from eicvibe.store.cli import main

    hot = INJ.replace("K1=0.3;", "K1=0.35;").replace("K1=-0.3;", "K1=-0.31;")
    machine = with_mode(tmp_path, hot)
    write_new_machine(machine, assemble(machine))
    lattice, k1 = load_machine(machine).lattice, "MagneticMultipoleP.Kn1"
    q1, q2 = (lattice.placement(n, branch="inj") for n in ("q1", "q2"))
    assert (q1.element.MagneticMultipoleP.Kn1, q2.element.MagneticMultipoleP.Kn1) == (0.3, -0.3)  # the design
    assert mode_values(machine, "hot", lattice) == {(q1.id, k1): 0.35, (q2.id, k1): -0.31}
    text = (machine / "settings" / "hot.yaml").read_text()
    assert text.startswith("# The line at other strengths.") and "../designs/madx/hot.madx" in text

    # The designers change it: an import says so, and writes it only when asked to.
    (tmp_path / "designs" / "madx" / "hot.madx").write_text(hot.replace("0.35", "0.36"))
    capsys.readouterr()
    assert main(["import", str(machine)]) == 0
    assert "mode hot: inj/q1 MagneticMultipoleP.Kn1: 0.35 -> 0.36" in capsys.readouterr().out
    assert mode_values(machine, "hot", lattice)[q1.id, k1] == 0.35
    assert main(["import", str(machine), "--modes"]) == 0
    assert mode_values(machine, "hot", lattice)[q1.id, k1] == 0.36
    assert mode_changes(machine, lattice, recipe_of(machine)) == []


@pytest.mark.parametrize(
    ("line", "names", "says"),
    [
        (INJ.replace("Q2", "Q9"), "q*", "inj has no q9"),
        (
            INJ.replace("Q1: QUADRUPOLE, L=0.3", "Q1: QUADRUPOLE, L=0.4"),
            "q*",
            "its q1 is a Quadrupole of 0.4 m",
        ),
        (INJ, "x*", "'x.' matches no magnet of it"),
    ],
)
def test_a_mode_from_another_lines_file_is_refused(tmp_path, line, names, says):
    from eicvibe.importers.machine import mode_settings

    machine = with_mode(tmp_path, line, names)
    with pytest.raises(ValueError, match=says):
        mode_settings(machine, assemble(machine).lattice)
