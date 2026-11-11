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
from tests.importers.toy_machine import RECIPE, toy  # noqa: E402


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
