"""The EIN imported by its machine folder's recipe (import.yaml, ADR 0020), against the EIN folder of the
virtual accelerator project (not in this repository)."""

import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cpymad.madx")

from eicvibe.domain.lattice import Lattice  # noqa: E402
from eicvibe.domain.machine import assemble_registry  # noqa: E402
from eicvibe.importers.machine import (  # noqa: E402
    assemble,
    describe,
    mode_changes,
    repository,
    update_machine,
    write_new_machine,
)
from eicvibe.store import (  # noqa: E402
    build_machine,
    check_machine,
    load_lattice,
    load_machine,
    mode_values,
    name_ids,
)
from eicvibe.store.machine import ROUTES_FILE, read_routes_file  # noqa: E402
from eicvibe.store.recipe import IMPORT_FILE, Recipe, read_recipe  # noqa: E402

FOLDER = Path(os.environ.get("EICVIBE_EIN_FOLDER", "/Users/haoyue/Research/EIC/virtual_accelerator/EIN"))
MACHINE = FOLDER / "machine"
pytestmark = pytest.mark.skipif(not (MACHINE / IMPORT_FILE).exists(), reason="EIN folder not found")


@pytest.fixture(scope="module")
def recipe() -> Recipe:
    return read_recipe(MACHINE)


@pytest.fixture(scope="module")
def ein():
    return assemble(MACHINE)


def septum(recipe: Recipe):
    [found] = [c.septum for c in recipe.connections if c.septum is not None]
    return found


def registry_of(ein, recipe: Recipe, **devices):
    """The registry the device files start with, by the recipe (with ``devices`` in place of its own)."""
    if devices:
        recipe = Recipe.model_validate(
            recipe.model_dump(by_alias=True) | {"devices": recipe.devices.model_dump() | devices}
        )
    return assemble_registry(ein.lattice, describe(ein, recipe))


def routes(lattice):
    return {r.name: r for r in read_routes_file(MACHINE / ROUTES_FILE, lattice)}


def fresh(tmp_path: Path, recipe_text: str | None = None, source: Path = MACHINE) -> Path:
    """An empty machine folder with ``source``'s recipe (its design files where they are) and routes."""
    folder = tmp_path / "machine"
    folder.mkdir(parents=True)
    text = recipe_text or (source / IMPORT_FILE).read_text()
    (folder / IMPORT_FILE).write_text(text.replace("designs: ..", f"designs: {FOLDER}", 1))
    (folder / ROUTES_FILE).write_text((source / ROUTES_FILE).read_text())
    return folder


def connections(lattice):
    return {
        (lattice.branch(e.from_branch).name, lattice.branch(e.to_branch).name): (
            e.to_occurrence and lattice.placement(e.to_occurrence).name,
            e.to_side.value,
        )
        for e in lattice.forks
    }


def test_branches_and_connections(ein):
    lattice = ein.lattice
    kinds = {b.name: b.kind.value for b in lattice.branches}
    assert kinds == {
        "prj": "linac",
        "prj_gun": "linac",
        "prj_spin": "linac",
        "ltr": "linac",
        "itl": "linac",
        "bar": "periodic",
        "etl": "linac",
        "rcs": "periodic",
        "rte": "linac",
    }
    assert lattice.branch(lattice.root_branch).name == "ltr"
    assert connections(lattice) == {
        ("prj", "ltr"): (None, "entrance"),  # the preinjector ends where the LTR starts
        ("prj", "prj_gun"): ("pre-d144", "entrance"),  # the gun dipole, reversed
        ("prj", "prj_spin"): ("pre-spk856", "entrance"),  # the spin kicker, pulsed
        ("ltr", "itl"): (None, "entrance"),
        ("itl", "bar"): ("septum", "exit"),
        ("bar", "etl"): ("extraction_offset", "entrance"),  # the patch the ETL starts with
        ("etl", "ltr"): ("ltr_mark_p2", "exit"),
        ("ltr", "rcs"): ("mar_sep_2", "exit"),  # the marker after MQA_US, the injection septum
        ("rcs", "rte"): (None, "entrance"),
    }
    shared = {c.name: c for c in lattice.shared_components}
    roles = {t.role: lattice.placement(t.occurrence).name for t in shared["bar_septum"].traversals}
    assert roles == {"injection": "iseptum", "circulation": "septum", "extraction": "eseptum"}
    assert {c: len(shared[c].traversals) for c in ("prj_gun_dipole", "prj_spin_kicker")} == {
        "prj_gun_dipole": 2,
        "prj_spin_kicker": 2,
    }
    assert lattice.diagnose() == ()


def test_the_40_cell_rcs_is_the_default_at_injection(ein):
    rcs = ein.lattice.layout("rcs")
    assert rcs.length == pytest.approx(1509.153069, abs=1e-6)  # RCS9GeV40CellV3, h = 2976
    assert rcs.placements[0].element.ReferenceP.pc_ref == pytest.approx(0.75e9, rel=1e-6)  # the file's
    voltages = [p.element.RFP.voltage for p in rcs.placements if p.kind.value == "RFCavity"]
    assert voltages == pytest.approx([1.69758e6 / 2] * 2)  # the RF program's at t = 0, over its two
    extraction = next(e for e in ein.lattice.forks if ein.lattice.branch(e.to_branch).name == "rte")
    assert extraction.s_from == pytest.approx(845.4694, abs=1e-4)  # the marker after ES_PIP03


def test_the_rcs_files_voltage_can_be_kept_and_rcsv5s1_can_replace_it(tmp_path):
    """The recipe, edited: the RCS file's own voltage at another energy, and the earlier route notebook's
    RCS (RCSV5S1)."""
    text = (MACHINE / IMPORT_FILE).read_text()
    kept = fresh(tmp_path / "kept", text.replace("    rf_voltage: 1.69758e6\n", "    energy: 9.0e9\n"))
    rcs = assemble(kept).lattice.layout("rcs")
    assert rcs.placements[0].element.ReferenceP.pc_ref == pytest.approx(9e9, rel=1e-8)
    voltages = [p.element.RFP.voltage for p in rcs.placements if p.kind.value == "RFCavity"]
    assert voltages == pytest.approx([1.12e6, 1.12e6])  # the file's placeholder
    other = text.replace("einlattices/RCS9GeV/RCS9GeV40CellV3.madx", "einlattices/RCS/RCSV5S1.madx")
    lattice = assemble(fresh(tmp_path / "v5s1", other)).lattice
    injection = next(e for e in lattice.forks if lattice.branch(e.to_branch).name == "rcs")
    assert injection.s_to == pytest.approx(2.518)  # the marker after MQA_US, spelled MAR_SEP in this file
    assert lattice.layout("rcs").length == pytest.approx(1507.014835, abs=1e-6)


def test_the_ltr_ends_at_the_injection_patch_and_the_rtes_repeat_of_the_rcs_is_cut(ein):
    ltr, rte = ein.lattice.layout("ltr"), ein.lattice.layout("rte")
    assert [p.name for p in ltr.placements[-3:]] == ["ltr_pat01__t", "ltr_pat01__y", "fork_ltr_to_rcs"]
    assert ltr.length == pytest.approx(63.684014, abs=1e-6)
    assert "mar_sep" not in {p.name for p in rte.placements}
    assert rte.placements[1].name.startswith("el_pat__t")


def test_the_rte_runs_from_the_extraction_septa_to_the_esrs_injection_and_has_14_bpms(ein, recipe):
    # The RTE's 261218 release, at 9 GeV, cut where it leaves the RCS's straight and where it lands on
    # the ESR's orbit past the ESR's injection septa.
    rte = ein.lattice.layout("rte")
    names = [p.name for p in rte.placements]
    assert names[-2:] == ["esr_pat_inj__t", "esr_pat_inj__y"]
    # Tao has 157.673479 m from MAR_SEP to ESR_PAT_INJ, with its patches 9.84e-5 m long (ours have none).
    assert rte.length == pytest.approx(157.673381, abs=1e-6)
    assert rte.placements[0].element.ReferenceP.pc_ref == pytest.approx(9e9)
    # Its file's monitors: 14 BPMs (BPM15 is lost in it), current monitors, flags and collimators.
    instruments = {p.name: set(p.element.tags) for p in rte.placements if p.kind.value == "Instrument"}
    assert len(instruments) == 14 + 2 + 8 + 5
    placed = [ein.lattice.placement(b.occurrence) for b in describe(ein, recipe).bpms]
    assert [p.name for p in placed if p.branch_id == rte.id] == [f"bpm{i:02d}" for i in range(1, 15)]
    assert instruments["coll01e"] == {"COLLIMATOR"} and instruments["cur02"] == {"CURRENT_MONITOR"}
    assert instruments["flag08"] == {"SCREEN"}
    # Its 0.71 m quadrupoles, its 27 MIT Bates quadrupoles and its dipoles and septa.
    kinds = [(p.kind.value, round(p.length, 3)) for p in rte.placements]
    assert kinds.count(("Quadrupole", 0.71)) == 17 and kinds.count(("Quadrupole", 0.3)) == 27
    assert [p.name for p in rte.placements if p.kind.value == "Bend"] == [
        "el_sep01",
        "el_sep02",
        "rte_dip01",
        "rte_dip02",
        "rte_dip03",
        "esr_il_sep01",
        "esr_il_sep02",
    ]


def test_ltr_starts_with_its_designs_beam_and_the_delivered_one_is_carried_to_it(ein):
    """The LTR of einlattices' branch LTR starts from other optics than any beam of the preinjector's in
    the repository: the folder's beam, rr6's, is carried to them (the recipe's ``optics: branch``)."""
    from eicvibe.geometry import floor_geometry

    start = ein.lattice.layout("ltr").placements[0].element
    twiss = start.TwissP
    assert (twiss.beta_a, twiss.alpha_a, twiss.beta_b, twiss.alpha_b) == (1.97, 0.38, 8.93, -1.47)
    assert (twiss.eta_x, twiss.etap_x) == (0.0165, -0.011)
    beam = load_machine(MACHINE).beams["ltr"]
    p = beam.particles - beam.particles.mean(axis=0)
    p[:, :4] -= np.outer(p[:, 5], p[:, 5] @ p[:, :4] / (p[:, 5] @ p[:, 5]))  # what goes with delta
    for i, beta, alpha, emittance in ((0, 1.97, 0.38, 4.939e-8), (2, 8.93, -1.47, 3.167e-8)):
        x, px = p[:, i], p[:, i + 1]
        area = math.sqrt(np.mean(x * x) * np.mean(px * px) - np.mean(x * px) ** 2)
        assert (np.mean(x * x) / area, -np.mean(x * px) / area) == pytest.approx((beta, alpha), rel=1e-6)
        assert area == pytest.approx(emittance, rel=1e-3)  # PARMELA's
    assert len(p) == 19998 and "carried" in beam.source["optics"]
    # Its heading in the RCS's frame (the floor's is the RTE survey's): 9 degrees, by its Penner bends.
    geometry = floor_geometry(ein.lattice)
    rcs, ltr = (geometry.branches[ein.lattice.layout(n).id].frames[0].entrance for n in ("rcs", "ltr"))
    assert rcs.inverse().compose(ltr).angles[0] == pytest.approx(math.pi / 20, abs=1e-12)
    assert start.ReferenceP.species_ref == "electron"


def test_the_ltr_keeps_its_names_its_instruments_and_its_injection_angle(ein, recipe):
    # Converted from Bmad with its writer's losses corrected (eicvibe.importers.bmad).
    ltr = ein.lattice.layout("ltr").placements
    kinds = {p.name: p.kind.value for p in ltr}
    assert kinds["ltr_qua01"] == "Quadrupole" and kinds["ltr_cor12"] == "Kicker"
    # Its instruments: 17 BPMs, six screens and three beam current monitors, which are no BPMs.
    instruments = {p.name: set(p.element.tags) for p in ltr if p.kind.value == "Instrument"}
    assert {n for n, tags in instruments.items() if not tags} == {f"ltr_bpm{i:02d}" for i in range(1, 18)}
    assert {n for n, tags in instruments.items() if tags == {"SCREEN"}} == {
        f"ltr_scr0{i}" for i in range(1, 7)
    }
    assert {n for n, tags in instruments.items() if tags == {"CURRENT_MONITOR"}} == {
        f"ltr_bcm0{i}" for i in range(1, 4)
    }
    ltr_id = ein.lattice.layout("ltr").id
    bpms = [ein.lattice.placement(b.occurrence) for b in describe(ein, recipe).bpms]
    assert [p.name for p in bpms if p.branch_id == ltr_id] == [f"ltr_bpm{i:02d}" for i in range(1, 18)]
    # Its 14 correctors, in beam order by number: the RCS's type (in_place) but for the short ltr_cor13,
    # each with its middle where Tao has the file's (0.30436 m, by their exits).
    correctors = {p.name: p for p in ltr if p.kind.value == "Kicker"}
    assert list(correctors) == [f"ltr_cor{i:02d}" for i in range(1, 15)]
    assert {n: p.length for n, p in correctors.items() if p.length != 0.308} == {"ltr_cor13": 0.11}
    for name, tao in (("ltr_cor09", 50.84996), ("ltr_cor14", 60.520287)):
        assert correctors[name].s_exit - 0.154 == pytest.approx(tao - 0.30436 / 2, abs=1e-6)
    # Nothing else moved: ltr_bpm15 and ltr_qua14 have the file's 22.2 cm between them.
    at = {p.name: p for p in ltr}
    assert at["ltr_qua14"].s_enter - at["ltr_bpm15"].s_exit == pytest.approx(0.222, abs=1e-9)
    assert not [p.name for p in ltr if "_l10" in p.name]  # no names of Bmad's superposition slaves
    # A particle launched on the LTR's axis meets the RCS where Bmad's design has it: 36.4 mm inside,
    # heading out at 4.94 mrad, for the injection kicker to put on the axis.
    xsuite = pytest.importorskip("eicvibe.engines.xsuite")
    from eicvibe.engines.contracts import Options

    final = (
        xsuite.XsuiteEngine().open(ein.lattice, "ltr").track_beam(np.zeros((1, 6)), 1, (), Options()).final
    )
    assert final[0, :2] == pytest.approx(
        [-3.638044355e-2, 4.937998964e-3], abs=1e-9
    )  # Tao's, on LTR_full_40.bmad


def test_the_ltrs_design_has_the_optics_tao_gives_it(ein):
    """The design as its file has it, not matched: at P1 and P2 and where it lands (Tao's values)."""
    pytest.importorskip("xtrack")
    from eicvibe.engines import engine, route_optics

    direct = next(r for r in routes(ein.lattice).values() if r.name == "direct")
    optics = route_optics(engine("xsuite"), ein.lattice, direct)
    for name, *tao in (
        ("ltr_mark_p1", 28.4, 2.1377, 28.4, 2.1377, 0.02315206212, 0.001162570143),
        ("ltr_mark_p2", 28.39956716, -2.137680145, 28.39956716, -2.137680145, 0.04849609124, 0.001162570143),
        ("ltr_pat01__y", 22.57276147, 2.910360187, 6.621218933, -1.163618681, 0.03507953168, 0.002958983422),
    ):
        at = optics.at(ein.lattice.placement(name, branch="ltr").id)
        ours = [getattr(at, q) for q in ("beta_x", "alpha_x", "beta_y", "alpha_y", "eta_x", "etap_x")]
        assert ours == pytest.approx(tao, rel=1e-4, abs=1e-5), name


def test_registry_covers_every_branch_and_the_septum_once(ein, recipe):
    lattice = ein.lattice
    registry = registry_of(ein, recipe)
    assert registry.check_against(lattice) == []
    assert {d.name.split("-")[0] for d in registry.devices} == set(recipe.devices.areas.values())
    traversals = {t.occurrence for t in lattice.shared_components[0].traversals}
    [septum] = [d for d in registry.devices if set(d.occurrences) & traversals]
    assert septum.name == "bar-sptm18-ps" and set(septum.occurrences) == traversals
    # One pulsed supply: the field of the injection and extraction bends, never the stored beam's kicker.
    setting = registry.channel("bar-sptm18-ps:sp")
    [magnet] = registry.circuit(setting.binding.circuit).magnets  # one magnet, one transfer function
    assert {lattice.placement(t).name for t in magnet.occurrences} == {"iseptum", "eseptum"}
    for name, branch in (("iseptum", "itl"), ("eseptum", "etl")):
        bend = lattice.placement(name, branch=branch).element
        assert bend.MagneticMultipoleP.Kn0 == pytest.approx(bend.BendP.angle_ref / bend.length)
        assert not bend.BendP.Kn0_from_g_ref  # so that 0 A means no field
    assert lattice.placement("septum", branch="bar").kind.value == "Kicker"


def test_every_ein_element_has_an_eic_name(ein, recipe):
    lattice = ein.lattice
    registry = registry_of(ein, recipe)
    unnamed = {
        p.kind.value
        for b in lattice.branches
        for p in lattice.layout(b.id).placements
        if not registry.slot_of(p.id)
    }
    assert unnamed == {"BeginningEle", "Fork", "Patch"}  # bookkeeping only
    names = {
        p.name: registry.slot_of(p.id).name
        for p in lattice.layout("ltr").placements
        if registry.slot_of(p.id)
    }
    assert names["ltr_qua05"] == "ltr-q7:1" and names["ltr_qua06"] == "ltr-q7:2"  # one metre, two quads
    assert names["ltr_qua01"] == "ltr-q1" and names["ltr_qua08"] == "ltr-q37:2"
    assert names["ltr_bpm01"] == "ltr-b1" and names["ltr_bpm06"] == "ltr-b18:1"  # one metre with a screen
    assert registry.slot_of(lattice.placement("iseptum", branch="itl").id).name == "bar-sptm18"  # one magnet
    assert not [p for p in registry.naming_problems(repository(recipe)) if "signal" not in p]


def test_temporary_names_can_change_without_changing_devices(ein, recipe):
    temporary = registry_of(ein, recipe)
    areas = recipe.devices.areas | {"rcs": "rcb", "bar": "ba"}
    renamed = registry_of(ein, recipe, areas=areas)
    assert [d.id for d in renamed.devices] == [d.id for d in temporary.devices]
    assert {d.name.split("-")[0] for d in renamed.devices} == {"pre", "ltr", "itl", "ba", "etl", "rcb", "rte"}
    edited = Recipe.model_validate(
        recipe.model_dump(by_alias=True) | {"devices": recipe.devices.model_dump() | {"areas": areas}}
    )
    problems = renamed.naming_problems(repository(edited))
    assert problems and all("area" not in p for p in problems)  # only signal tokens awaiting approval remain


def test_a_new_machine_folder_holds_the_lattice_devices_and_beams(ein, recipe, tmp_path):
    folder = fresh(tmp_path)
    write_new_machine(folder, ein)
    machine = load_machine(folder)
    assert machine.lattice == name_ids(ein.lattice)  # definitions and branches go by name in the files
    registry = registry_of(ein, recipe)
    supplies = [(d.id, d.name) for d in registry.devices if d.type.value == "power_supply"]
    assert [(d.id, d.name) for d in machine.registry.devices if d.type.value == "power_supply"] == supplies
    assert [d.name for d in machine.registry.devices] == [d.name for d in registry.devices]
    assert [c.name for c in machine.registry.channels] == [c.name for c in registry.channels]
    ltr = (folder / "lattice" / "ltr.yaml").read_text()
    assert "{name: ltr_qua01, eic: ltr-q1, element: ltr.ltr_qua01, id: occ_" in ltr
    assert machine.source["madx"].startswith("MAD-X") and len(machine.source["files"]) == 11  # 4: preinjector
    assert list(machine.beams) == ["ltr"] and machine.beams["ltr"].charge == 1.7e-9  # what it delivers
    assert [f.name for f in (folder / "settings").iterdir()] == ["bar.yaml"]  # the LTR's setting for the BAR
    assert {r.name: len(r.stored) for r in machine.routes} == {"direct": 0, "bar": 1}  # people's routes.yaml
    assert list(machine.ramps) == ["rcs"]  # the RCS's, from its parameter database
    assert check_machine(folder) == []
    paths = build_machine(folder)
    assert Lattice.from_json(paths["lattice"].read_text()) == name_ids(ein.lattice)
    assert json.loads(paths["manifest"].read_text())["lattice_digest"] == name_ids(ein.lattice).digest


def test_importing_again_keeps_identities_and_shows_what_changed(ein, tmp_path):
    folder = fresh(tmp_path)
    write_new_machine(folder, ein)
    assert update_machine(folder, ein) == ()  # the design files have not changed
    ltr = folder / "lattice" / "ltr.yaml"
    text = ltr.read_text()
    old = "ltr.ltr_qua01: {kind: Quadrupole, length: 0.3, MagneticMultipoleP: {Kn1: "
    assert old in text
    edited = re.sub(re.escape(old) + r"[-+0-9.e]+", old + "1.5", text, count=1)
    ltr.write_text(edited)  # someone edited a strength in the lattice files
    changes = update_machine(folder, ein)
    assert [(c.entity, c.field) for c in changes] == [("element", "MagneticMultipoleP.Kn1")]
    power = (folder / "devices" / "power.yaml").read_text()
    update_machine(folder, ein, write=True)  # the design files win
    assert load_machine(folder).lattice == name_ids(ein.lattice)
    assert "eic: ltr-q1," in ltr.read_text()  # the import writes the EIC names too
    assert (folder / "devices" / "power.yaml").read_text() == power  # devices are not touched


def test_assembly_is_reproducible(ein):
    assert assemble(MACHINE).lattice.digest == ein.lattice.digest


def test_the_machine_folder_is_what_its_recipe_makes(ein, recipe):
    """An import finds nothing to change in the folder's lattice files, nor in the BAR mode's settings."""
    assert update_machine(MACHINE, ein) == ()
    assert mode_changes(MACHINE, load_lattice(MACHINE), recipe) == []


def test_strengths_and_lengths_are_the_designers(ein, recipe, tmp_path):
    """No strength, no drift and no total length of the lines is ours (the user, 2026-12-22): the folder's are
    those of the design files read as they are, but for the LTR's 13 correctors of the RCS's type, 3.6 mm
    longer about their middles. The BAR mode's are LTR_P1.bmad's own, its overrides at its end."""
    from eicvibe.importers.madx import import_madx

    lattice = load_lattice(MACHINE)
    for branch in ("ltr", "itl", "etl"):
        source = FOLDER / recipe.branches[branch].file
        design = import_madx(source, name=branch, workdir=tmp_path).lattice
        design = design.layout(design.branches[0].id)
        ours = lattice.layout(branch)
        assert ours.length == pytest.approx(design.length, abs=1e-9)
        theirs = {p.name: p for p in design.placements}
        both = [(p, theirs[p.name]) for p in ours.placements if p.name in theirs]  # not our forks and patches
        quads = [pair for pair in both if pair[0].kind.value == "Quadrupole"]
        assert len(quads) == {"ltr": 15, "itl": 6, "etl": 6}[branch]
        for quad, given in quads:
            assert quad.element.MagneticMultipoleP == given.element.MagneticMultipoleP
            assert quad.s_exit == pytest.approx(given.s_exit, abs=1e-9)
        changed = {p.name: abs(p.length - given.length) for p, given in both if p.length != given.length}
        assert len([n for n in changed if n.startswith("ltr_cor")]) == (13 if branch == "ltr" else 0)
        assert all(by < 3.7e-3 for by in changed.values())
    length = {e.name: e.length for e in lattice.elements}
    assert (length["ltr.dr001a"], length["prj.pre-dt7647"]) == (0.10523, pytest.approx(0.3430047))

    text = (FOLDER / recipe.modes["bar"].strengths[0].bmad).read_text()
    given = {f"ltr_qua{n}": float(k) for n, k in re.findall(r"(?m)^\s*LTR_QUA(\d+)\[K1\] = *(\S+)", text)}
    bar = mode_values(MACHINE, "bar", lattice)
    assert {lattice.placement(o).name: k for (o, _), k in bar.items()} == pytest.approx(given, rel=1e-14)
    assert sorted(given) == [f"ltr_qua{i:02d}" for i in range(1, 7)]
    # Each supply gives both settings: a quadrupole keeps its polarity from one to the other.
    assert all(k * lattice.placement(o).element.MagneticMultipoleP.Kn1 > 0 for (o, _), k in bar.items())


def test_the_line_starts_where_its_designers_lengths_put_it(ein):
    """The LTR's start, from the RCS, and the cathode: 7 mm further back along the linac than in survey
    2052M1006 (EIN/studies/ltr_drift_9d6d948), by the designers' lengths alone."""
    from eicvibe.geometry import floor_geometry

    lattice = load_lattice(MACHINE)
    geometry = floor_geometry(lattice)
    rcs, ltr = (geometry.branches[lattice.layout(n).id].frames[0].entrance for n in ("rcs", "ltr"))
    start = rcs.inverse().compose(ltr)  # in the RCS's frame (the floor's is the RTE survey's)
    assert (start.r[0], start.r[2]) == pytest.approx((-9.287095, -60.444198), abs=1e-6)
    # The one supply its design exceeds, and the RCS's cavities, whose range in devices/rf.yaml is twice
    # their injection voltage: a placeholder its 9 GeV ramp goes beyond. None of the BAR mode's.
    problems = [p.split(":")[1].strip() for p in check_machine(MACHINE)]
    assert problems == ["prj/pre-q1166", "ramp rcs", "ramp rcs"]


def test_the_floor_plan_closes_through_the_one_septum(ein, recipe):
    from eicvibe.geometry import floor_geometry

    lattice = ein.lattice
    geometry = floor_geometry(lattice)
    assert all(b.placed_by or b.branch == lattice.root_branch for b in geometry.branches.values())
    [closure] = geometry.closures  # the loop LTR -> ITL -> BAR -> ETL -> LTR
    assert closure.position_error < 1e-9 and closure.angle_error < 1e-9

    # The floor is the RTE designers' 80-cell survey's (the recipe's floor): the RTE ends at the ESR's
    # injection where it has it, along the ESR's injection straight, and starts at our RCS's septum where
    # it has its MAR_SEP (Tao, 5 decimals): the RCS goes where the RTE needs it.
    def exit_of(branch, test):
        [k] = [k for k, p in enumerate(lattice.layout(branch).placements) if test(p)]
        return geometry.branches[lattice.layout(branch).id].frames[k].exit

    end = exit_of("rte", lambda p: p.definition.name == "rte.esr_pat_inj__y")
    assert end.r == pytest.approx((-298.2332, 0.0, 507.85508), abs=1e-8)
    assert end.angles == pytest.approx((-2 * math.pi / 3, 0.0, 0.0), abs=1e-11)
    sep = exit_of("rcs", lambda p: p.definition.name == "rcs.mar_sep" and 840 < p.s_exit < 846)
    assert math.hypot(sep.r[0] + 178.61748, sep.r[2] - 610.28963) < 1e-5
    # Relative to the RCS, the LTR starts where it must to land on it, 13.9 cm aside of where the line
    # before (with its dogleg) started.
    rcs, ltr = (geometry.branches[lattice.layout(n).id].frames[0].entrance for n in ("rcs", "ltr"))
    start = rcs.inverse().compose(ltr)
    assert (start.r[0], start.r[2], start.angles[0]) == pytest.approx(
        (-9.287095, -60.444198, math.pi / 20), abs=1e-6
    )

    def frames(name, branch):
        placed = lattice.placement(name, branch=branch)
        return geometry.branches[placed.branch_id].frames[placed.index]

    # One rectangular magnet: a bend for the injected and extracted beams, a pulsed-off kicker for the
    # stored beam. The injected beam leaves its exit face 36.235 mm outside the stored orbit, 1.75 mrad
    # (its e2) toward it; the extracted beam enters the entrance face as the injection's mirror.
    injection, circulation, extraction = (
        frames("iseptum", "itl"),
        frames("septum", "bar"),
        frames("eseptum", "etl"),
    )
    leaving = circulation.exit.inverse().compose(injection.exit)
    entering = circulation.entrance.inverse().compose(extraction.entrance)
    offset = septum(recipe).offset
    assert leaving.r == pytest.approx((offset, 0.0, 0.0), abs=1e-12)
    assert leaving.angles == pytest.approx((-1.75e-3, 0.0, 0.0), abs=1e-15)
    assert entering.r == pytest.approx((offset, 0.0, 0.0), abs=1e-12)
    assert entering.angles == pytest.approx((1.75e-3, 0.0, 0.0), abs=1e-15)
    # P1 and P2, where the ITL leaves the LTR and the ETL returns, are 21.8 m apart (Lobach et al. 2026).
    ltr = geometry.branches[lattice.layout("ltr").id].frames
    p1, p2 = (ltr[lattice.placement(n, branch="ltr").index].exit.r for n in ("ltr_mark_p1", "ltr_mark_p2"))
    assert math.dist(p1, p2) == pytest.approx(21.8, abs=1e-3)


def test_the_septum_knife_is_one_plate_seen_from_each_beam(ein, recipe):
    """The stored beam is lost beyond the knife's inner face, 30 mm out; the injected and extracted
    beams inside its outer face, 2.4 mm further: one plate, at one place on the floor."""
    from eicvibe.geometry import floor_geometry

    lattice = ein.lattice
    geometry = floor_geometry(lattice)
    stored = lattice.placement("septum", branch="bar")
    knife = stored.element.ApertureP
    inner = septum(recipe).knife.inner
    assert (knife.shape.value, knife.x_max, knife.thickness) == ("RECTANGULAR", inner, 0.0024)
    assert knife.location.value == "BOTH_ENDS"
    for name, branch, side in (("iseptum", "itl", "exit"), ("eseptum", "etl", "entrance")):
        placed = lattice.placement(name, branch=branch)
        aperture = placed.element.ApertureP
        assert aperture.location.value == f"{side.upper()}_END" and aperture.x_max is None
        frame = getattr(geometry.branches[placed.branch_id].frames[placed.index], side)
        ring = getattr(geometry.branches[stored.branch_id].frames[stored.index], side)
        edge = ring.inverse().compose(frame.then((aperture.x_min, 0.0, 0.0)))  # in the stored beam's frame
        assert edge.r[0] == pytest.approx(inner + knife.thickness, abs=1e-8)
        assert placed.element.BoreP.gap == 0.022  # the APS PAR septum's gap


def test_the_bar_magnets_bores_follow_the_design(ein):
    lattice = ein.lattice
    q1 = [p for p in lattice.layout("bar").placements if p.element.name == "bar.q1"]
    septum = lattice.placement("septum", branch="bar")
    centre = septum.s_enter + septum.length / 2
    assert len(q1) == 2  # the two beside the septum, 1.85 m from its centre, re-machined
    assert [abs(p.s_enter + p.length / 2 - centre) for p in q1] == pytest.approx([1.85, 1.85], abs=0.01)
    assert {p.element.BoreP.radius for p in q1} == {0.05}
    others = [p for p in lattice.layout("bar").placements if p.kind.value == "Quadrupole" and p not in q1]
    assert {p.element.BoreP.radius for p in others} == {0.0324}  # MIT Bates, 64.8 mm
    lines = [p for b in ("itl", "etl") for p in lattice.layout(b).placements if p.kind.value == "Quadrupole"]
    assert len(lines) == 12 and {p.element.BoreP.good_field_radius for p in lines} == {0.014}
    assert lattice.placement("bd_1", branch="bar").element.BoreP.gap == 0.055


def test_the_bars_cavity_holds_a_beam_above_transition(ein):
    """The energy gain goes as sin(phase) (zero_phase BELOW_TRANSITION): the BAR is above transition, so
    its cavity sits at pi, the falling zero crossing; the design file's LAG 0 would hold no beam."""
    pytest.importorskip("xtrack")
    from eicvibe.engines import engine
    from eicvibe.engines.contracts import OpticsRequest, Options
    from eicvibe.virtual.ring import rf_warnings

    [cavity] = [p for p in ein.lattice.layout("bar").placements if p.kind.value == "RFCavity"]
    assert cavity.element.RFP.phase == math.pi and cavity.element.RFP.zero_phase == "BELOW_TRANSITION"
    session = engine("xsuite").open(ein.lattice, "bar", Options())
    compaction = session.optics(OpticsRequest(options=Options())).momentum_compaction
    assert rf_warnings(ein.lattice, "bar", compaction, {}) == []
    [unstable] = rf_warnings(ein.lattice, "bar", compaction, {(cavity.id, "RFP.phase"): 0.0})
    assert "unstable above transition" in unstable and "needs 180 degrees" in unstable


def test_a_beam_down_the_itl_lands_on_the_injected_trajectory(ein, recipe):
    """Through the ITL's patch, the design particle enters the BAR 36.235 mm out, 1.75 mrad in."""
    pytest.importorskip("xtrack")
    from eicvibe.engines import engine
    from eicvibe.engines.contracts import Options

    session = engine("xsuite").open(ein.lattice, "itl", Options())
    final = np.asarray(session.track_beam(np.zeros((1, 6)), 1, (), Options()).final)[0]
    assert final[:4] == pytest.approx([septum(recipe).offset, -1.75e-3, 0.0, 0.0], abs=1e-9)


def test_the_bars_pulses_make_the_papers_bumps(ein):
    """ADR 0019: the folder's pulses, solved again to their aims on the import, are the folder's. The
    injection bump closes with the stored orbit 13.5 mm inside the injected beam where it leaves the
    septum; the extraction, BIUFB3 a turn early, takes the bunch's centre into the ETL on its axis. The
    injection's kicks are the paper's to 5 % (its V9 lattice, the files' V9.6)."""
    pytest.importorskip("xtrack")
    from eicvibe.store import read_pulses
    from eicvibe.virtual.bumps import solve_pulses

    lattice = ein.lattice
    folder = read_pulses(MACHINE)["bar"]
    assert (folder.width, folder.jitter, folder.route, folder.injection.aim.separation) == (
        220e-9,
        0.01,
        "bar",
        0.0135,
    )
    solved = solve_pulses(lattice, routes(lattice), folder)
    for which in ("injection", "extraction"):
        assert [k.peak for k in getattr(solved, which).kicks] == pytest.approx(
            [k.peak for k in getattr(folder, which).kicks], rel=1e-6, abs=1e-12
        )  # solved on the folder's matched lattice; this import's lines are the design's
    paper = (-3.54e-3, -3.39e-3, -3.13e-3)  # Lobach et al. 2026, §4.3, mrad of deflection
    assert [abs(k.peak / q) for k, q in zip(solved.injection.kicks, paper, strict=True)] == pytest.approx(
        [1, 1, 1], abs=0.05
    )
    kicks = {k.kicker: k for k in solved.extraction.kicks}
    assert kicks["biufb3"].turn == -1 and kicks["biufb2"].peak == 0.0


def test_ring_magnets_are_strung_by_family_and_line_magnets_powered_alone(ein, recipe):
    lattice = ein.lattice
    registry = registry_of(ein, recipe)
    assert registry.power_problems(lattice) == []
    powered = {o for c in registry.circuits for m in c.magnets for o in m.occurrences}
    magnets = {"Bend", "Quadrupole", "Sextupole", "Kicker"}
    unpowered = {
        p.name
        for b in lattice.branches
        for p in lattice.layout(b.id).placements
        if p.kind.value in magnets and p.id not in powered
    }
    # Bends included, only the shared magnets' undriven traversals are never set: the septum's stored-beam
    # one, the gun dipole's reversed one and the spin kicker's while it is off.
    assert unpowered == {"septum", "pre-d144", "pre-spk856"}
    dipoles = next(c for c in registry.circuits if c.name == "rcs.b0")
    assert len(dipoles.magnets) == 156 and registry.setting_of(dipoles.id).name == "rcs-dh112-ps:sp"
    # Strings join magnets of one length and design strength; in the BAR and RCS these are the lattice
    # families: the main, weak and "orig" dipoles differ in strength, so they are three strings.
    strings = sorted((c.name, len(c.magnets)) for c in registry.circuits if c.series)
    assert ("rcs.b0_weak", 4) in strings and ("rcs.b0_orig", 2) in strings and ("bar.bd", 8) in strings
    assert len(strings) == 20 and not any("+" in name for name, _ in strings)
    by_branch = {}
    for circuit in registry.circuits:
        branch = lattice.branch(lattice.placement(circuit.magnets[0].occurrences[0]).branch_id).name
        by_branch.setdefault(branch, set()).add(circuit.series)
    assert by_branch["ltr"] == by_branch["rte"] == {False} and by_branch["rcs"] == {False, True}
    alone = registry_of(ein, recipe, series={})  # everything on its own supply
    assert not any(c.series for c in alone.circuits)


def test_each_route_lands_matched_in_its_own_setting(ein):
    """The designers' two settings of the LTR: the lattice's, direct operation's, brings the beam to the RCS
    matched but for 35 mm of dispersion; the BAR mode's, which the bar route is run with, to the BAR. Out of
    the BAR the beam lands in the RCS mismatched, in either plane (a question to the designers); and a route
    in the other's setting lands four times mismatched."""
    pytest.importorskip("xtrack")
    from eicvibe.engines import engine, machine_optics, route_optics
    from eicvibe.engines.match import mismatch
    from eicvibe.importers.matching import _left

    xsuite, machine = engine("xsuite"), load_machine(MACHINE)
    lattice, routes = machine.lattice, {r.name: r for r in machine.routes}
    assert {name: r.mode for name, r in routes.items()} == {"direct": None, "bar": "bar"}
    modes = {None: {}, "bar": mode_values(MACHINE, "bar", lattice)}
    whole = machine_optics(xsuite, lattice)

    def lands(route, line, ring, mode):
        """The mismatches of the beam where ``line`` ends to the ring's own optics where it lands, and the
        dispersion the ring does not have (m) with its invariant (m)."""
        [fork] = [f for f in lattice.forks if f.from_branch == lattice.layout(line).id and f.to_occurrence
                  and f.to_branch == lattice.layout(ring).id]  # fmt: skip
        beam = route_optics(xsuite, lattice, routes[route], values=modes[mode])
        at, own = (
            beam.at(lattice.layout(line).placements[-1].id),
            whole[lattice.layout(ring).id].at(fork.to_occurrence),
        )
        bmag = [
            mismatch(*(getattr(o, f"{k}_{p}") for o in (at, own) for k in ("beta", "alpha"))) for p in "xy"
        ]
        eta, _, h = _left(at, own)
        return bmag, eta, h

    bmag, eta, h = lands("direct", "ltr", "rcs", None)
    assert bmag == pytest.approx([1, 1], abs=2e-4)
    assert (eta, h) == (pytest.approx(0.0351, abs=2e-4), pytest.approx(0.00132, abs=2e-5))
    bmag, eta, h = lands("bar", "itl", "bar", "bar")
    assert bmag == pytest.approx([1.0001, 1.0017], abs=2e-4)
    assert abs(eta) == pytest.approx(0.0035, abs=2e-4) and h < 1e-4
    bmag, _, _ = lands("bar", "ltr", "rcs", "bar")
    assert bmag == pytest.approx([1.806, 1.232], abs=2e-3)
    assert lands("bar", "itl", "bar", None)[0][0] > 4 and lands("direct", "ltr", "rcs", "bar")[0][0] > 4


def test_the_routes_go_once_round_the_rcs_and_on_along_the_rte(ein):
    """In at the injection point, once round the RCS, about half a turn more to the extraction, and the
    RTE: the RCS accelerates the beam, so its optics go on into the RTE unchanged."""
    pytest.importorskip("xtrack")
    from eicvibe.domain.lattice import route_length, route_problems
    from eicvibe.engines import engine, route_optics

    lattice = ein.lattice
    by_name = routes(lattice)
    rcs, rte = lattice.layout("rcs"), lattice.layout("rte")
    for name in ("direct", "bar"):
        route = by_name[name]
        branches = [lattice.branch(s.branch).name for s in route.segments]
        assert branches[-4:] == ["rcs", "rcs", "rcs", "rte"]
        landing, fork = (
            lattice.placement(route.segments[-4].start),
            lattice.placement(route.segments[-2].end),
        )
        assert fork.name == "fork_rcs_to_rte" and route.segments[-2].start == landing.id
        in_rcs = sum(
            lattice.placement(s.end).s_exit - lattice.placement(s.start).s_enter
            for s in route.segments
            if s.branch == rcs.id
        )
        assert in_rcs == pytest.approx(rcs.length + fork.s_exit - landing.s_enter)  # 1.56 turns
        assert route_problems(lattice, route) == []  # the RCS accelerates it to the RTE's momentum
    route = by_name["direct"]
    assert route_length(lattice, route) == pytest.approx(
        lattice.layout("ltr").length + in_rcs + rte.length, rel=1e-9
    )
    optics = route_optics(engine("xsuite"), lattice, route)
    occurrences = list(optics.occurrences)
    at = len(occurrences) - 1 - occurrences[::-1].index(fork.id)  # the fork on the last pass
    assert lattice.placement(occurrences[at + 1]).branch_id == rte.id
    for column in ("beta_x", "alpha_x", "beta_y", "eta_x"):  # continuous across the acceleration
        values = getattr(optics, column)
        assert values[at + 1] == pytest.approx(values[at], rel=1e-9, abs=1e-12), column


# -- the machine for the 18 GeV (80-cell) RCS, a folder of its own beside it -------------------------------

MACHINE_18 = FOLDER / "machine_18GeV"
needs_18 = pytest.mark.skipif(not (MACHINE_18 / IMPORT_FILE).exists(), reason="no 18 GeV folder")


@pytest.fixture(scope="module")
def ein18():
    return assemble(MACHINE_18)


@needs_18
def test_the_18gev_folder_is_what_its_recipe_makes_with_the_same_injector(ein, ein18):
    assert update_machine(MACHINE_18, ein18) == ()
    assert mode_changes(MACHINE_18, load_lattice(MACHINE_18), read_recipe(MACHINE_18)) == []
    assert connections(ein18.lattice).keys() == connections(ein.lattice).keys()

    def line(lattice, branch):
        return [
            (p.name, p.kind, p.s_exit, getattr(p.element, "MagneticMultipoleP", None))
            for p in lattice.layout(branch).placements
        ]

    for branch in ("prj", "prj_gun", "prj_spin", "itl", "bar", "etl"):
        assert line(ein18.lattice, branch) == line(ein.lattice, branch), branch
    # the two rings' LTRs differ in strengths after P2 alone, nothing is elsewhere
    ours, theirs = line(ein18.lattice, "ltr"), line(ein.lattice, "ltr")
    assert [p[:2] for p in ours] == [p[:2] for p in theirs]
    assert [p[2] for p in ours] == pytest.approx([p[2] for p in theirs], abs=1e-9)
    assert {a[0] for a, b in zip(ours, theirs, strict=True) if a[3] != b[3]} == {
        *(f"ltr_qua{i:02d}" for i in range(7, 16)),
        "ltr_dip03",
        "ltr_dip04",
    }


@needs_18
def test_the_18gev_rings_lattice_and_fields_are_the_designers(ein18):
    rcs = ein18.lattice.layout("rcs")
    assert rcs.length == pytest.approx(1509.233959, abs=1e-6)  # RCSV6S1, h = 2976
    kinds = [p.kind.value for p in rcs.placements]
    assert (kinds.count("Bend"), kinds.count("Quadrupole")) == (320, 344)
    voltages = [p.element.RFP.voltage for p in rcs.placements if p.kind.value == "RFCavity"]
    assert voltages == pytest.approx([1.120036e6 / 8] * 8)
    # A bend's own field where its design has a field offset (DG), which Bmad's MAD-X writer gets wrong.
    lines = {
        "ltr": (FOLDER / "einlattices_ltr/LTR/LTR_full_80.bmad", ("ltr_dip03", "ltr_dip04")),
        "rte": (FOLDER / "einlattices/RTE/rte80_261210.lat.bmad", ("el_sep01", "el_sep02")),
    }
    for branch, (file, bends) in lines.items():
        text = file.read_text()
        for name in bends:
            [offset] = re.findall(rf"(?im)^\s*{name}\[DG\]\s*=\s*([-+.\dE]+)", text)[-1:]
            bend = ein18.lattice.placement(name, branch=branch)
            given = bend.element.BendP.angle_ref / bend.length + float(offset)
            assert bend.element.MagneticMultipoleP.Kn0 == pytest.approx(given, rel=1e-9), name
    machine = load_machine(MACHINE_18)
    assert machine.ramps["rcs"].rf.by == "energy" and machine.ramps["rcs"].energy.extraction == 18e9
    problems = [p.split(":")[1].strip() for p in check_machine(MACHINE_18)]
    assert problems == ["prj/pre-q1166"]


@needs_18
def test_the_18gev_beam_lands_matched_and_leaves_on_the_rtes_axis(ein18):
    """Into the RCS matched but for 61 mm of dispersion (35 mm at 9 GeV: a question to the designers), and out
    along the RTE on its axis past the septa, starting off it as the kickers leave it."""
    pytest.importorskip("xtrack")
    from eicvibe.engines import engine, machine_optics, route_optics
    from eicvibe.engines.match import mismatch
    from eicvibe.importers.matching import _left

    xsuite, machine = engine("xsuite"), load_machine(MACHINE_18)
    lattice = machine.lattice
    rcs, whole = lattice.layout("rcs"), machine_optics(xsuite, lattice)
    [direct] = [r for r in machine.routes if r.name == "direct"]
    [fork] = [f for f in lattice.forks if f.to_branch == rcs.id]
    beam = route_optics(xsuite, lattice, direct)
    at, own = beam.at(lattice.layout("ltr").placements[-1].id), whole[rcs.id].at(fork.to_occurrence)
    for p in "xy":
        assert mismatch(*(getattr(o, f"{k}_{p}") for o in (at, own) for k in ("beta", "alpha"))) < 1.001
    assert _left(at, own)[0] == pytest.approx(0.061, abs=1e-3)
    rte = whole[lattice.layout("rte").id]
    line = lattice.layout("rte").placements
    past, end = (lattice.placement(n, branch="rte").index for n in ("el_sep02", "esr_il_sep02"))
    assert end - past > 100 and max(abs(rte.at(p.id).x) for p in line[past : end + 1]) < 5e-6
