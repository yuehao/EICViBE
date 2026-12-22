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
    repository,
    update_machine,
    write_new_machine,
)
from eicvibe.store import (  # noqa: E402
    build_machine,
    check_machine,
    load_lattice,
    load_machine,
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


def fresh(tmp_path: Path, recipe_text: str | None = None) -> Path:
    """An empty machine folder with the EIN's recipe (its design files where they are) and routes."""
    folder = tmp_path / "machine"
    folder.mkdir(parents=True)
    text = recipe_text or (MACHINE / IMPORT_FILE).read_text()
    (folder / IMPORT_FILE).write_text(text.replace("designs: ..", f"designs: {FOLDER}", 1))
    (folder / ROUTES_FILE).write_text((MACHINE / ROUTES_FILE).read_text())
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


def test_ltr_starts_with_the_preinjector_beam(ein):
    from eicvibe.geometry import floor_geometry

    start = ein.lattice.layout("ltr").placements[0].element
    assert (start.TwissP.beta_a, start.TwissP.beta_b, start.TwissP.etap_x) == (9.06696, 20.3877, -0.011)
    # Its heading is beam_pre_inj.bmad's in the RCS's frame (the floor's is the RTE survey's).
    geometry = floor_geometry(ein.lattice)
    rcs, ltr = (geometry.branches[ein.lattice.layout(n).id].frames[0].entrance for n in ("rcs", "ltr"))
    assert rcs.inverse().compose(ltr).angles[0] == pytest.approx(0.157101307179585)
    assert start.ReferenceP.species_ref == "electron"


def test_the_ltr_keeps_its_names_its_bpms_and_its_injection_angle(ein):
    # Converted from Bmad with its writer's losses corrected (eicvibe.importers.bmad).
    ltr = ein.lattice.layout("ltr").placements
    kinds = {p.name: p.kind.value for p in ltr}
    assert kinds["ltr_qua01"] == "Quadrupole" and kinds["ltr_cor12"] == "Kicker"
    assert [p.name for p in ltr if p.kind.value == "Instrument"] == [f"ltr_bpm{i:02d}" for i in range(1, 18)]
    assert not [p.name for p in ltr if "_l10" in p.name]  # no names of Bmad's superposition slaves
    # A particle launched on the LTR's axis meets the RCS where Bmad's design has it: 34.6 mm inside,
    # heading out at 4.92 mrad, for the injection kicker to put on the axis.
    xsuite = pytest.importorskip("eicvibe.engines.xsuite")
    from eicvibe.engines.contracts import Options

    final = (
        xsuite.XsuiteEngine().open(ein.lattice, "ltr").track_beam(np.zeros((1, 6)), 1, (), Options()).final
    )
    assert final[0, :2] == pytest.approx(
        [-3.463042e-2, 4.924294e-3], abs=1e-8
    )  # Tao: -3.46304199e-2, 4.92429441e-3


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
    assert names["ltr_bpm01"] == "ltr-b2" and names["ltr_bpm06"] == "ltr-b18"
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
    assert not (folder / "settings").exists() or not list((folder / "settings").iterdir())  # no BAR mode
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


def test_the_machine_folder_is_what_its_recipe_makes(ein):
    """The folder's lattice files differ from an import not matched only by the matched strengths and
    match step p1's change: the LTR's first drift, and the line's start on the floor it moves."""
    changes = update_machine(MACHINE, ein)
    folder = load_lattice(MACHINE)  # the changes name the folder's ids
    lengths = {(folder.element(c.id).name, c.old, c.new) for c in changes if c.field == "length"}
    assert lengths == {("ltr.dr001", 1.106641, 0.82)}  # the folder's, the import's
    assert {c.field for c in changes} <= {"MagneticMultipoleP.Kn1", "length", "FloorP.x", "FloorP.z"}


def test_the_gun_area_stays_where_the_survey_before_put_it(ein):
    """The preinjector's last drift is what its survey's floor gives (5 cm, not its padded 34.3 cm) and the
    LTR's first drift 28.66 cm longer (EIN/studies/ltr_drift_9d6d948): the cathode where survey 2052M1006
    has it along the linac, relative to the RCS. Only the LTR's quadrupoles before P1 are matched again:
    ltr_qua02 turns focusing, its supply wired so."""
    from eicvibe.geometry import floor_geometry

    lattice = load_lattice(MACHINE)
    length = {e.name: e.length for e in lattice.elements}
    assert length["prj.pre-dt7647"] == 0.05 and length["ltr.dr001"] == 1.106641
    imported = {e.name: e.length for e in ein.lattice.elements}  # the recipe's elements, the match not yet
    assert imported["prj.pre-dt7647"] == 0.05 and imported["ltr.dr001"] == 0.82
    geometry = floor_geometry(lattice)
    rcs, ltr = (geometry.branches[lattice.layout(n).id].frames[0].entrance for n in ("rcs", "ltr"))
    start = rcs.inverse().compose(ltr)  # in the RCS's frame (the floor's is the RTE survey's)
    assert (start.r[0], start.r[2]) == pytest.approx((-9.331390, -60.727120), abs=1e-6)  # 28.66 cm back
    quad = lattice.placement("ltr_qua02", branch="ltr").element.MagneticMultipoleP.Kn1
    assert quad > 0.5
    # The one supply its design exceeds; ltr_qua02's is wired for it.
    assert [p.split(":")[1].strip() for p in check_machine(MACHINE)] == ["prj/pre-q1166"]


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
        (-9.286544, -60.444009, 0.157101307), abs=1e-6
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


def test_once_matched_the_bar_is_transparent_and_both_routes_land_matched(ein, recipe, tmp_path, capsys):
    pytest.importorskip("scipy")
    pytest.importorskip("xtrack")
    from eicvibe.engines import engine, machine_optics, route_optics
    from eicvibe.importers.matching import match_design
    from eicvibe.store.cli import main

    folder = fresh(tmp_path)
    write_new_machine(folder, ein)  # the design files' strengths
    files = {b: folder / "lattice" / f"{b}.yaml" for b in ("ltr", "itl", "etl")}
    before = {b: f.read_text().splitlines() for b, f in files.items()}
    assert main(["import", str(folder), "--match"]) == 0
    report = capsys.readouterr().out
    assert "NOT MATCHED" not in report and "left where itl lands" in report
    for branch, path in files.items():
        changed = [b for b, a in zip(before[branch], path.read_text().splitlines(), strict=True) if a != b]
        # Only quadrupoles' strengths, and match step p1's drift with the line's start it moves back.
        p1 = ("ltr.dr001:", "FloorP:") if branch == "ltr" else ()
        assert changed and all("Kn1: " in line or line.strip().startswith(p1) for line in changed)
    assert len(re.findall(r"ltr\.dr001: \{kind: Drift, length: 1\.106641\}", files["ltr"].read_text())) == 1
    # Step p1 turns ltr_qua02 focusing: its supply, made for the design's defocusing strength, is people's
    # to wire again; its drift moves LTR elements into the next metre of their EIC names (`eicvibe build`).
    problems = check_machine(folder)
    assert sorted(p.split(":")[0] for p in problems) == ["names", "power"]
    assert any(p.startswith("power: ltr/ltr_qua02: ltr_qua02 needs -") for p in problems)
    lattice = load_lattice(folder)

    # Transparent: from P2 on the beam has the same optics through the BAR as past it, and it lands
    # with the RCS's own optics either way.
    xsuite = engine("xsuite")
    routes = {r.name: r for r in load_machine(folder).routes}
    direct, bar = (route_optics(xsuite, lattice, routes[n]) for n in ("direct", "bar"))
    merge = lattice.placement("ltr_qua11", branch="ltr").id
    for key, tolerance in (
        ("beta_x", 1e-2),
        ("alpha_x", 1e-2),
        ("beta_y", 1e-2),
        ("alpha_y", 1e-2),
        ("eta_x", 1e-4),
    ):
        assert getattr(bar.at(merge), key) == pytest.approx(
            getattr(direct.at(merge), key), rel=1e-2, abs=tolerance
        )
    periodic = machine_optics(xsuite, lattice)[lattice.layout("rcs").id]
    inside = {p.id for p in lattice.layout("rcs").placements}
    for optics in (direct, bar):
        for plane in ("beta_x", "beta_y"):
            peak = max(
                b for o, b in zip(optics.occurrences, getattr(optics, plane), strict=True) if o in inside
            )
            assert peak == pytest.approx(max(getattr(periodic, plane)), rel=1e-2)  # no beating round the RCS

    # The ITL matches beta and alpha into the BAR; the dispersion it cannot match is reported.
    again = match_design(lattice, recipe.match, routes)
    assert again.success and all(m.values == m.start for m in again.steps.values())  # nothing to change
    assert again.steps["itl"].stretches["itl"].bmag_before == pytest.approx((1.0, 1.0), abs=1e-3)
    assert again.left["itl"][2] > 0.01  # H: the ITL's bends need beta ~16 m at D1, the bypass gives more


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
