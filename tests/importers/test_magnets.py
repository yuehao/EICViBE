"""The EIN's magnets' transfer functions and supplies' limits, from its parameter databases, by its
recipe's rules (ADR 0014, ADR 0020)."""

import hashlib
import os
import shutil
from pathlib import Path

import pytest

from eicvibe.importers.magnet_tables import (
    MU0,
    read_preinjector_magnets,
    read_rcs_magnets,
    read_transfer_line_magnets,
)
from eicvibe.importers.magnets import apply_magnets, magnet_plan
from eicvibe.store import check_machine, load_machine
from eicvibe.store.recipe import IMPORT_FILE, read_recipe

FOLDER = Path(os.environ.get("EICVIBE_EIN_FOLDER", "/Users/haoyue/Research/EIC/virtual_accelerator/EIN"))
MACHINE = FOLDER / "machine"
pytestmark = pytest.mark.skipif(
    not (MACHINE / IMPORT_FILE).is_file()
    or not all((FOLDER / d.workbook).is_file() for d in read_recipe(MACHINE).magnets.databases.values()),
    reason="no EIN folder with its parameter databases and machine",
)


def database(key: str):
    """A database's workbook and its reader's options, as the recipe gives them."""
    found = read_recipe(MACHINE).magnets.databases[key]
    return FOLDER / found.workbook, found.model_extra


def copy(tmp_path: Path) -> Path:
    """The EIN machine folder, copied, its recipe pointing at the design files where they are."""
    folder = tmp_path / "machine"
    shutil.copytree(MACHINE, folder, ignore=shutil.ignore_patterns("build", "measurements"))
    recipe = folder / IMPORT_FILE
    recipe.write_text(recipe.read_text().replace("designs: ..", f"designs: {FOLDER}", 1))
    return folder


def test_the_databases_give_each_magnet_its_field_per_ampere():
    path, options = database("lines")
    lines = {m.name: m for m in read_transfer_line_magnets(path, **options)}
    bates = lines["LTR_QUA01"]  # 64 turns a pole, 6.5 cm full gap
    assert bates.per_ampere == pytest.approx(2 * MU0 * 64 / 0.0325**2)
    # The sheet's own currents, with its mu0 of 1.257 G cm / A: 3e-4 from ours.
    assert bates.field / bates.per_ampere == pytest.approx(bates.current, rel=4e-4)
    assert lines["QDH1"].per_ampere == pytest.approx(2 * MU0 * 64 / 0.02**2)
    assert lines["LTR_DIP01"].per_ampere == pytest.approx(2 * MU0 * 32 / 0.04)
    bates = [m.current for name, m in lines.items() if name.lower().startswith("mit bates")]
    assert max(bates) == pytest.approx(110.86, abs=0.01)  # the most the MIT Bates quadrupole takes
    path, options = database("preinjector")
    pre = read_preinjector_magnets(path, **options)
    quads = [m for m in pre if m.kind == "quadrupole"]
    assert len(quads) == 27 and {m.maximum for m in quads} == {150.0}  # 16 V, 150 A supplies
    assert [round(m.per_ampere, 6) for m in quads[:4]] == [0.010053, 0.010053, 0.010053, 0.062832]
    solenoids = [m for m in pre if m.kind == "solenoid" and m.maximum]
    assert len(solenoids) == 16 and solenoids[0].per_ampere == pytest.approx(MU0 * 40 / 0.1)
    path, options = database("rcs")
    rcs = {m.name: m for m in read_rcs_magnets(path, **options)}
    assert rcs["RCS dipole"].maximum == pytest.approx(3444, abs=1)  # 0.649 T at 9 GeV
    assert rcs["RCS sextupole"].per_ampere == pytest.approx(6 * MU0 * 4 / 0.02**3)
    # The corrector's latest design is a picture under its heading: the recipe gives its numbers.
    corrector = rcs["RCS corrector"]
    assert (corrector.per_ampere, corrector.maximum) == (pytest.approx(0.013 / 15), 15.0)
    assert corrector.record == "Magnets/Corrector parameters updated in Feb 2026"
    # A block with its numbers in cells is read; a heading the sheet does not have is an error.
    typed = {**options, "corrector": "13 mTm redesign parameters"}
    before = {m.name: m for m in read_rcs_magnets(path, **typed)}["RCS corrector"]
    assert before.per_ampere == pytest.approx(0.013 / 25.205)
    with pytest.raises(ValueError, match="no row 'Corrector of 2031'"):
        given = {"heading": "Corrector of 2031", "field": 0.013, "current": 15.0}
        read_rcs_magnets(path, **{**options, "corrector": given})


def test_the_designers_currents_are_ours_where_the_designs_are_the_same():
    plan = magnet_plan(load_machine(MACHINE), read_recipe(MACHINE))
    checks = {c.magnet: c for c in plan.checks}
    # The same magnets at the same strengths: the sheets' rounded mu0 (and 1/0.3 for c) apart.
    assert checks["rcs/b0_1"].difference < 1.2e-3, checks["rcs/b0_1"]
    assert checks["rcs/b0_1"].ours == pytest.approx(287.0, abs=0.2)  # 0.054 T at injection
    # The database predates the RTE's 261218 release: its FODO's MIT Bates quadrupoles are the rows'
    # QFRAMPH and QDRAMPH at K1 0.26 (its overlay o_fodo), not 0.2583; its 0.71 m quadrupoles and its
    # matching triplets are not checked.
    assert 6e-3 < checks["rte/qf_bates_1"].difference < 9e-3
    assert not [c for c in checks if c.startswith(("rte/rte_qua", "rte/rte_bates"))]
    transfers = {a.supply: a.transfer for a in plan.assignments}
    assert transfers["rte/rte_qua01"] == "rte-quadrupole"
    assert transfers["rte/rte_bates_qua03_1"] == "mit-bates-quadrupole"
    # The databases predate the LTR without its dogleg: its quadrupoles are not checked, and its Penner
    # bends bend less than the database's (0.152177 rad, the line before's 0.152710).
    assert not [c for c in checks if c.startswith("ltr/ltr_qua")]
    assert 2e-3 < checks["ltr/ltr_dip02"].difference < 4e-3
    assert {a.transfer for a in plan.assignments} >= {
        "ltr-dipole",
        "mit-bates-quadrupole",
        "rte-quadrupole",
        "rcs-dipole",
        "rcs-quadrupole",
        "rcs-sextupole",
        "rcs-corrector",
        "preinjector-quadrupole-2cm",
        "preinjector-quadrupole-5cm",
        "preinjector-solenoid-8cm",
        "preinjector-gun-dipole",
    }


def test_the_machine_folder_takes_them_in_its_power_file_only(tmp_path):
    folder = copy(tmp_path)
    # The dipoles' string as the import first writes it, so that there is something to apply.
    power = folder / "devices" / "power.yaml"
    string = "rcs.b0: # 156 magnets in series\n    sets: Kn0\n    transfer: "
    assert power.read_text().count(string + "rcs-dipole") == 1
    power.write_text(power.read_text().replace(string + "rcs-dipole", string + "dipole-placeholder"))
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    path, plan = apply_magnets(folder)
    after = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    # The power file, and the databases named as its sources where they were not yet.
    assert {p for p in after if after[p] != before.get(p)} <= {path, folder / "sources.yaml"}
    assert path == power and after[path] != before[path]
    machine = load_machine(folder)
    supplies = {s.key: s for s in machine.description.supplies}
    [dipoles] = supplies["rcs.b0"].circuits
    assert dipoles.limits == (0.0, 3450.0) and dipoles.magnets[0].transfer.source.value == "design"
    # One corrector type for the RCS, the LTR and the RTE; the LTR's short one is another, with no coil given.
    assert supplies["ltr/ltr_cor13"].circuits[0].magnets[0].transfer.source.value == "placeholder"
    for key in ("rcs/cor_1", "ltr/ltr_cor01", "rte/cor01"):
        for circuit in supplies[key].circuits:
            assert circuit.limits == (-15.0, 15.0)
            assert (
                circuit.magnets[0].transfer.origin == "rcs#Magnets/Corrector parameters updated in Feb 2026"
            )
    # Each says which row of which workbook it is from (ADR 0024); an assumed limit says nothing.
    assert dipoles.magnets[0].transfer.origin == dipoles.limits_from == "rcs#9GeV Lat"
    [quadrupole], [bend] = supplies["ltr/ltr_qua01"].circuits, supplies["ltr/ltr_dip02"].circuits
    assert quadrupole.magnets[0].transfer.origin == "lines#magnets_feb2026/MIT Bates max quad"
    assert quadrupole.limits_from == "lines#magnets_feb2026/MIT Bates max quad (2)"  # the LTR's row
    assert bend.magnets[0].transfer.origin == "lines#magnets_feb2026/LTR_DIP03" and bend.limits_from is None
    assert set(machine.sources.sources) >= {"lines", "rcs", "preinjector"}
    workbook = database("rcs")[0].read_bytes()
    assert machine.sources.sources["rcs"].sha256 == hashlib.sha256(workbook).hexdigest()
    again = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    apply_magnets(folder)
    assert {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == again
    # rr18's first triplet quadrupole, as the July 2025 magnet table's (5 cm bore), needs more than its
    # 150 A supply: the check says so.
    beyond = [p for p in check_machine(folder) if "beyond its supply's limits" in p]
    assert len(beyond) == 1 and "pre-q1166 needs 151.2 A" in beyond[0] and "[0, 150]" in beyond[0]
    assert len(plan.assignments) == 684


def test_what_people_measured_or_set_is_kept(tmp_path, capsys):
    """A magnet's measured curve and a supply's rating, written into the power file by hand, outlive the
    databases: kept and reported; ``--limits`` takes the databases' limits, never their calibration for a
    measured one."""
    from eicvibe.store.cli import main

    folder = copy(tmp_path)
    apply_magnets(folder)  # so that what changes below is what people wrote
    power = folder / "devices" / "power.yaml"
    text = power.read_text()

    def edit(old: str, new: str) -> None:
        nonlocal text
        assert text.count(old) == 1, old
        text = text.replace(old, new)

    [ltr] = [line for line in text.splitlines() if line.strip().startswith("ltr/ltr_dip02:")]
    assert "transfer: ltr-dipole" in ltr
    edit(ltr, ltr.replace("transfer: ltr-dipole", "transfer: dip02-measured"))
    curve = "{kind: table, file: transfer/dip02.csv, field_unit: T, source: measured}"
    edit("transfer:\n", f"transfer:\n  dip02-measured: {curve}\n")
    # A type's own entry, measured in place: every magnet that shares it keeps it.
    [bates] = [line for line in text.splitlines() if line.strip().startswith("mit-bates-quadrupole:")]
    edit(bates, "  mit-bates-quadrupole: {kind: polynomial, coefficients: [0.001, 0.15], "
         "field_unit: T/m, source: measured}")  # fmt: skip
    corrector = (
        "h: {sets: Kn0L, transfer: rcs-corrector, limits: [-15.0, 15.0], "
        "limits_from: rcs#Magnets/Corrector parameters updated in Feb 2026, magnets: [rcs/cor_1]}"
    )
    edit(corrector, corrector.replace("15.0", "12.0"))  # its supply's rating
    power.write_text(text)
    (folder / "devices" / "transfer").mkdir(exist_ok=True)
    (folder / "devices" / "transfer" / "dip02.csv").write_text("current [A],field [T]\n0,0.001\n300,0.5\n")

    def supplies():
        return {s.key: s.circuits[0] for s in load_machine(folder).description.supplies}

    before = supplies()
    code = main(["import", str(folder), "--magnets"])
    said = capsys.readouterr().out
    assert code == main(["check", str(folder)])
    capsys.readouterr()
    assert "dip02-measured is measured: 1 circuits keep it and their limits (ltr/ltr_dip02)" in said
    assert "mit-bates-quadrupole is measured: 42 circuits keep it and their limits (ltr/ltr_qua01, " in said
    assert "1 circuits keep the limits people set" in said
    assert "  rcs/cor_1 h: [-12, 12] A; the databases give [-15, 15]" in said
    assert supplies() == before
    assert power.read_text().split() == text.split()  # comments and all, but how they are aligned
    main(["import", str(folder), "--magnets", "--limits"])
    after = supplies()
    assert after["rcs/cor_1"].limits == (-15.0, 15.0)
    assert {k for k in after if after[k] != before[k]} == {"rcs/cor_1"}  # the measured ones still kept


def test_a_workbook_that_is_not_there_is_said(tmp_path):
    from eicvibe.store import FileError

    folder = copy(tmp_path)
    recipe = folder / IMPORT_FILE
    text = recipe.read_text()
    assert text.count("03_RCS Parameter Database.xlsx") >= 1
    recipe.write_text(text.replace("03_RCS Parameter Database.xlsx", "03_RCS Database.xlsx"))
    before = (folder / "devices" / "power.yaml").read_bytes()
    with pytest.raises(FileError, match="03_RCS Database.xlsx: no such workbook; import.yaml gives it as"):
        apply_magnets(folder)
    assert (folder / "devices" / "power.yaml").read_bytes() == before


def test_a_design_beyond_its_supply_is_marked_where_people_see_it(tmp_path):
    from eicvibe.api.views import RevisionViews
    from eicvibe.va.settings import MachineSettings

    folder = copy(tmp_path)
    apply_magnets(folder)
    machine = load_machine(folder)
    settings = MachineSettings(machine.lattice, machine.registry, {}).settings
    beyond = sorted(s.name for s in settings.values() if s.beyond)
    assert beyond == ["pre-q1166-ps:sp"]
    sources = {s.source for s in settings.values()}
    assert sources == {"design", "placeholder", None}  # None: RF and other parameter channels
    quad = machine.lattice.placement("pre-q1166", branch="prj").id
    [power] = [
        p for d in RevisionViews(machine.lattice, machine.registry).occurrence(quad).devices for p in d.power
    ]
    assert (
        power.beyond
        and power.limits == [0.0, 150.0]
        and power.design_current == pytest.approx(151.2, abs=0.1)
    )
