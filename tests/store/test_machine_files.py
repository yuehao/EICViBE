"""Machine folders: lattice, devices and settings in files people read and edit."""

import pytest

from eicvibe.api.demo import demo_lattice
from eicvibe.domain.lattice import ElementKind, LatticeBuilder, SequentialIds
from eicvibe.domain.machine import TableTransfer, assemble_registry, describe_machine
from eicvibe.store import (
    FileError,
    Setting,
    build_machine,
    check_machine,
    load_lattice,
    load_machine,
    name_ids,
    read_settings,
    source_files,
    update_names,
    write_machine,
    write_settings,
)
from eicvibe.store.cli import main as cli
from eicvibe.store.device_files import add_bpms, rename_references


def described(lattice):
    return describe_machine(
        lattice,
        {"ring": None, "injection": None, "extraction": None},
        series={"ring": (ElementKind.BEND, ElementKind.QUADRUPOLE)},
    )


@pytest.fixture
def folder(tmp_path):
    lattice = demo_lattice()
    write_machine(tmp_path / "demo", lattice, described(lattice), source={"importer": "test"})
    return tmp_path / "demo"


def test_a_machine_folder_reads_back_exactly(folder):
    lattice = name_ids(demo_lattice())  # definitions, branches and components go by name in the files
    machine = load_machine(folder)
    assert machine.lattice == lattice and machine.lattice.digest == lattice.digest
    assert machine.description == described(lattice)
    assert machine.registry == assemble_registry(lattice, described(lattice))
    assert machine.source == {"importer": "test"}
    names = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*.yaml"))
    assert names == [
        "devices/diagnostics.yaml",
        "devices/power.yaml",
        "devices/rf.yaml",
        "lattice/extraction.yaml",
        "lattice/injection.yaml",
        "lattice/ring.yaml",
        "lattice/shared.yaml",
        "machine.yaml",
        "naming.yaml",
    ]
    assert check_machine(folder) == []
    ring = (folder / "lattice" / "ring.yaml").read_text()
    assert "id: ele_" not in ring and "id: br_" not in ring  # only occurrences keep ids
    assert "  - {name: QF_1, eic: ring-q4, element: QF, id: occ_4}" in ring  # its EIC name beside it
    drifts = [line for line in ring.splitlines() if "element: D}" in line or "element: DL}" in line]
    assert drifts and all("id:" not in line and "eic: ring-dt" in line for line in drifts)  # by name


def test_a_machine_folder_can_be_a_git_repository(folder):
    """Its files are those people edit: not the repository's own, which change with every git command."""
    before = source_files(folder)
    for hidden in (".git/HEAD", ".git/objects/ab/cdef", ".gitignore", ".DS_Store", "lattice/.DS_Store"):
        (folder / hidden).parent.mkdir(parents=True, exist_ok=True)
        (folder / hidden).write_text("x")
    (folder / "build").mkdir()
    (folder / "build" / "lattice.json").write_text("{}")
    assert source_files(folder) == before and folder / "machine.yaml" in before
    (folder / "lattice" / "build").mkdir()  # only the folder's own build/ is generated
    (folder / "lattice" / "build" / "kept.yaml").write_text("a: 1\n")
    assert source_files(folder) == sorted([*before, folder / "lattice" / "build" / "kept.yaml"])


def test_eic_names_follow_the_naming_rules_and_build_keeps_them_current(folder):
    ring = folder / "lattice" / "ring.yaml"
    ring.write_text(ring.read_text().replace("elements:", "elements:  # checked by Ann", 1))
    naming = folder / "naming.yaml"
    naming.write_text(naming.read_text().replace("  ring: ring\n", "  ring: dr\n", 1))  # SEG's prefix arrives
    problems = check_machine(folder)
    assert len(problems) == 1 and "EIC names in the lattice files differ" in problems[0]
    changes = update_names(folder, write=False)
    assert "eic ring/QF_1: ring-q4 -> dr-q4" in changes
    build_machine(folder)
    text = ring.read_text()
    assert "{name: QF_1, eic: dr-q4, element: QF, id: occ_4}" in text and "# checked by Ann" in text
    assert check_machine(folder) == []
    assert load_lattice(folder).placement("QF_1", branch="ring").id == "occ_4"  # the same magnet


def test_ids_other_than_occurrences_are_dropped_by_build(folder):
    ring = folder / "lattice" / "ring.yaml"
    old = ring.read_text()
    ring.write_text(
        old.replace("kind: periodic\n", "kind: periodic\nid: br_old\n", 1).replace(
            "DL: {kind: Drift, length: 2.0}", "DL: {kind: Drift, length: 2.0, id: ele_old}", 1
        )
    )
    assert load_lattice(folder).branch("ring").id == "br_old"
    assert update_names(folder) == ["ids lattice/ring.yaml: removed 2 (definitions and branches go by name)"]
    assert ring.read_text() == old
    assert load_lattice(folder) == name_ids(demo_lattice())


def test_overrides_tags_forks_and_shared_definitions_round_trip(tmp_path):
    b = LatticeBuilder("odd", ids=SequentialIds())
    b.define("BEG", "BeginningEle", ReferenceP={"species_ref": "electron", "pc_ref": 1e9})
    b.define("Q", "Quadrupole", length=0.5, tags=["family"], MagneticMultipoleP={"Kn1": 0.5})
    b.define("D", "Drift", length=1.0)
    b.define("UNUSED", "Marker")
    b.add_branch("a", "linac", ["BEG", "Q", "D", "Q"])
    b.add_branch("b", "linac", ["D", "Q"])  # D and Q are a's definitions
    b.set_overrides(("a", "Q_2"), MagneticMultipoleP={"Kn1": 0.55})
    b.update_occurrence(("a", "D_1"), tags=["girder-3"])
    b.add_fork("a", "b", after="D_1", to="Q_1", to_side="exit", propagate_reference=True)
    lattice = b.build()
    write_machine(tmp_path, lattice)
    assert load_lattice(tmp_path) == name_ids(lattice)
    text = (tmp_path / "lattice" / "a.yaml").read_text()
    assert "overrides: {MagneticMultipoleP: {Kn1: 0.55}}" in text
    assert "fork: {to: b, at: Q_1, side: exit, propagate_reference: true}" in text
    assert "UNUSED" in text and "  Q:" not in (tmp_path / "lattice" / "b.yaml").read_text()


def test_a_new_entry_gets_a_derived_id_and_errors_name_the_file(folder):
    ring = folder / "lattice" / "ring.yaml"
    text = ring.read_text()
    first = next(line for line in text.splitlines() if line.startswith("  - {name: SEPTUM_1"))
    ring.write_text(text.replace(first, first.split(", id:")[0] + "}"))  # the occurrence loses its id
    lattice = load_lattice(folder)
    assert lattice.placement("SEPTUM_1", branch="ring").id.startswith("occ_")
    assert load_lattice(folder) == lattice  # the derived id is the same every time
    ring.write_text(text.replace("element: QF,", "element: QFX,", 1))
    with pytest.raises(FileError, match=r"ring\.yaml: line item \d+ \(QF_1\): no element 'QFX'"):
        load_lattice(folder)


def test_a_measured_curve_replaces_a_placeholder_and_a_string_mismatch_is_reported(folder):
    power = folder / "devices" / "power.yaml"
    curve = folder / "devices" / "transfer" / "qf-017.csv"
    curve.parent.mkdir(parents=True, exist_ok=True)
    curve.write_text("# QF-017, measured 2026-09-30\ncurrent [A],gradient [T/m]\n0,0\n100,10.5\n200,20.6\n")
    text = power.read_text()
    text = text.replace(
        "transfer:\n",
        "transfer:\n  qf-017: {kind: table, file: transfer/qf-017.csv, field_unit: T/m, source: measured}\n",
        1,
    )
    lines = text.splitlines()
    string = lines.index(next(line for line in lines if line.startswith("  QF:")))
    first = next(i for i in range(string, len(lines)) if lines[i].startswith("      - ring/QF_"))
    name = lines[first].split("- ")[1]
    lines[first] = f"      - {{magnet: {name}, transfer: qf-017}}"
    power.write_text("\n".join(lines) + "\n")
    machine = load_machine(folder)
    circuit = next(c for c in machine.registry.circuits if c.name == "QF")
    measured = next(m for m in circuit.magnets if isinstance(m.transfer, TableTransfer))
    assert measured.transfer.currents == (0.0, 100.0, 200.0) and measured.transfer.source.value == "measured"
    assert any("QF: its magnets need" in p for p in check_machine(folder))  # 5 % more field than its string


def test_a_service_transfer_function_with_a_fallback(folder):
    power = folder / "devices" / "power.yaml"
    text = power.read_text().replace(
        "transfer:\n",
        "transfer:\n  b-svc: {kind: service, service: magnet-tf, magnet: B-001, hysteresis: true,"
        " fallback: dipole-placeholder, field_unit: T}\n",
        1,
    )
    lines = text.splitlines()
    string = lines.index(next(line for line in lines if line.startswith("  B:")))
    transfer = next(i for i in range(string, len(lines)) if lines[i].startswith("    transfer:"))
    lines[transfer] = "    transfer: b-svc"
    power.write_text("\n".join(lines) + "\n")
    circuit = next(c for c in load_machine(folder).registry.circuits if c.name == "B")
    assert {m.transfer.kind for m in circuit.magnets} == {"service"}
    assert circuit.magnets[0].transfer.fallback.coefficients == (0.0, 0.001)


def test_renaming_an_area_renames_everything_and_keeps_identities(folder):
    before = load_machine(folder).registry
    naming = folder / "naming.yaml"
    assert "  ring: ring\n" in naming.read_text()
    naming.write_text(naming.read_text().replace("  ring: ring\n", "  ring: rcb\n"))
    after = load_machine(folder).registry
    assert sorted(d.id for d in after.devices) == sorted(d.id for d in before.devices)
    assert any(d.name.startswith("rcb-") for d in after.devices)
    assert not any(d.name.startswith("ring-") for d in after.devices)


def test_settings_files(folder):
    lattice = load_lattice(folder)
    quad = lattice.placement("QF_1", branch="ring")
    write_settings(
        folder, "low-tune", [Setting(quad.id, "MagneticMultipoleP.Kn1", 0.79)], lattice, "A test mode."
    )
    assert "ring/QF_1: {MagneticMultipoleP.Kn1: 0.79}" in (folder / "settings" / "low-tune.yaml").read_text()
    assert read_settings(folder, "low-tune", lattice) == [Setting(quad.id, "MagneticMultipoleP.Kn1", 0.79)]


def test_the_command_line_checks_and_builds(folder, capsys):
    assert cli(["check", str(folder)]) == 0
    assert "demo: 3 branches" in capsys.readouterr().out
    assert cli(["build", str(folder)]) == 0
    assert {p.name for p in (folder / "build").iterdir()} == {
        "lattice.json",
        "registry.json",
        "manifest.json",
    }
    (folder / "devices" / "rf.yaml").write_text("cavities:\n  ring/NOPE: {voltage: [0, 1]}\n")
    assert cli(["check", str(folder)]) == 1
    assert "rf.yaml: cavity ring/NOPE: no occurrence 'ring/NOPE'" in capsys.readouterr().err


def test_routes_are_read_by_branch_names_and_never_rewritten(folder):
    from eicvibe.store.machine import ROUTES_FILE, write_routes

    assert load_machine(folder).routes == ()
    assert write_routes(folder, {"transfer": ["injection", "ring", "extraction"]}) is not None
    (route,) = load_machine(folder).routes
    assert route.name == "transfer" and route.branches == ("injection", "ring", "extraction")
    edited = (folder / ROUTES_FILE).read_text().replace("transfer:", "out:")
    (folder / ROUTES_FILE).write_text(edited)
    assert write_routes(folder, {"transfer": ["injection", "ring"]}) is None  # people's file stays
    assert [r.name for r in load_machine(folder).routes] == ["out"]
    (folder / ROUTES_FILE).write_text("routes:\n  back: [extraction, ring]\n")
    with pytest.raises(FileError, match="routes.yaml.*back: no fork from extraction"):
        load_machine(folder)


def test_device_references_follow_an_occurrence_renamed_in_place(folder):
    before = load_machine(folder).registry
    ring = folder / "lattice" / "ring.yaml"
    ring.write_text(ring.read_text().replace("{name: COR_1,", "{name: HCOR_1,"))
    power = folder / "devices" / "power.yaml"
    text = power.read_text()
    assert rename_references(folder, {"ring/COR_1": "ring/HCOR_1"}) == [power]
    assert power.read_text() == text.replace("ring/COR_1:", "ring/HCOR_1:").replace(
        "[ring/COR_1]", "[ring/HCOR_1]"
    )  # COR_10 and COR_11 are other magnets; comments and everything else stay
    assert check_machine(folder) == []
    after = load_machine(folder).registry  # the supply keyed by the magnet takes its new key, and a new id
    assert [d.name for d in after.devices] == [d.name for d in before.devices]
    assert [c.name for c in after.channels] == [c.name for c in before.channels]


def test_bpms_are_added_after_their_branchs(folder):
    path = folder / "devices" / "diagnostics.yaml"
    original = path.read_text()
    path.write_text(original.replace("  - ring/BPM_3\n", "").replace("  - injection/BPM_1\n", ""))
    branches = ["ring", "injection", "extraction"]
    assert add_bpms(folder, ["injection/BPM_1", "ring/BPM_3"], branches) == path
    lines = path.read_text().splitlines()
    bpms = [line for line in lines if line.startswith("  - ")]
    assert bpms[-4:] == ["  - ring/BPM_11", "  - ring/BPM_3", "  - injection/BPM_1", "  - extraction/BPM_1"]
    assert lines[0] == original.splitlines()[0]  # the header comment stays
    assert add_bpms(folder, ["ring/BPM_3"], branches) is None  # listed already
    assert check_machine(folder) == []


def test_references_are_renamed_whole_and_all_at_once(tmp_path):
    """The preinjector's names have ``-`` in them: ``a/Q-1`` is no part of ``a/Q-1-B``. And where one
    magnet takes the name another gives up, each reference moves once."""
    (tmp_path / "devices").mkdir()
    power = tmp_path / "devices" / "power.yaml"
    power.write_text(
        "a/Q-1: {magnets: [a/Q-1]}\na/Q-1-B: {magnets: [a/Q-1-B]}\naa/Q-1: {magnets: [aa/Q-1]}\n"
        "a/Q-2: {magnets: [a/Q-2]}\n"
    )
    assert rename_references(tmp_path, {"a/Q-1": "a/Q-2", "a/Q-2": "a/Q-1"}) == [power]
    assert power.read_text() == (
        "a/Q-2: {magnets: [a/Q-2]}\na/Q-1-B: {magnets: [a/Q-1-B]}\naa/Q-1: {magnets: [aa/Q-1]}\n"
        "a/Q-1: {magnets: [a/Q-1]}\n"
    )
    before = power.read_bytes()
    assert rename_references(tmp_path, {}) == [] and power.read_bytes() == before


def test_bpms_whose_names_have_dashes_are_listed_once_and_in_order(tmp_path):
    (tmp_path / "devices").mkdir()
    path = tmp_path / "devices" / "diagnostics.yaml"
    path.write_text("bpms:\n  - pre-gun/bpm-1\n  - {at: pre-gun/bpm-2, unit: um}\n  - ring/BPM_1\n")
    branches = ["pre-gun", "ring"]
    assert add_bpms(tmp_path, ["pre-gun/bpm-1", "pre-gun/bpm-2"], branches) is None  # listed already
    assert add_bpms(tmp_path, ["pre-gun/bpm-3"], branches) == path
    assert path.read_text().splitlines()[-2:] == ["  - pre-gun/bpm-3", "  - ring/BPM_1"]


def test_a_route_may_store_its_beam_in_a_ring(folder):
    from eicvibe.store.machine import ROUTES_FILE, write_routes

    stored = {"branches": ["injection", "ring", "extraction"], "stored": ["ring"]}
    write_routes(folder, {"transfer": stored, "fill": ["injection", "ring"]})
    assert (
        "transfer: {branches: [injection, ring, extraction], stored: [ring]}"
        in (folder / ROUTES_FILE).read_text()
    )
    routes = {r.name: r for r in load_machine(folder).routes}
    ring = load_machine(folder).lattice.layout("ring").id
    assert routes["transfer"].stored == (ring,) and routes["fill"].stored == ()
    (folder / ROUTES_FILE).write_text(
        "routes:\n  transfer: {branches: [injection, ring, extraction], stored: [injection]}\n"
    )
    with pytest.raises(FileError, match="injection is a line; only a ring stores a beam"):
        load_machine(folder)


def test_values_become_the_design_in_place(tmp_path):
    from eicvibe.store import set_design

    b = LatticeBuilder("small", ids=SequentialIds())
    b.define("BEG", "BeginningEle", ReferenceP={"species_ref": "electron", "pc_ref": 1e9})
    b.define("Q", "Quadrupole", length=0.5, MagneticMultipoleP={"Kn1": 0.5})
    b.define("QM", "Quadrupole", length=0.3, MagneticMultipoleP={"Kn1": -0.8})
    b.define("D", "Drift", length=1.0)
    b.add_branch("a", "linac", ["BEG", "Q", "D", "QM", "D", "Q"])
    b.set_overrides(("a", "Q_2"), MagneticMultipoleP={"Kn1": 0.55})
    write_machine(tmp_path, b.build())
    lattice = load_lattice(tmp_path)
    path = tmp_path / "lattice" / "a.yaml"
    path.write_text(path.read_text() + "# a note someone wrote\n")
    before = path.read_text().splitlines()
    qm = lattice.placement("QM_1", branch="a")
    assert set_design(tmp_path, {(qm.id, "MagneticMultipoleP.Kn1"): -1.25}, lattice) == [
        "a/QM_1 MagneticMultipoleP.Kn1: -0.8 -> -1.25"
    ]
    after = path.read_text().splitlines()
    changed = [line for line, old in zip(after, before, strict=True) if line != old]
    assert changed == [
        "  QM: {kind: Quadrupole, length: 0.3, MagneticMultipoleP: {Kn1: -1.25}}"
    ]  # the note kept
    assert load_lattice(tmp_path).placement(qm.id).element.MagneticMultipoleP.Kn1 == -1.25
    assert set_design(tmp_path, {(qm.id, "MagneticMultipoleP.Kn1"): -1.25}) == []  # nothing to change
    q1, q2 = (lattice.placement(n, branch="a").id for n in ("Q_1", "Q_2"))
    with pytest.raises(ValueError, match="Q is placed 2 times; setting it would change them all"):
        set_design(tmp_path, {(q1, "MagneticMultipoleP.Kn1"): 1.0})
    with pytest.raises(ValueError, match="overrides MagneticMultipoleP.Kn1"):
        set_design(tmp_path, {(q2, "MagneticMultipoleP.Kn1"): 1.0})


def test_values_become_the_design_in_memory_too():
    from eicvibe.domain.lattice import with_design

    b = LatticeBuilder("small", ids=SequentialIds())
    b.define("BEG", "BeginningEle", ReferenceP={"species_ref": "electron", "pc_ref": 1e9})
    b.define("Q", "Quadrupole", length=0.5, MagneticMultipoleP={"Kn1": 0.5})
    b.define("QM", "Quadrupole", length=0.3, MagneticMultipoleP={"Kn1": -0.8})
    b.add_branch("a", "linac", ["BEG", "Q", "QM", "Q"])
    lattice = b.build()
    qm, q1 = (lattice.placement(n, branch="a") for n in ("QM_1", "Q_1"))
    designed = with_design(lattice, {(qm.id, "MagneticMultipoleP.Kn1"): -1.25})
    assert designed.placement(qm.id).element.MagneticMultipoleP.Kn1 == -1.25
    assert [p.id for p in designed.layout("a").placements] == [p.id for p in lattice.layout("a").placements]
    with pytest.raises(ValueError, match="placed 2 times"):
        with_design(lattice, {(q1.id, "MagneticMultipoleP.Kn1"): 1.0})


def test_a_route_may_go_round_a_ring_and_be_accelerated_in_it(folder):
    from eicvibe.store.machine import ROUTES_FILE, write_routes_file

    route = {"branches": ["injection", "ring", "extraction"], "turns": {"ring": 2}}
    write_routes_file(folder / ROUTES_FILE, {"transfer": route})
    assert (
        "transfer: {branches: [injection, ring, extraction], turns: {ring: 2}}"
        in (folder / ROUTES_FILE).read_text()
    )
    [transfer] = load_machine(folder).routes
    ring = load_machine(folder).lattice.layout("ring").id
    assert transfer.turns_in(ring) == 2 and transfer.accelerated == ()
    (folder / ROUTES_FILE).write_text(
        "routes:\n  transfer: {branches: [injection, ring], turns: {ring: two}}\n"
    )
    with pytest.raises(FileError, match="whole number"):
        load_machine(folder)


def test_supplies_take_transfer_functions_and_limits_in_place(folder):
    from eicvibe.domain.machine import PolynomialTransfer
    from eicvibe.domain.machine.power import CalibrationSource
    from eicvibe.store.device_files import set_supplies

    power = folder / "devices" / "power.yaml"
    before = power.read_text()
    machine = load_machine(folder)
    string = next(s for s in machine.description.supplies if len(s.circuits[0].magnets) > 1)
    corrector = next(s for s in machine.description.supplies if len(s.circuits) == 2)
    design = PolynomialTransfer(coefficients=(0.0, 0.0628), field_unit="T/m", source=CalibrationSource.DESIGN)
    set_supplies(
        folder,
        {"quadrupole-10-turns": (design, "10 turns a pole, 2 cm bore")},
        {(string.key, None): ("quadrupole-10-turns", (0.0, 150.0))},
    )
    after = power.read_text()
    spec = "{kind: polynomial, coefficients: [0.0, 0.0628], field_unit: T/m, source: design}"
    assert f"quadrupole-10-turns: {spec}" in after
    assert "# 10 turns a pole, 2 cm bore" in after
    assert after.splitlines()[:8] == before.splitlines()[:8]  # its header, as people wrote it
    machine = load_machine(folder)
    [circuit] = next(s for s in machine.description.supplies if s.key == string.key).circuits
    assert circuit.limits == (0.0, 150.0) and circuit.magnets[0].transfer == design
    with pytest.raises(FileError, match="has no circuit x"):
        set_supplies(folder, {}, {(corrector.key, "x"): ("quadrupole-10-turns", (-1.0, 1.0))})
    with pytest.raises(FileError, match="no transfer function 'missing'"):
        set_supplies(folder, {}, {(string.key, None): ("missing", (0.0, 1.0))})


def test_a_route_may_be_run_in_an_operating_mode(folder):
    from eicvibe.store import mode_names, mode_values, update_settings
    from eicvibe.store.machine import write_routes

    def problems():
        return [p for p in check_machine(folder) if p.startswith("settings: ")]

    route = {"branches": ["injection", "ring", "extraction"], "mode": "hot"}
    text = write_routes(folder, {"transfer": route, "fill": ["injection", "ring"]}).read_text()
    assert "transfer: {branches: [injection, ring, extraction], mode: hot}" in text
    assert {r.name: r.mode for r in load_machine(folder).routes} == {"transfer": "hot", "fill": None}
    assert problems() == ["settings: route transfer is run in mode hot, which has no settings/hot.yaml"]
    lattice = load_lattice(folder)
    with pytest.raises(ValueError, match="no operating mode hot in .*modes: none"):
        mode_values(folder, "hot", lattice)

    ring, k1 = lattice.layout("ring").placements, "MagneticMultipoleP.Kn1"
    qf, qd = ([p.id for p in ring if p.definition.name == name] for name in ("QF", "QD"))  # two strings

    def write(ids, value, description):
        write_settings(folder, "hot", [Setting(i, k1, value) for i in ids], lattice, description)

    write(qf, 0.41, "QF up.")
    assert mode_names(folder) == ["hot"] and problems() == []
    assert mode_values(folder, "hot", lattice) == {(i, k1): 0.41 for i in qf}
    assert mode_values(folder, None, lattice) == {}
    # A tool puts its values in beside what people wrote, comments and all.
    path = folder / "settings" / "hot.yaml"
    path.write_text(path.read_text().replace("0.41}", "0.41}   # measured", 1))
    down = [Setting(i, k1, -0.39) for i in qd]
    update_settings(folder, "hot", down, lattice, "unused", source={"path": "x.bmad"})
    assert mode_values(folder, "hot", lattice) == {(i, k1): 0.41 for i in qf} | {(i, k1): -0.39 for i in qd}
    text = path.read_text()
    assert "# measured" in text and "QF up." in text and "x.bmad" in text and "unused" not in text
    # What the supplies cannot give, as for the design: magnets of a string apart, or the wrong polarity.
    write(qf[:1], 0.42, "One of a string.")
    [problem] = problems()
    assert problem.startswith("settings: hot: ") and "but a string carries one current" in problem
    write(qf, -0.41, "QF turned round.")
    assert problems() and all("for its value in this mode, beyond" in p for p in problems())
    # The name `design` means the lattice's own settings.
    path.rename(folder / "settings" / "design.yaml")
    assert any(p.startswith("settings: design: the name means the lattice's own") for p in problems())
