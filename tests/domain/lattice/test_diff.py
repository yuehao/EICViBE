import itertools

from eicvibe.domain.lattice import ChangeKind, LatticeBuilder, SequentialIds, adopt_ids, diff


def test_identical_revisions_have_no_changes(machine):
    assert diff(machine, machine) == ()


def test_insertion_and_rename_do_not_misattach(fodo):
    """Roadmap acceptance: renaming or inserting keeps identities distinct from positions."""
    b = LatticeBuilder.from_lattice(fodo)
    b.define("BPM", "Instrument")
    inserted = b.insert("cell", "BPM", before="QF_1")
    b.update_occurrence(("cell", "QD_1"), name="QD_A")
    changes = diff(fodo, b.build())
    assert [(c.kind, c.entity, c.field) for c in changes] == [
        (ChangeKind.ADDED, "element", ""),
        (ChangeKind.ADDED, "occurrence", ""),
        (ChangeKind.MODIFIED, "occurrence", "name"),
    ]
    assert changes[1].id == inserted and changes[1].new == "cell/BPM_1"
    assert (changes[2].old, changes[2].new) == ("QD_1", "QD_A")


def test_parameter_and_override_changes(fodo):
    b = LatticeBuilder.from_lattice(fodo)
    b.update_element("QF", MagneticMultipoleP={"Kn1": 1.25}, ApertureP={})
    b.set_overrides(("cell", "QD_1"), BodyShiftP={"x_offset": 1e-4})
    changes = {(c.entity, c.field): (c.old, c.new) for c in diff(fodo, b.build())}
    assert changes == {
        ("element", "MagneticMultipoleP.Kn1"): (1.2, 1.25),
        ("occurrence", "overrides.BodyShiftP.x_offset"): (None, 1e-4),
    }


def test_tracking_settings_are_compared_per_setting(fodo):
    b = LatticeBuilder.from_lattice(fodo)
    b.update_element("QF", TrackingP={"xsuite": {"num_steps": 4}})
    tracked = b.build()
    b.update_element("QF", TrackingP={"xsuite": {"num_steps": 8}})
    [change] = diff(tracked, b.build())
    assert (change.field, change.old, change.new) == ("TrackingP.xsuite.num_steps", 4, 8)
    [added] = diff(fodo, tracked)
    assert (added.field, added.old, added.new) == ("TrackingP.xsuite.num_steps", None, 4)


def test_group_removal_compares_against_defaults(fodo):
    b = LatticeBuilder.from_lattice(fodo)
    b.update_element("QF", MagneticMultipoleP=None)
    [change] = diff(fodo, b.build())
    assert (change.field, change.old, change.new) == ("MagneticMultipoleP.Kn1", 1.2, 0.0)


def test_reordering_is_reported_once(fodo):
    b = LatticeBuilder.from_lattice(fodo)
    qf = b.build().placement("QF_1", branch="cell")
    b.remove(qf.id)
    b.append("cell", "QF", name="QF_1")
    changes = diff(fodo, b.build())
    kinds = sorted((c.entity, c.kind.value) for c in changes)
    assert kinds == [("occurrence", "added"), ("occurrence", "removed")]

    moved = LatticeBuilder.from_lattice(fodo)
    moved.update_element("D", length=2.0)
    assert diff(fodo, moved.build()) == ()


def test_fork_and_component_changes(machine):
    b = LatticeBuilder.from_lattice(machine)
    b.remove(("ring", "fork_ring_to_extraction"))
    b.add_fork("ring", "extraction", after="Q_2", name="fork_ring_to_extraction")
    changes = diff(machine, b.build())
    assert {(c.entity, c.kind.value) for c in changes} == {("occurrence", "added"), ("occurrence", "removed")}
    assert str(changes[0]).startswith("occurrence")


def test_a_reimport_keeps_the_identity_of_what_it_only_renamed(fodo):
    """A magnet that a design file now names properly keeps its id, so its devices stay attached."""
    n = itertools.count()
    b = LatticeBuilder("fodo", ids=lambda prefix: f"{prefix}_new{next(n)}")  # fresh ids, as an import gives
    b.define("QF_MAIN", "Quadrupole", length=0.5, MagneticMultipoleP={"Kn1": 1.2}, tags=["QUAD"])
    b.define("QD", "Quadrupole", length=0.5, MagneticMultipoleP={"Kn1": -1.2}, tags=["QUAD"])
    b.define("D", "Drift", length=2.0)
    b.add_branch("cell", "periodic", ["QF_MAIN", "D", "QD", "D"])
    fresh = b.build()
    qf = fodo.placement("QF_1", branch="cell")
    assert adopt_ids(fresh, fodo).placement("QF_MAIN_1", branch="cell").id != qf.id
    renamed = adopt_ids(fresh, fodo, {("cell", "QF_MAIN_1"): "QF_1"})
    assert renamed.placement("QF_MAIN_1", branch="cell").id == qf.id
    assert sorted((c.entity, c.field, c.old, c.new) for c in diff(fodo, renamed)) == [
        ("element", "name", "QF", "QF_MAIN"),
        ("occurrence", "name", "QF_1", "QF_MAIN_1"),
    ]


def test_a_renumbered_line_keeps_each_magnets_identity_and_not_its_old_names():
    """A magnet added in the middle takes a name, and those after it the next ones: each keeps its id and
    its definition's, and the new one is new, though its name was another's."""

    def line(names):
        b = LatticeBuilder("line", ids=SequentialIds())
        for name in names:
            b.define(name, "Kicker", length=0.2)
        b.add_branch("line", "linac", names)
        return b.build()

    old, new = line(["C1", "C2", "C3"]), line(["C1", "C2", "C3", "C4"])
    was = {"C3_1": "C2_1", "C4_1": "C3_1"}  # C2 is the one added
    adopted = adopt_ids(new, old, {("line", name): before for name, before in was.items()})

    def ids(lattice):
        return {p.name: p.id for p in lattice.layout("line").placements}

    kept, now = ids(old), ids(adopted)
    assert (now["C1_1"], now["C3_1"], now["C4_1"]) == (kept["C1_1"], kept["C2_1"], kept["C3_1"])
    assert now["C2_1"] not in kept.values()
    assert len({e.id for e in adopted.elements}) == 4 and len(set(now.values())) == 4
    # By name alone, each would have been its neighbour.
    assert ids(adopt_ids(new, old))["C2_1"] == kept["C2_1"]


def test_a_new_entity_never_takes_an_id_the_old_revision_used(fodo):
    """Fresh ids follow the order an import makes things in, so an element made first shifts every
    later id onto one the old revision gave something else: the new element gets another id rather
    than that one's identity (and its devices), and what was there keeps its own."""
    b = LatticeBuilder("fodo", ids=SequentialIds())
    b.define("BPM", "Instrument")  # made first: it takes the id QF had
    b.define("QF", "Quadrupole", length=0.5, MagneticMultipoleP={"Kn1": 1.2}, tags=["QUAD"])
    b.define("QD", "Quadrupole", length=0.5, MagneticMultipoleP={"Kn1": -1.2}, tags=["QUAD"])
    b.define("D", "Drift", length=2.0)
    b.add_branch("cell", "periodic", ["BPM", "QF", "D", "QD", "D"])
    fresh = b.build()
    assert fresh.element("BPM").id == fodo.element("QF").id  # the clash adopt_ids must undo
    adopted = adopt_ids(fresh, fodo)
    for name in ("QF_1", "D_1", "QD_1", "D_2"):
        assert adopted.placement(name, branch="cell").id == fodo.placement(name, branch="cell").id
    old_ids = {e.id for e in fodo.elements} | {p.id for p in fodo.layout("cell").placements}
    assert adopted.element("BPM").id not in old_ids
    assert adopted.placement("BPM_1", branch="cell").id not in old_ids
    assert sorted((c.kind.value, c.entity) for c in diff(fodo, adopted)) == [
        ("added", "element"),
        ("added", "occurrence"),
    ]
