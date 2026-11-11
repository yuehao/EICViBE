"""A design matched by its recipe's steps (``match:`` in import.yaml, ADR 0020), on the toy accumulator."""

import pytest

pytest.importorskip("scipy")
pytest.importorskip("xtrack")

from eicvibe.engines import engine, machine_optics  # noqa: E402
from eicvibe.importers.matching import match_design, match_report  # noqa: E402
from eicvibe.store.recipe import Matching  # noqa: E402
from tests.virtual.accumulator import accumulator, route  # noqa: E402


def steps(*stretches, vary=({"stretch": "inj"},)) -> Matching:
    """One step; the toy line's two quadrupoles may change sign (``keep_signs: false``)."""
    return Matching.model_validate(
        {"keep_signs": False, "steps": [{"name": "into", "vary": list(vary), "stretches": list(stretches)}]}
    )


def test_a_line_is_matched_into_the_ring_it_lands_in():
    lattice = accumulator()
    matching = steps(
        {"name": "inj", "route": "fill", "branch": "inj", "target": {"periodic": ["beta_x", "alpha_x"]}}
    )
    found = match_design(lattice, matching, {"fill": route(lattice)})
    assert found.success and len(found.values) == 2  # its two quadrupoles
    assert set(found.left) == {"inj"}  # its target left the dispersion out: what is left of it is said
    assert any("left where inj lands" in line for line in match_report(found, lattice))
    # Its end has the ring's periodic beta and alpha where its beam lands (the septum's exit).
    ring = machine_optics(engine("xsuite"), lattice)[lattice.layout("ring").id]
    ids = [p.id for p in lattice.layout("ring").placements]
    landing = ids.index(route(lattice).segments[1].start)
    periodic = ring.start if landing == 0 else ring.at(ids[landing - 1])
    end = found.steps["into"].stretches["inj"].after
    assert (end.beta_x, end.alpha_x) == pytest.approx((periodic.beta_x, periodic.alpha_x), rel=1e-2, abs=1e-2)


def test_a_stretch_that_starts_nowhere_says_so():
    lattice = accumulator()
    matching = steps(
        {"name": "inj", "route": "fill", "branch": "inj", "after": "Q1_1", "target": {"periodic": ["beta_x"]}}
    )
    with pytest.raises(ValueError, match="stretch inj needs a `start`"):
        match_design(lattice, matching, {"fill": route(lattice)})
    with pytest.raises(ValueError, match="no route 'other'"):
        match_design(
            lattice, steps({"name": "inj", "route": "other", "branch": "inj"}), {"fill": route(lattice)}
        )
