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


IMPOSSIBLE = """\
format: eicvibe-import 1
name: accumulator
branches: {inj: {file: inj.madx}}
match:
  keep_signs: false
  steps:
    - name: into
      vary: [inj/Q1_1]
      stretches:
        - name: inj
          route: fill
          branch: inj
          target: {periodic: [beta_x, alpha_x, beta_y, alpha_y]}
"""


def test_a_match_that_fails_is_not_written(tmp_path, capsys, monkeypatch):
    """One quadrupole cannot meet four targets: the strengths found are shown, and refused by
    ``--match``, by a first import and by ``--write``; a comparison only says so."""
    from eicvibe.importers import machine as importing
    from eicvibe.store import is_machine, write_machine
    from eicvibe.store.cli import main

    lattice = accumulator()
    folder, new = tmp_path / "machine", tmp_path / "new"
    write_machine(folder, lattice)
    new.mkdir()
    for where in (folder, new):
        (where / "import.yaml").write_text(IMPOSSIBLE)
        (where / "routes.yaml").write_text("routes:\n  fill: {branches: [inj, ring, ext], stored: [ring]}\n")

    def contents(where):
        return {p: p.read_bytes() for p in where.rglob("*") if p.is_file()}

    before = contents(folder), contents(new)
    assembled = importing.Assembled(lattice, (), {}, "none")
    monkeypatch.setattr(importing, "assemble", lambda *_, **__: assembled)
    for command in (["--match"], ["--write"], []):
        assert main(["import", str(folder), *command]) == 1, command
        said = capsys.readouterr()
        assert "NOT MATCHED within tolerance" in said.out, command
        assert "the match did not reach its targets" in said.out + said.err, command
    assert main(["import", str(new)]) == 1 and "--no-match" in capsys.readouterr().err
    assert not is_machine(new) and (contents(folder), contents(new)) == before
    assert main(["import", str(new), "--no-match"]) == 0 and is_machine(new)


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


def test_a_step_may_change_the_lattice_and_keep_the_optics_the_steps_before_gave():
    """A drift lengthened after the line is matched: the quadrupoles before its end give it the optics
    it ended with before (``unchanged``), so what lies beyond is as it was; the change stays."""
    from eicvibe.domain.lattice import LatticeBuilder

    b = LatticeBuilder.from_lattice(accumulator())
    b.define("DI", "Drift", length=0.2)
    b.insert("inj", "DI", before="Q1_1")
    lattice = b.build()
    into = {"name": "inj", "route": "fill", "branch": "inj"}
    matching = Matching.model_validate(
        {
            "keep_signs": False,
            "steps": [
                {
                    "name": "into",
                    "vary": [{"stretch": "inj"}],
                    "stretches": [into | {"target": {"periodic": ["beta_x", "alpha_x"]}}],
                },
                {
                    "name": "longer",
                    "elements": {"DI": {"length": 0.5}},
                    "vary": [{"stretch": "inj"}],
                    "stretches": [into | {"target": {"unchanged": ["beta_x", "alpha_x"]}}],
                },
            ],
        }
    )
    found = match_design(lattice, matching, {"fill": route(lattice)})
    assert found.success and found.changed == ("longer",)
    assert next(e for e in found.lattice.elements if e.name == "DI").length == 0.5
    assert next(e for e in lattice.elements if e.name == "DI").length == 0.2  # the lattice given is kept
    before, after = (found.steps[s].stretches["inj"].after for s in ("into", "longer"))
    # Two targets, two quadrupoles: met exactly, not only within the match's tolerance.
    assert (after.beta_x, after.alpha_x) == pytest.approx((before.beta_x, before.alpha_x), rel=1e-7, abs=1e-7)
    assert found.steps["longer"].values != found.steps["into"].values
    assert found.steps["longer"].stretches["inj"].bmag_before[0] > 1 + 1e-4  # the drift mismatched it


def test_a_line_is_matched_to_given_optics():
    """An interface other lines are matched to: a new line before it must end with those optics."""
    from pydantic import ValidationError

    lattice = accumulator()
    into = {"name": "inj", "route": "fill", "branch": "inj"}
    given = {"beta_x": 6.0, "alpha_x": -0.5}
    found = match_design(lattice, steps(into | {"target": {"optics": given}}), {"fill": route(lattice)})
    end = found.steps["into"].stretches["inj"].after
    assert found.success and (end.beta_x, end.alpha_x) == pytest.approx((6.0, -0.5), rel=1e-7)
    assert found.left == {}  # no ring's dispersion to compare it with
    for wrong in ({"optics": {}}, {"optics": {"tune": 0.2}}, {"optics": given, "periodic": ["beta_x"]}):
        with pytest.raises(ValidationError):
            steps(into | {"target": wrong})


def test_an_unchanged_target_needs_its_step_to_change_the_lattice():
    from pydantic import ValidationError

    lattice = accumulator()
    unchanged = {"name": "inj", "route": "fill", "branch": "inj", "target": {"unchanged": ["beta_x"]}}
    with pytest.raises(ValueError, match="`unchanged` target needs its step to change the lattice"):
        match_design(lattice, steps(unchanged), {"fill": route(lattice)})
    with pytest.raises(ValidationError, match="a target is"):
        steps(unchanged | {"target": {"unchanged": ["beta_x"], "periodic": ["beta_x"]}})
    step = {"name": "into", "elements": {"NONE": {"length": 1.0}}, "vary": [{"stretch": "inj"}]}
    nothing = Matching.model_validate({"steps": [step | {"stretches": [unchanged]}]})
    with pytest.raises(ValueError, match="match: step into: elements: 'NONE' matches no element"):
        match_design(lattice, nothing, {"fill": route(lattice)})
