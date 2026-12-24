"""Delivered beams (ADR 0012): particles carried to other optics."""

import numpy as np
import pytest

from eicvibe.domain.lattice.parameters import TwissP
from eicvibe.store.beams import with_optics


def bunch(n=4000):
    """A bunch with tails, off its axis, its position and momentum going with delta."""
    rng = np.random.default_rng(5)
    u = rng.standard_t(6, (n, 6)) * [1e-3, 8e-5, 7e-4, 5e-5, 9e-4, 2e-3]
    u[:, 1] += 0.06 * u[:, 0]
    u[:, 3] -= 0.03 * u[:, 2]
    u[:, 0] += 0.02 * u[:, 5]
    return u + [1e-4, -2e-5, 3e-5, 0.0, 0.0, 1e-4]


def optics(p):
    """Emittance, beta, alpha, dispersion and its slope of each plane, delta's part taken out."""
    c = p - p.mean(axis=0)
    d = c[:, 5]
    out = []
    for i in (0, 2):
        eta = c[:, i : i + 2].T @ d / (d @ d)
        x, px = (c[:, i : i + 2] - np.outer(d, eta)).T
        e = np.sqrt(np.mean(x * x) * np.mean(px * px) - np.mean(x * px) ** 2)
        out.append((e, np.mean(x * x) / e, -np.mean(x * px) / e, *eta))
    return np.array(out)


def test_a_beam_carried_to_other_optics_has_them_and_keeps_its_emittances_and_length():
    before = bunch()
    kept = before.copy()
    wanted = TwissP(beta_a=1.97, alpha_a=0.38, beta_b=8.93, alpha_b=-1.47, eta_x=0.0165, etap_x=-0.011)
    after = with_optics(before, wanted)
    x, y = optics(after)
    assert x[1:] == pytest.approx([1.97, 0.38, 0.0165, -0.011], rel=1e-9)
    assert y[1:] == pytest.approx([8.93, -1.47, 0.0, 0.0], rel=1e-9, abs=1e-12)
    assert (x[0], y[0]) == pytest.approx(optics(before)[:, 0], rel=1e-9)
    assert after.mean(axis=0) == pytest.approx(before.mean(axis=0), abs=1e-15)
    assert after[:, 4:] == pytest.approx(before[:, 4:], abs=1e-15)
    assert np.array_equal(before, kept)  # the particles given are not changed
    # Carried to the optics it has, it is itself.
    own = {
        f"{k}_{m}": optics(before)[i, j] for i, m in enumerate("ab") for j, k in ((1, "beta"), (2, "alpha"))
    }
    own |= {
        f"{k}_{m}": optics(before)[i, j] for i, m in enumerate("xy") for j, k in ((3, "eta"), (4, "etap"))
    }
    assert with_optics(before, TwissP(**own)) == pytest.approx(before, abs=1e-12)


def test_particles_on_one_point_have_no_optics():
    with pytest.raises(ValueError, match="no emittance"):
        with_optics(np.zeros((3, 6)), TwissP(beta_a=1.0, beta_b=1.0))
