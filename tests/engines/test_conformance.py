"""What every engine must do (ADR 0006): one standard, the same for Xsuite, TrackPad and any engine to come.

Each test runs for every registered engine (``ENGINES``) that is installed here, against
references that do not come from an engine: a ring and a line of FODO cells of thick
quadrupoles and drifts, whose optics the transfer matrices give exactly, and the
contract's own conventions (a positive Kn0L deflects toward -x, a positive Ks0L toward
+y; a session updated in place is the session opened with those values; a ramp leaves
the settings at its end; a reference momentum that moves as a cavity gives the energy keeps the
bunch on it and damps its betatron action as 1/p). An engine joins ``ENGINES`` when it passes.
Comparisons of engines with each other, and with MAD-X, are in the engines' own tests.
"""

import math

import numpy as np
import pytest

from eicvibe.diagnostics.analysis import tune_of
from eicvibe.domain.lattice import LatticeBuilder, SequentialIds
from eicvibe.engines import ENGINES, EngineAdapter, EngineSession, engine
from eicvibe.engines.adapter import rereferenced
from eicvibe.engines.contracts import (
    Effect,
    EngineUnavailable,
    Fidelity,
    OpticsRequest,
    Options,
    OrbitRequest,
    Ramp,
    TrackRequest,
    TwissInit,
    UnsupportedRequest,
)
from eicvibe.engines.convert import C_LIGHT
from eicvibe.engines.model import SETTINGS

PRECISE = Options(fidelity=Fidelity.PRECISE)
SIX = Options(fidelity=Fidelity.PRECISE, effects=frozenset({Effect.LONGITUDINAL}))
CELLS = 6
L_QUAD, K1, L_DRIFT = 0.5, 0.7, 2.0
KICK = 1e-5


# -- the reference: FODO cells, exactly ------------------------------------------------------------


def quad(k: float, length: float) -> np.ndarray:
    if k > 0:
        w = math.sqrt(k)
        return np.array(
            [
                [math.cos(w * length), math.sin(w * length) / w],
                [-w * math.sin(w * length), math.cos(w * length)],
            ]
        )
    w = math.sqrt(-k)
    return np.array(
        [
            [math.cosh(w * length), math.sinh(w * length) / w],
            [w * math.sinh(w * length), math.cosh(w * length)],
        ]
    )


def drift(length: float) -> np.ndarray:
    return np.array([[1.0, length], [0.0, 1.0]])


def cell(plane: str) -> np.ndarray:
    """A cell's matrix, QF first: horizontally focusing then defocusing, vertically the other way."""
    k = K1 if plane == "x" else -K1
    return drift(L_DRIFT) @ quad(-k, L_QUAD) @ drift(L_DRIFT) @ quad(k, L_QUAD)


def periodic(plane: str) -> tuple[float, float, float]:
    """A cell's phase advance (rad), and beta and alpha where it starts."""
    m = cell(plane)
    mu = math.acos(0.5 * np.trace(m))
    if m[0, 1] < 0:
        mu = 2 * math.pi - mu
    return mu, m[0, 1] / math.sin(mu), (m[0, 0] - m[1, 1]) / (2 * math.sin(mu))


@pytest.fixture(scope="module")
def fodo():
    """A ring and a line of the same cells; a corrector and a marker in the first cell."""
    b = LatticeBuilder("conformance", ids=SequentialIds())
    b.define("BEG", "BeginningEle", ReferenceP={"species_ref": "electron", "pc_ref": 1e9})
    b.define("QF", "Quadrupole", length=L_QUAD, MagneticMultipoleP={"Kn1": K1})
    b.define("QD", "Quadrupole", length=L_QUAD, MagneticMultipoleP={"Kn1": -K1})
    b.define("D", "Drift", length=L_DRIFT)
    b.define("COR", "Kicker")
    b.define("MK", "Marker")
    first = ["QF", "D", "COR", "QD", "D", "MK"]
    rest = ["QF", "D", "QD", "D"] * (CELLS - 1)
    b.add_branch("ring", "periodic", ["BEG", *first, *rest])
    b.add_branch("line", "linac", ["BEG", *first, *rest])
    return b.build()


@pytest.fixture(scope="module", params=list(ENGINES))
def name(request):
    candidate = engine(request.param)
    if not candidate.available():
        pytest.skip(f"{request.param} is not installed here")
    return request.param


@pytest.fixture(scope="module")
def ring(fodo, name):
    try:
        session = engine(name).open(fodo, fodo.layout("ring").id, PRECISE)
    except EngineUnavailable as error:
        pytest.skip(str(error))
    yield session
    session.close()


def occurrence(lattice, branch: str, name: str) -> str:
    return lattice.placement(name, branch=branch).id


# -- what an engine is -----------------------------------------------------------------------------


def test_an_engine_is_an_adapter_whose_sessions_check_requests_first(name, ring):
    adapter = engine(name)
    assert isinstance(adapter, EngineAdapter) and isinstance(ring, EngineSession)
    capabilities = adapter.capabilities()
    assert capabilities.engine == adapter.name == ring.engine == name
    assert capabilities.updatable <= SETTINGS  # it changes in place only what the contract allows


# -- the physics, against the matrices --------------------------------------------------------------


def test_a_ring_has_the_tunes_and_optics_the_matrices_give(fodo, ring):
    result = ring.optics(OpticsRequest(options=PRECISE))
    (mux, bx, ax), (muy, by, ay) = periodic("x"), periodic("y")
    assert (result.tune_x, result.tune_y) == pytest.approx(
        (CELLS * mux / (2 * math.pi), CELLS * muy / (2 * math.pi)), abs=1e-7
    )
    assert (result.start.beta_x, result.start.beta_y) == pytest.approx((bx, by), rel=1e-7)
    assert (result.start.alpha_x, result.start.alpha_y) == pytest.approx((ax, ay), abs=1e-7)
    assert max(abs(e) for e in result.eta_x) < 1e-9  # no bends, no dispersion
    assert result.s[-1] == pytest.approx(CELLS * 2 * (L_QUAD + L_DRIFT))


def test_a_line_carries_its_initial_optics_cell_after_cell(fodo, name):
    session = engine(name).open(fodo, fodo.layout("line").id, PRECISE)
    try:
        (mux, bx, ax), (muy, by, ay) = periodic("x"), periodic("y")
        initial = TwissInit(beta_x=bx, alpha_x=ax, beta_y=by, alpha_y=ay)
        result = session.optics(OpticsRequest(options=PRECISE, initial=initial))
        ends = [i for i, o in enumerate(result.occurrences) if fodo.placement(o).name.startswith("D_")][1::2]
        assert len(ends) == CELLS  # the second drift ends each cell
        for k, i in enumerate(ends, start=1):  # periodic optics come back at the end of every cell
            assert (result.beta_x[i], result.beta_y[i]) == pytest.approx((bx, by), rel=1e-7)
            assert result.mu_x[i] == pytest.approx(k * mux / (2 * math.pi), abs=1e-7)
            assert result.mu_y[i] == pytest.approx(k * muy / (2 * math.pi), abs=1e-7)
    finally:
        session.close()


def test_a_kick_moves_the_closed_orbit_as_linear_optics_predict(fodo, name, ring):
    """A positive Kn0L deflects toward -x, a positive Ks0L toward +y; the closed orbit follows
    x(s) = theta sqrt(beta beta_k) cos(|mu - mu_k| - pi Q) / (2 sin pi Q)."""
    cor = occurrence(fodo, "ring", "COR_1")
    optics = ring.optics(OpticsRequest(options=PRECISE))
    kicked = engine(name).open(
        fodo,
        fodo.layout("ring").id,
        PRECISE,
        {(cor, "MagneticMultipoleP.Kn0L"): KICK, (cor, "MagneticMultipoleP.Ks0L"): KICK},
    )
    try:
        orbit = kicked.orbit(OrbitRequest(options=PRECISE))
    finally:
        kicked.close()
    k = optics.occurrences.index(cor)
    for plane, theta in (("x", -KICK), ("y", +KICK)):
        beta, mu = (
            np.asarray(getattr(optics, f"beta_{plane}")),
            2 * math.pi * np.asarray(getattr(optics, f"mu_{plane}")),
        )
        q = getattr(optics, f"tune_{plane}")
        expected = (
            theta
            * np.sqrt(beta * beta[k])
            * np.cos(np.abs(mu - mu[k]) - math.pi * q)
            / (2 * math.sin(math.pi * q))
        )
        got = np.asarray(getattr(orbit, plane))
        assert np.max(np.abs(got - expected)) < 1e-4 * np.max(np.abs(expected)), plane


def test_a_misaligned_quadrupole_moves_the_beam_as_its_offset_pitch_and_yaw_predict(fodo, name):
    """BodyShiftP is about the body's centre, rotations right-handed (PALS): a yaw y_rot turns the
    exit towards +x, a pitch x_rot towards -y. In the body's frame the beam enters off its axis by
    the offset and half a length of the turned axis, at minus the axis's angle; the quadrupole's
    matrix takes it through, and the same, reversed, brings it back. Every setting changes in place."""
    qf = occurrence(fodo, "line", "QF_1")
    dx, dy, yaw, pitch = 2e-4, -1e-4, 3e-4, -2e-4
    half = L_QUAD / 2
    x = quad(K1, L_QUAD) @ np.array([-dx + yaw * half, -yaw]) + np.array([dx + yaw * half, yaw])
    y = quad(-K1, L_QUAD) @ np.array([-dy - pitch * half, pitch]) + np.array([dy - pitch * half, -pitch])
    values = {
        (qf, "BodyShiftP.x_offset"): dx,
        (qf, "BodyShiftP.y_offset"): dy,
        (qf, "BodyShiftP.y_rot"): yaw,
        (qf, "BodyShiftP.x_rot"): pitch,
    }
    request = OrbitRequest(options=PRECISE, initial=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    for opened in (values, {}):
        session = engine(name).open(fodo, fodo.layout("line").id, PRECISE, opened)
        try:
            if not opened:
                session.update(values)
            orbit = session.orbit(request)
        finally:
            session.close()
        k = orbit.occurrences.index(qf)
        got = np.array([orbit.x[k], orbit.px[k], orbit.y[k], orbit.py[k]])
        # First order in the angles: their squares (1e-7 of them) are what an exact rotation adds.
        assert got == pytest.approx(np.concatenate([x, y]), abs=1e-9), opened or "updated"


ANGLE, L_BEND = 0.05, 2.0


@pytest.fixture(scope="module", params=[ANGLE, -ANGLE])
def bend_line(request):
    """A line through one sector bend, between drifts: bending either way."""
    b = LatticeBuilder("bend", ids=SequentialIds())
    b.define("BEG", "BeginningEle", ReferenceP={"species_ref": "electron", "pc_ref": 1e9})
    b.define("B", "Bend", length=L_BEND, BendP={"angle_ref": request.param})
    b.define("D", "Drift", length=1.0)
    b.add_branch("line", "linac", ["BEG", "D", "B", "D"])
    return b.build(), request.param


def test_a_rolled_bend_kicks_the_beam_off_its_plane_and_the_reference_stays(bend_line, name):
    """A body's roll (z_rot) is a misalignment: the bend's field turns, its reference does not. A beam on
    the reference leaves at an angle of minus the bend's angle times sin(roll) vertically, half a
    length times that below it (the field's skew part, uniform along the bend); a turned reference
    (tilt_ref) would have carried it out of the plane and back, unkicked. Every setting changes in place."""
    lattice, angle = bend_line
    bend, roll = occurrence(lattice, "line", "B_1"), 1e-3
    values = {(bend, "BodyShiftP.z_rot"): roll}
    request = OrbitRequest(options=PRECISE, initial=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    for opened in (values, {}):
        session = engine(name).open(lattice, lattice.layout("line").id, PRECISE, opened)
        try:
            if not opened:
                session.update(values)
            orbit = session.orbit(request)
        finally:
            session.close()
        k = orbit.occurrences.index(bend)
        kick = -angle * math.sin(roll)
        # The field's skew part is uniform along the arc to O(angle^2): Xsuite turns the body about its
        # middle exactly (angle^2 / 24 less, 1e-4 here), TrackPad the field about the reference.
        assert (orbit.py[k], orbit.y[k]) == pytest.approx((kick, kick * L_BEND / 2), rel=2e-4), opened
        assert orbit.y[-1] == pytest.approx(orbit.y[k] + kick * 1.0, rel=2e-4)  # and drifts away after
        # In its plane it bends by cos(roll) of its angle: the beam leaves outside, by angle roll^2 / 2.
        bent = angle * (1 - math.cos(roll))
        assert (orbit.px[k], orbit.x[k]) == pytest.approx((bent, bent * L_BEND / 2), rel=2e-3)


def test_a_bends_field_set_to_zero_is_no_field(bend_line, name):
    """A setting of a bend's field states it, so 0 (its supply at 0 A) is no field and not the reference
    one it has while nothing sets it (ADR 0003): the beam goes straight on, as it nearly does at a
    millionth of the field. So for a session opened with it, updated to it, and ``Kn0L`` as ``Kn0``."""
    lattice, angle = bend_line
    bend = occurrence(lattice, "line", "B_1")
    request = OrbitRequest(options=PRECISE, initial=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def leaves(values, opened):
        """The beam's slope and offset where it leaves the bend."""
        session = engine(name).open(lattice, lattice.layout("line").id, PRECISE, values if opened else {})
        try:
            if not opened:
                session.update(values)
            orbit = session.orbit(request)
        finally:
            session.close()
        k = orbit.occurrences.index(bend)
        return orbit.px[k], orbit.x[k]

    assert leaves({}, True) == pytest.approx((0.0, 0.0), abs=1e-11)  # nothing sets it: on the reference
    for parameter, full in (("Kn0", angle / L_BEND), ("Kn0L", angle)):
        key = (bend, f"MagneticMultipoleP.{parameter}")
        for opened in (True, False):
            off, nearly = leaves({key: 0.0}, opened), leaves({key: 1e-6 * full}, opened)
            # Straight on, while the reference turns away by the bend's angle (and L angle / 2 by its end).
            assert off[0] == pytest.approx(math.sin(angle), rel=1e-9), (parameter, opened)
            assert off[1] == pytest.approx(L_BEND * angle / 2, rel=2e-3), (parameter, opened)
            assert off == pytest.approx(nearly, rel=3e-6), (parameter, opened)
            assert leaves({key: full}, opened) == pytest.approx((0.0, 0.0), abs=1e-11)


def test_a_bend_ramped_to_zero_field_ends_with_none(name):
    """A supply that ramps down to 0 A while a ring turns: the field goes down to none, not to a jump back
    to the reference field on the last turn."""
    b = LatticeBuilder("trimmed", ids=SequentialIds())
    b.define("BEG", "BeginningEle", ReferenceP={"species_ref": "electron", "pc_ref": 1e9})
    b.define("QF", "Quadrupole", length=0.5, MagneticMultipoleP={"Kn1": 0.5})
    b.define("QD", "Quadrupole", length=0.5, MagneticMultipoleP={"Kn1": -0.5})
    b.define("D", "Drift", length=1.0)
    b.define("MK", "Marker")
    b.define("B", "Bend", length=1.0, BendP={"angle_ref": 1e-4})
    b.add_branch("ring", "periodic", ["BEG", "QF", "D", "B", "D", "QD", "D", "D", "MK"])
    lattice = b.build()
    bend, mk = occurrence(lattice, "ring", "B_1"), occurrence(lattice, "ring", "MK_1")
    key, turns = (bend, "MagneticMultipoleP.Kn0"), 4

    def after(end):
        session = engine(name).open(lattice, lattice.layout("ring").id, PRECISE)
        try:
            ramp = Ramp({key: 1e-4}, {key: end}, np.linspace(0, 1, turns))
            beam = session.track_beam(np.zeros((1, 6)), turns, [mk], PRECISE, ramps=[ramp])
            again = session.track_beam(np.zeros((1, 6)), 1, [mk], PRECISE)
        finally:
            session.close()
        return np.append(beam.x[0], again.x[0])  # the ramp's turns, then a new beam at its end

    off, nearly = after(0.0), after(1e-10)
    assert abs(off[-1]) > 1e-5 and off == pytest.approx(nearly, rel=1e-4, abs=1e-12)


def test_an_update_in_place_is_the_session_opened_with_the_values(fodo, name, ring):
    qf = occurrence(fodo, "ring", "QF_1")
    values = {(qf, "MagneticMultipoleP.Kn1"): 1.05 * K1}
    fresh = engine(name).open(fodo, fodo.layout("ring").id, PRECISE, values)
    try:
        ring.update(values)
        updated, opened = (
            ring.optics(OpticsRequest(options=PRECISE)),
            fresh.optics(OpticsRequest(options=PRECISE)),
        )
        assert (updated.tune_x, updated.tune_y) == pytest.approx((opened.tune_x, opened.tune_y), abs=1e-12)
        assert updated.beta_x == pytest.approx(opened.beta_x, rel=1e-12)
    finally:
        ring.update({(qf, "MagneticMultipoleP.Kn1"): K1})
        fresh.close()


def test_tracking_turn_by_turn_shows_the_tune(fodo, ring):
    mk = occurrence(fodo, "ring", "MK_1")
    track = ring.track(
        TrackRequest(options=PRECISE, particles=((1e-4, 0, 1e-4, 0, 0, 0),), turns=512, observe=(mk,))
    )
    optics = ring.optics(OpticsRequest(options=PRECISE))
    for plane in ("x", "y"):
        signal = np.array([turn[0] for turn in getattr(track, plane)[0]])
        q = getattr(optics, f"tune_{plane}") % 1.0
        assert tune_of(signal) == pytest.approx(min(q, 1 - q), abs=2e-4)


def test_a_bunchs_centroids_are_its_particles_mean(fodo, ring):
    mk = occurrence(fodo, "ring", "MK_1")
    rng = np.random.default_rng(3)
    bunch = np.column_stack([rng.normal(0, 1e-4, 16) for _ in range(4)] + [np.zeros(16), np.zeros(16)])
    beam = ring.track_beam(bunch, 3, [mk], PRECISE)
    each = ring.track(
        TrackRequest(options=PRECISE, particles=tuple(map(tuple, bunch)), turns=3, observe=(mk,))
    )
    for plane in ("x", "y"):
        means = [np.mean(turn) for turn in getattr(each, plane)[0]]
        assert getattr(beam, plane)[0] == pytest.approx(means, abs=1e-12)
    assert list(beam.count[0]) == [16, 16, 16]


def test_a_ramp_moves_a_setting_turn_by_turn_and_leaves_it_at_its_end(fodo, name, ring):
    cor = occurrence(fodo, "ring", "COR_1")
    mk = occurrence(fodo, "ring", "MK_1")
    turns = 64
    ramp = Ramp(
        {(cor, "MagneticMultipoleP.Kn0L"): 0.0},
        {(cor, "MagneticMultipoleP.Kn0L"): KICK},
        np.linspace(0, 1, turns),
    )
    beam = ring.track_beam(np.zeros((1, 6)), turns, [mk], PRECISE, ramps=[ramp])
    assert (
        beam.x[0][0] == pytest.approx(0.0, abs=1e-15) and abs(beam.x[0][-1]) > 1e-7
    )  # the orbit moved as it ramped
    end = engine(name).open(fodo, fodo.layout("ring").id, PRECISE, {(cor, "MagneticMultipoleP.Kn0L"): KICK})
    try:
        assert ring.orbit(OrbitRequest(options=PRECISE)).x == pytest.approx(
            end.orbit(OrbitRequest(options=PRECISE)).x, abs=1e-15
        )
    finally:
        ring.update({(cor, "MagneticMultipoleP.Kn0L"): 0.0})
        end.close()


MASS, ENERGY, GAIN, VOLTAGE = 510998.95069, 1e9, 5e4, 1e6  # eV, eV, eV a turn, V


@pytest.fixture(scope="module")
def rf_ring():
    """The ring's cells with a thin cavity whose synchronous particle gains GAIN a turn (no bends: below
    transition, so the stable phase is asin(GAIN / VOLTAGE) from the zero crossing)."""
    b = LatticeBuilder("rf", ids=SequentialIds())
    pc = math.sqrt(ENERGY**2 - MASS**2)
    b.define("BEG", "BeginningEle", ReferenceP={"species_ref": "electron", "pc_ref": pc})
    b.define("QF", "Quadrupole", length=L_QUAD, MagneticMultipoleP={"Kn1": K1})
    b.define("QD", "Quadrupole", length=L_QUAD, MagneticMultipoleP={"Kn1": -K1})
    b.define("D", "Drift", length=L_DRIFT)
    rf = {
        "harmon": 10,
        "voltage": VOLTAGE,
        "phase": math.asin(GAIN / VOLTAGE),
        "zero_phase": "BELOW_TRANSITION",
    }
    b.define("CAV", "RFCavity", RFP=rf)
    b.add_branch("ring", "periodic", ["BEG", *(["QF", "D", "QD", "D"] * CELLS), "CAV"])
    return b.build()


def test_a_moving_reference_is_a_synchrotrons_ramp(name, rf_ring):
    turns = 200
    energy = ENERGY + GAIN * np.arange(turns)  # the reference rises as the cavity gives the energy
    momentum = np.sqrt(energy**2 - MASS**2)
    session = engine(name).open(rf_ring, "ring", SIX)
    try:
        # On the axis, and with a betatron amplitude (whose longer path slips it in phase: no bends, no
        # phase focusing; so its energy is not the reference's to the same precision).
        start = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1e-4, 0.0, 5e-5, 0.0, 0.0, 0.0]])
        moved = session.track_beam(start, turns, [], SIX, momentum=momentum)
        still = session.track_beam(start, turns, [], SIX, momentum=np.full(turns, momentum[0]))
        plain = session.track_beam(start, turns, [], SIX)
        optics = session.optics(OpticsRequest(options=PRECISE)).start
    finally:
        session.close()
    axis, final = np.asarray(moved.final)
    # It keeps up: after the last turn's cavity it is that turn's gain above that turn's reference.
    assert axis[5] == pytest.approx(GAIN / momentum[-1], rel=1e-5)

    def action(c, beta, alpha, i):  # the Courant-Snyder invariant at the ring's start
        x, p = c[i], c[i + 1]
        return ((1 + alpha**2) / beta) * x * x + 2 * alpha * x * p + beta * p * p

    for i, beta, alpha in ((0, optics.beta_x, optics.alpha_x), (2, optics.beta_y, optics.alpha_y)):
        ratio = action(final, beta, alpha, i) / action(start[1], beta, alpha, i)
        assert ratio == pytest.approx(momentum[0] / momentum[-1], abs=2e-4)  # adiabatic damping: 1 - 1 %
    assert np.asarray(still.final) == pytest.approx(np.asarray(plain.final), abs=1e-15)


def proton_ring(energy: float):
    """The RF ring's cells with protons at a total ``energy``: its harmonic-10 cavity's frequency is 10
    revolutions' at their speed (beta 0.623 at 1.2 GeV, 0.951 at 3 GeV)."""
    from eicvibe.domain.lattice import SPECIES

    mass = SPECIES["proton"].mass
    b = LatticeBuilder("rf-p", ids=SequentialIds())
    b.define(
        "BEG", "BeginningEle", ReferenceP={"species_ref": "proton", "pc_ref": math.sqrt(energy**2 - mass**2)}
    )
    b.define("QF", "Quadrupole", length=L_QUAD, MagneticMultipoleP={"Kn1": K1})
    b.define("QD", "Quadrupole", length=L_QUAD, MagneticMultipoleP={"Kn1": -K1})
    b.define("D", "Drift", length=L_DRIFT)
    rf = {
        "harmon": 10,
        "voltage": VOLTAGE,
        "phase": math.asin(GAIN / VOLTAGE),
        "zero_phase": "BELOW_TRANSITION",
    }
    b.define("CAV", "RFCavity", RFP=rf)
    b.add_branch("ring", "periodic", ["BEG", *(["QF", "D", "QD", "D"] * CELLS), "CAV"])
    return b.build(), mass


def test_a_slow_beams_cavity_follows_its_speed(name):
    """A moving reference's cavity keeps its harmonic number: its frequency follows the revolution's,
    beta c / L. A turn of a ring built for protons at 1.2 GeV, its reference moved to 3 GeV, is a turn of
    the ring built at 3 GeV: a particle 0.3 m from the reference (a tenth of the RF wavelength) gets the
    same kick. At the frequency it was built with, the RF's wavelength would be 53 % too long."""
    slow, mass = proton_ring(1.2e9)
    fast, _ = proton_ring(3e9)
    momentum = np.array([math.sqrt(3e9**2 - mass**2)])
    start = np.array([[1e-4, 0.0, 0.0, 0.0, 0.3, 1e-3], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    session, there = engine(name).open(slow, "ring", SIX), engine(name).open(fast, "ring", SIX)
    try:
        moved = np.asarray(session.track_beam(start, 1, [], SIX, momentum=momentum).final)
        built = np.asarray(there.track_beam(start, 1, [], SIX).final)
        again = np.asarray(session.track_beam(start, 1, [], SIX).final)
        home = np.asarray(engine(name).open(slow, "ring", SIX).track_beam(start, 1, [], SIX).final)
    finally:
        session.close()
        there.close()
    assert moved == pytest.approx(built, rel=1e-9, abs=1e-15)
    assert again == pytest.approx(home, rel=1e-12, abs=1e-15)  # the session's cavity is back as built


def test_a_slow_beam_keeps_up_with_a_moving_reference(name):
    """Protons gaining GAIN a turn from 1.2 GeV speed up 1.3 % in 200 turns; the synchronous particle stays
    on its phase and keeps up with the reference."""
    lattice, mass = proton_ring(1.2e9)
    turns = 200
    energy = 1.2e9 + GAIN * np.arange(turns)
    momentum = np.sqrt(energy**2 - mass**2)
    session = engine(name).open(lattice, "ring", SIX)
    try:
        moved = np.asarray(session.track_beam(np.zeros((1, 6)), turns, [], SIX, momentum=momentum).final)
    finally:
        session.close()
    after = math.sqrt((energy[-1] + GAIN) ** 2 - mass**2)  # the last turn's cavity, over its reference
    assert moved[0, 5] == pytest.approx(after / momentum[-1] - 1.0, rel=1e-5)
    assert abs(moved[0, 4]) < 1e-9  # on its phase


# -- a line that accelerates (ADR 0023) ------------------------------------------------------------

F_RF = 1.3e9


def accelerating(species: str, pc: float, parts: list[tuple[str, dict]]):
    """A line from ``pc`` (eV): drifts, quadrupoles and thin cavities whose phase 0 is the crest, its
    design reference raised by what the reference particle gains at each."""
    b = LatticeBuilder("accel", ids=SequentialIds())
    b.define("BEG", "BeginningEle", ReferenceP={"species_ref": species, "pc_ref": pc})
    names = ["BEG"]
    for k, (kind, values) in enumerate(parts):
        b.define(f"E{k}", kind, **values)
        names.append(f"E{k}")
    b.define("END", "Marker")
    b.add_branch("line", "linac", [*names, "END"])
    return b.build()


def thin_cavity(voltage: float, phase: float = 0.0) -> tuple[str, dict]:
    return "RFCavity", {"length": 0.0, "RFP": {"voltage": voltage, "frequency": F_RF, "phase": phase}}


def the_end(lattice) -> str:
    return lattice.placement("END_1", branch="line").id


def test_a_lines_cavity_gives_its_magnets_the_momentum_it_reaches(name):
    """Electrons from 100 MeV/c through a 50 MV cavity on its crest between quadrupoles: the line is the
    part before it at 100 MeV/c, the cavity's kick at each particle's arrival, and the part after it
    built at 150 MeV/c. A phase changed in the session moves the beam, not the reference."""
    from eicvibe.domain.lattice import SPECIES

    mass, p0, voltage = SPECIES["electron"].mass, 100e6, 50e6
    e1 = math.hypot(p0, mass) + voltage
    p1 = math.sqrt(e1**2 - mass**2)
    before = [("Drift", {"length": 1.0}), ("Quadrupole", {"length": 0.2, "MagneticMultipoleP": {"Kn1": 2.0}})]
    after = [("Drift", {"length": 1.0}), ("Quadrupole", {"length": 0.2, "MagneticMultipoleP": {"Kn1": -2.0}})]
    after += [("Drift", {"length": 1.0})]
    whole = accelerating("electron", p0, [*before, thin_cavity(voltage), *after])
    first, second = accelerating("electron", p0, before), accelerating("electron", p1, after)
    start = np.array([[1e-3, 2e-5, -5e-4, 1e-5, 2e-3, 1e-3], [0.0] * 6])

    def through(lattice, coordinates):
        session = engine(name).open(lattice, "line", SIX)
        try:
            return np.asarray(session.track_beam(coordinates, 1, [the_end(lattice)], SIX).final)
        finally:
            session.close()

    session = engine(name).open(whole, "line", SIX)
    try:
        tracked = np.asarray(session.track_beam(start, 1, [the_end(whole)], SIX).final)
        cavity = whole.placement("E2_1", branch="line").id
        session.update({(cavity, "RFP.phase"): 0.3})
        detuned = np.asarray(session.track_beam(start[1:], 1, [the_end(whole)], SIX).final)
    finally:
        session.close()
    # The cavity by hand: each particle's energy gain at its delay after the reference, its momentum
    # then about the new reference (time kept).
    at = through(first, start)
    beta0, beta1 = p0 / math.hypot(p0, mass), p1 / e1
    energy = np.hypot(p0 * (1 + at[:, 5]), mass) + voltage * np.cos(
        2 * math.pi * F_RF * at[:, 4] / (beta0 * C_LIGHT)
    )
    kicked = at.copy()
    kicked[:, [1, 3]] *= p0 / p1
    kicked[:, 5] = np.sqrt(energy**2 - mass**2) / p1 - 1.0
    kicked[:, 4] *= beta1 / beta0
    expected = through(second, kicked)
    assert tracked == pytest.approx(expected, rel=1e-9, abs=1e-13)
    assert np.abs(tracked[1]).max() < 1e-12  # the reference particle stays on the reference
    # Only the beam: the reference particle arrives 0.3 rad later on the crest, with that much less.
    gain = voltage * math.cos(0.3)
    assert detuned[0, 5] == pytest.approx(math.sqrt((e1 - voltage + gain) ** 2 - mass**2) / p1 - 1, rel=1e-9)


def test_a_slow_beam_meets_each_cavity_of_a_line_at_its_phase(name):
    """Protons from 1 GeV/c (beta 0.73) through two 300 MV cavities 5 m apart, the second 30 degrees off
    its crest: at beta 0.83 the reference particle reaches it 2.7 ns (3.5 RF periods) sooner than at its
    starting speed, and sees its phase there. Drifts and thin kicks: each particle's time of flight,
    energy and phase by hand."""
    from eicvibe.domain.lattice import SPECIES

    mass, p0 = SPECIES["proton"].mass, 1e9
    gaps, voltages, phases = (2.0, 5.0, 3.0), (300e6, 300e6), (0.0, math.pi / 6)
    parts = [
        ("Drift", {"length": gaps[0]}),
        thin_cavity(voltages[0], phases[0]),
        ("Drift", {"length": gaps[1]}),
        thin_cavity(voltages[1], phases[1]),
        ("Drift", {"length": gaps[2]}),
    ]
    lattice = accelerating("proton", p0, parts)
    start = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.05, 2e-3]])
    session = engine(name).open(lattice, "line", SIX)
    try:
        tracked = np.asarray(session.track_beam(start, 1, [the_end(lattice)], SIX).final)
    finally:
        session.close()
    # By hand: times after the start, the reference's and each particle's.
    e_ref, t_ref = math.hypot(p0, mass), 0.0
    energy = np.hypot(p0 * (1 + start[:, 5]), mass)
    t = -start[:, 4] / (p0 / e_ref * C_LIGHT)  # zeta = beta0 c (t_ref - t)
    for gap, voltage, phase in zip(gaps[:2], voltages, phases, strict=True):
        t_ref += gap / (math.sqrt(e_ref**2 - mass**2) / e_ref * C_LIGHT)
        t = t + gap / (np.sqrt(energy**2 - mass**2) / energy * C_LIGHT)
        # The RF's phase when a particle arrives t - t_ref after the reference: 2 pi f (t - t_ref) + phase.
        energy = energy + voltage * np.cos(phase + 2 * math.pi * F_RF * (t - t_ref))
        e_ref += voltage * math.cos(phase)
    t_ref += gaps[2] / (math.sqrt(e_ref**2 - mass**2) / e_ref * C_LIGHT)
    t = t + gaps[2] / (np.sqrt(energy**2 - mass**2) / energy * C_LIGHT)
    p_ref, beta_ref = math.sqrt(e_ref**2 - mass**2), math.sqrt(e_ref**2 - mass**2) / e_ref
    assert tracked[:, 5] == pytest.approx(np.sqrt(energy**2 - mass**2) / p_ref - 1.0, rel=1e-9, abs=1e-14)
    assert tracked[:, 4] == pytest.approx(beta_ref * C_LIGHT * (t_ref - t), rel=1e-9, abs=1e-12)
    assert np.abs(tracked[0]).max() < 1e-12  # the reference particle met both on their phases


def test_an_accelerating_lines_optics_damp_as_its_reference_grows(name):
    """The transverse optics of the electron line, its design acceleration in them: beta through the
    cavity's matrix, diag(1, p0 / p1), normalized by its determinant (the emittance shrinks as the
    momentum grows). TrackPad keeps one reference along a line and cannot: it says so."""
    from eicvibe.domain.lattice import SPECIES

    mass, p0, voltage, k = SPECIES["electron"].mass, 100e6, 50e6, 2.0
    p1 = math.sqrt((math.hypot(p0, mass) + voltage) ** 2 - mass**2)
    quad_k = {"length": 0.2, "MagneticMultipoleP": {"Kn1": k}}
    quad_minus = {"length": 0.2, "MagneticMultipoleP": {"Kn1": -k}}
    parts = [("Drift", {"length": 1.0}), ("Quadrupole", quad_k), ("Drift", {"length": 1.0})]
    parts += [thin_cavity(voltage), ("Drift", {"length": 1.0}), ("Quadrupole", quad_minus)]
    parts += [("Drift", {"length": 1.0})]
    lattice = accelerating("electron", p0, parts)
    session = engine(name).open(lattice, "line", PRECISE)
    request = OpticsRequest(options=PRECISE, initial=TwissInit(beta_x=5.0, beta_y=5.0))
    try:
        if name == "trackpad":
            with pytest.raises(UnsupportedRequest, match="accelerates .* keeps one reference energy"):
                session.optics(request)
            return
        optics = session.optics(request)
        six = session.optics(OpticsRequest(options=SIX, initial=request.initial))
    finally:
        session.close()
    for plane, sign in (("x", 1.0), ("y", -1.0)):
        m = drift(1.0) @ quad(-sign * k, 0.2) @ drift(1.0) @ np.diag([1.0, p0 / p1]) @ drift(1.0)
        m = m @ quad(sign * k, 0.2) @ drift(1.0)
        beta = (m[0, 0] ** 2 * 5.0 + m[0, 1] ** 2 / 5.0) / np.linalg.det(m)
        assert getattr(optics, f"beta_{plane}")[-1] == pytest.approx(beta, rel=1e-9)
        assert getattr(six, f"beta_{plane}")[-1] == pytest.approx(beta, rel=1e-9)  # with the RF acting


def test_a_ramp_tracked_call_after_call_is_the_ramp_tracked_at_once(name, rf_ring):
    """A virtual ring tracks its ramp a chunk at a time; between calls the bunch is put about the next
    call's first reference (``rereferenced``), as the engine does between turns."""
    turns, cut = 200, 70
    energy = ENERGY + GAIN * np.arange(turns)
    momentum = np.sqrt(energy**2 - MASS**2)
    session = engine(name).open(rf_ring, "ring", SIX)
    try:
        start = np.array([[1e-4, 2e-6, 5e-5, -1e-6, 1e-3, 2e-4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        once = np.asarray(session.track_beam(start, turns, [], SIX, momentum=momentum).final)
        first = np.asarray(session.track_beam(start, cut, [], SIX, momentum=momentum[:cut]).final)
        between = rereferenced(first, momentum[cut - 1], momentum[cut], MASS)
        then = np.asarray(session.track_beam(between, turns - cut, [], SIX, momentum=momentum[cut:]).final)
        unmoved = np.asarray(session.track_beam(first, turns - cut, [], SIX, momentum=momentum[cut:]).final)
    finally:
        session.close()
    assert then == pytest.approx(once, rel=1e-9, abs=1e-15)
    # Without it, each call would start a turn's energy step below the reference.
    assert abs(unmoved[1, 5] - once[1, 5]) > 0.5 * GAIN / ENERGY


RADIUS, RADIATING = 10.0, 3e9  # m, eV: an electron ring's bends and energy
R_E, HBAR_C = 2.8179403262e-15, 1.973269804593025e-7  # m, eV m


@pytest.fixture(scope="module")
def bent_ring():
    """An isomagnetic electron ring of 16 FODO cells at 3 GeV, its bends of radius 10 m."""
    cells = 16
    angle = math.pi / cells
    b = LatticeBuilder("bent", ids=SequentialIds())
    b.define(
        "BEG",
        "BeginningEle",
        ReferenceP={"species_ref": "electron", "pc_ref": math.sqrt(RADIATING**2 - MASS**2)},
    )
    b.define("QF", "Quadrupole", length=L_QUAD, MagneticMultipoleP={"Kn1": K1})
    b.define("QD", "Quadrupole", length=L_QUAD, MagneticMultipoleP={"Kn1": -K1})
    b.define("B", "Bend", length=RADIUS * angle, BendP={"angle_ref": angle})
    b.define("D", "Drift", length=0.5)
    b.add_branch("ring", "periodic", ["BEG", *(["QF", "D", "B", "D", "QD", "D", "B", "D"] * cells)])
    return b.build()


def test_radiation_takes_the_energy_and_spreads_it_as_sands_says(name, bent_ring):
    """One turn on the axis: the mean loss is U0 = (4 pi / 3) r_e m c^2 gamma^4 / rho, and quantum
    excitation spreads delta by 2 Cq gamma^2 (U0 / E) / rho in variance (Sands' photon diffusion)."""
    gamma = RADIATING / MASS
    loss = 4 * math.pi / 3 * R_E * MASS * gamma**4 / RADIUS / RADIATING  # U0 / E: 2.4e-4
    cq = 55 / (32 * math.sqrt(3)) * HBAR_C / MASS
    spread = math.sqrt(2 * cq * gamma**2 * loss / RADIUS)  # 2.5e-5
    damping = Options(
        fidelity=Fidelity.PRECISE, effects=frozenset({Effect.LONGITUDINAL, Effect.RADIATION_DAMPING})
    )
    quantum = Options(fidelity=Fidelity.PRECISE, effects=damping.effects | {Effect.QUANTUM_EXCITATION})
    session = engine(name).open(bent_ring, "ring", damping)
    try:
        axis = np.zeros((4000, 6))
        mean = np.asarray(session.track_beam(axis[:1], 1, [], damping).final)[0, 5]
        excited = np.asarray(session.track_beam(axis, 1, [], quantum).final)[:, 5]
        again = np.asarray(session.track_beam(axis, 1, [], quantum).final)[:, 5]
        plain = np.asarray(session.track_beam(axis[:1], 1, [], PRECISE).final)[0, 5]
    finally:
        session.close()
    assert mean == pytest.approx(-loss, rel=2e-3) and plain == 0.0
    assert excited.mean() == pytest.approx(-loss, abs=4 * spread / math.sqrt(len(excited)))  # its noise
    assert excited.std() == pytest.approx(spread, rel=0.06)
    assert not np.array_equal(excited, again)  # each call draws its own photons


# -- what every engine refuses, and why --------------------------------------------------------------


def test_every_engine_refuses_the_same_requests_for_the_same_reasons(fodo, name, ring):
    line = engine(name).open(fodo, fodo.layout("line").id, PRECISE)
    qf = occurrence(fodo, "ring", "QF_1")
    elsewhere = occurrence(fodo, "line", "QF_1")
    mk_line = occurrence(fodo, "line", "MK_1")
    first, cor = occurrence(fodo, "line", "QF_1"), occurrence(fodo, "line", "COR_1")
    refusals = {
        "cannot change in place": lambda: ring.update({(qf, "BendP.angle_ref"): 0.1}),
        "not in this branch": lambda: ring.update({(elsewhere, "MagneticMultipoleP.Kn1"): K1}),
        "initial conditions": lambda: line.optics(OpticsRequest(options=PRECISE)),
        "passed once; turns > 1": lambda: line.track(
            TrackRequest(options=PRECISE, particles=((0, 0, 0, 0, 0, 0),), turns=2)
        ),
        "ramp while a ring turns": lambda: line.track_beam(
            np.zeros((1, 6)),
            1,
            [],
            PRECISE,
            ramps=[
                Ramp({(cor, "MagneticMultipoleP.Kn0L"): 0.0}, {(cor, "MagneticMultipoleP.Kn0L"): 1e-6}, [0.0])
            ],
        ),
        "outside the part tracked": lambda: line.track_beam(
            np.zeros((1, 6)), 1, [mk_line], PRECISE, start=first, end=cor
        ),
        "a moving reference needs the RF to act": lambda: ring.track_beam(
            np.zeros((1, 6)), 2, [], PRECISE, momentum=[1e9, 1e9]
        ),
        "2 reference momenta for 3 turns": lambda: ring.track_beam(
            np.zeros((1, 6)), 3, [], SIX, momentum=[1e9, 1e9]
        ),
    }
    try:
        for reason, request in refusals.items():
            with pytest.raises(UnsupportedRequest) as refused:
                request()
            assert refused.value.engine == name and len(refused.value.reasons) == 1, reason
            assert reason in refused.value.reasons[0], refused.value.reasons
    finally:
        line.close()
