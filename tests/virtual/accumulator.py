"""A small accumulator for the pulse tests (ADR 0019): a ring with three kickers and a septum whose
knife is an aperture, an injection line that lands its beam 30 mm out at the septum's exit, and an
extraction line that takes the beam 30 mm out at the septum's entrance, each through a patch.

    ring:  START K1 D cell... K2 DL SEPT DL K3 cell... BPMs        (SEPT: knife at x = 20 mm)
    inj:   START D Q1 D BPM Q2 D ISEPT PATCH -> SEPT's exit         (the knife's outer face: 25 mm)
    ext:   START PATCH ESEPT D Q2 D BPM  <- the fork before SEPT
"""

import math

from eicvibe.domain.lattice import Lattice, LatticeBuilder, SequentialIds, route_through
from eicvibe.domain.machine import Kick, PulseProgram, RingPulses

CELLS = 8
OFFSET = 0.03  # where the lines cross the septum's faces, from the ring's orbit
KNIFE = 0.02  # the knife's inner face
THICKNESS = 0.005


def accumulator() -> Lattice:
    b = LatticeBuilder("accumulator", ids=SequentialIds())
    reference = {"species_ref": "electron", "pc_ref": 1e9}
    b.define("START", "BeginningEle", ReferenceP=reference)
    b.define("QF", "Quadrupole", length=0.5, MagneticMultipoleP={"Kn1": 0.5})
    b.define("QD", "Quadrupole", length=0.5, MagneticMultipoleP={"Kn1": -0.5})
    b.define("B", "Bend", length=1.5, BendP={"angle_ref": math.pi / CELLS})
    b.define("BPM", "Instrument")
    b.define("D", "Drift", length=0.5)
    b.define("DL", "Drift", length=1.0)
    b.define("K", "Kicker", length=0.2)
    knife = {"x_max": KNIFE, "shape": "RECTANGULAR", "location": "BOTH_ENDS", "thickness": THICKNESS}
    b.define("SEPT", "Bend", length=0.5, BendP={"angle_ref": 0.0}, ApertureP=knife)
    cell = ["QF", "D", "B", "D", "BPM", "QD", "D", "B", "D"]
    ring = [
        "START",
        "K",
        "D",
        *cell * (CELLS // 2 - 1),
        "K",
        "DL",
        "SEPT",
        "DL",
        "BPM",
        "K",
        *cell * (CELLS // 2),
    ]
    b.add_branch("ring", "periodic", ring)

    line = {"ReferenceP": reference, "TwissP": {"beta_a": 6.0, "beta_b": 4.0}}
    b.define("LSTART", "BeginningEle", **line)
    b.define("Q1", "Quadrupole", length=0.3, MagneticMultipoleP={"Kn1": 0.3})
    b.define("Q2", "Quadrupole", length=0.3, MagneticMultipoleP={"Kn1": -0.3})
    outer = {"x_min": KNIFE + THICKNESS - OFFSET, "shape": "RECTANGULAR", "thickness": THICKNESS}
    b.define(
        "ISEPT", "Bend", length=0.5, BendP={"angle_ref": 0.0}, ApertureP=outer | {"location": "EXIT_END"}
    )
    b.define(
        "ESEPT", "Bend", length=0.5, BendP={"angle_ref": 0.0}, ApertureP=outer | {"location": "ENTRANCE_END"}
    )
    b.define("IN", "Patch", PatchP={"x_offset": -OFFSET})
    b.define("OUT", "Patch", PatchP={"x_offset": OFFSET})
    b.add_branch("inj", "linac", ["LSTART", "D", "Q1", "D", "BPM", "Q2", "D", "ISEPT"])
    b.add_branch("ext", "linac", ["LSTART", "OUT", "ESEPT", "D", "Q2", "D", "BPM"])
    b.connect_injection("inj", "ring", via=("ISEPT_1", "SEPT_1"))
    b.insert("inj", "IN", after="ISEPT_1")
    b.add_fork("ring", "ext", to="OUT_1", before="SEPT_1")
    return b.build()


def route(lattice: Lattice):
    return route_through(lattice, "fill", ["inj", "ring", "ext"], stored=["ring"])


def pulses(
    injection: tuple[float, float, float] = (1e-4, 0.0, 0.0),
    extraction: float = 0.03,
    delay: float = 0.0,
    early: float = 0.0,
    **more,
):
    """Small injection kicks (the mechanics, not a closed bump), ``delay`` s late, and an extraction kick
    in K2 that puts the stored beam about OFFSET out at the septum's entrance (1 m on): into the
    extraction line; with ``early``, K3 fires a turn before, as the BAR's BIUFB3 does."""
    kicks = tuple(Kick(kicker=f"K_{n + 1}", peak=v, delay=delay) for n, v in enumerate(injection or ()))
    out = (Kick(kicker="K_2", peak=-extraction),) + (
        (Kick(kicker="K_3", peak=early, turn=-1),) if early else ()
    )
    return RingPulses(
        name="ring",
        branch="ring",
        route="fill",
        width=more.pop("width", None) or 1.8 * period(),
        jitter=more.pop("jitter", 0.0),
        injection=PulseProgram(kicks=kicks) if injection else None,
        extraction=PulseProgram(kicks=out),
        **more,
    )


def period() -> float:
    return accumulator().layout("ring").length / 299_792_458.0
