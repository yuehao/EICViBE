"""The EIN preinjector (ADR 0012), from its designer's survey and PARMELA deck in the EIN folder, as its
machine folder's recipe (import.yaml) says: the rr18 release (einlattices 31f6a6e)."""

import math
import os
from collections import Counter
from pathlib import Path

import pytest

from eicvibe.domain.lattice import ElementKind
from eicvibe.domain.machine.naming import LATTICE_NAME
from eicvibe.geometry.floor import floor_geometry
from eicvibe.importers.parmela import read_distribution
from eicvibe.importers.preinjector import build_preinjector
from eicvibe.store.recipe import IMPORT_FILE, read_recipe

FOLDER = Path(os.environ.get("EICVIBE_EIN_FOLDER", "/Users/haoyue/Research/EIC/virtual_accelerator/EIN"))
MACHINE = FOLDER / "machine"
pytestmark = pytest.mark.skipif(
    not (FOLDER / "einlattices/Preinjector/parmela/rr18.inp").exists()
    or not (MACHINE / IMPORT_FILE).exists(),
    reason="EIN folder not found",
)


@pytest.fixture(scope="module")
def pre():
    return build_preinjector(FOLDER, read_recipe(MACHINE).preinjector, "ein")


def test_the_main_line_is_the_survey_with_the_decks_strengths(pre):
    lattice = pre.lattice
    main = lattice.layout("prj")
    kinds = Counter(p.kind for p in main.placements)
    assert main.length == pytest.approx(76.76491)  # the cathode to where the survey connects the LTR
    # A triplet and a FODO linac: 3 + 15 quadrupoles (rr6 had triplets throughout, 27).
    assert (kinds[ElementKind.SOLENOID], kinds[ElementKind.QUADRUPOLE], kinds[ElementKind.RFCAVITY]) == (
        16,
        18,
        17,
    )
    placed = {p.name: p for p in main.placements}
    # The gun, from the cathode through the survey's first drift: the deck's map scaled to 319.9 kV, DC.
    gun = placed["pre-gun24"]
    assert gun.kind is ElementKind.EGUN and (gun.s_enter, gun.length) == pytest.approx((0.0, 0.247))
    assert (gun.element.RFP.voltage, gun.element.RFP.frequency) == (pytest.approx(319.9e3), None)
    assert main.placements[1].name == "pre-cc0" and main.placements[2] is gun
    # Fields as designed: a quadrupole's gradient (PARMELA's focusing sign reversed for electrons) ...
    assert placed["pre-q1166"].element.MagneticMultipoleP.Bn1 == pytest.approx(-1.52)
    # ... the bucking pairs of coils, each its own survey row and supply ...
    assert [placed[n].element.SolenoidP.Bsol for n in ("pre-sol170", "pre-sol175")] == pytest.approx(
        [0.011723, -0.011723]
    )
    # ... and the gun dipole, bending to +x (a negative PALS angle) at the gun's 320 keV.
    dipole = placed["pre-d144"].element.BendP
    assert (dipole.angle_ref, dipole.e1) == pytest.approx((-math.radians(16), -math.radians(4)))
    assert pre.gun_energy == pytest.approx(320.37e3)
    cavities = [p.element.RFP for p in main.placements if p.kind is ElementKind.RFCAVITY]
    assert sorted({round(rf.frequency / 1e6, 3) for rf in cavities}) == [197.055, 1300.003, 1300.352, 2856.0]
    # The S-band structures: the deck's amplitude (17.8 MV/m; the survey's settings say 18.042) over the
    # length of its TRWAVE pieces, the survey's row being one with the coupler cell before them.
    structures = [rf for rf in cavities if rf.frequency == 2856e6]
    assert len(structures) == 14 and all(
        (rf.voltage, rf.L_active) == pytest.approx((17.8e6 * 2.9554551, 2.9554551), rel=1e-9)
        for rf in structures
    )
    assert all(-math.pi < rf.phase <= math.pi for rf in cavities)
    assert all(not p.element.MagneticMultipoleP for p in main.placements if p.kind is ElementKind.KICKER)


def test_names_are_eic_names_and_each_is_used_once(pre):
    names = list(pre.names.values())
    assert all(LATTICE_NAME.fullmatch(n) for n in names) and len(set(names)) == len(names)
    assert pre.names[("prj", "pre-sol175")] == "pre-sol175"  # rr18 names each coil
    # The gun survey's names are in area prj, not renamed with the main survey's: they take pre. Its
    # valve and Faraday cup are named by position only: they take device letters.
    assert pre.names[("prj_gun", "pre-thv172")] == "pre-thv172"
    assert pre.names[("prj_gun", "pre-277-valve")] == "pre-vlv277"
    assert pre.names[("prj_gun", "pre-277-fc")] == "pre-fc277"
    assert pre.names[("prj_gun", "pre-ict281")] == "pre-ict281"
    assert ("prj_gun", "pre-d144") not in pre.names  # one magnet: named at its main-line traversal


def test_the_floor_is_the_surveys(pre):
    lattice = pre.lattice
    geometry = floor_geometry(lattice)

    def end(branch: str) -> tuple[float, float]:
        frame = geometry.branches[lattice.layout(branch).id].frames[-1].exit
        return 100 * frame.r[0], 100 * frame.r[2]  # cm, from the cathode

    # Where it meets the LTR: the survey's last BPM, then its last drift, 34.3 cm at 16 degrees (that
    # row's own X and Z have moved only 5 cm: they are 29.3 cm short of its s2).
    c, s = math.cos(math.radians(16)), math.sin(math.radians(16))
    assert end("prj") == pytest.approx((2069.354 + 34.3 * s, 7351.493 + 34.3 * c), abs=0.01)
    assert end("prj_gun") == pytest.approx((-43.314, 285.753), abs=0.2)  # the Faraday cup
    # The Mott polarimeter, from the spin kicker's entrance: 137.12 cm aside and 314.78 cm on (the spin
    # survey's coordinates of its last quadrupole, then 162 cm on at 30 degrees: its last rows give none).
    frames = geometry.branches[lattice.layout("prj_spin").id].frames
    mott = frames[0].entrance.inverse().compose(frames[-1].exit)
    assert mott.r == pytest.approx((1.37124, 0.0, 3.14783), abs=1e-5)
    assert mott.angles == pytest.approx((math.radians(30), 0.0, 0.0), abs=1e-12)
    assert geometry.closures == ()


def test_the_lattice_engines_leave_it_to_an_injector_code(pre):
    from eicvibe.engines import engine, machine_optics
    from eicvibe.engines.contracts import UnsupportedRequest

    with pytest.raises(UnsupportedRequest, match="electron gun") as refused:
        engine("xsuite").open(pre.lattice, pre.lattice.layout("prj").id)
    assert "given as fields" in str(refused.value)
    notes = {}
    machine_optics(engine("xsuite"), pre.lattice, notes=notes)
    assert notes[pre.lattice.layout("prj").id].startswith("not for a lattice engine: prj has an electron gun")


def test_it_delivers_parmelas_beam_to_the_ltr():
    """rr6's beam: the rr18 release has none at the LTR yet."""
    pc = 749999825.92  # the LTR's reference
    p = read_distribution(FOLDER / read_recipe(MACHINE).beams["ltr"].parmela, reference_pc=pc)
    assert p.shape == (19998, 6)

    def twiss(u, up):
        u, up = u - u.mean(), up - up.mean()
        e = math.sqrt((u * u).mean() * (up * up).mean() - (u * up).mean() ** 2)
        return e, (u * u).mean() / e, -(u * up).mean() / e

    # PARMELA's interface (linac_interface.txt), which the LTR starts from: emittances 0.0529 and
    # 0.0315 mm mrad, beta 9.07 and 20.39 m, alpha -0.588 and -0.748; 0.913 mm long.
    assert twiss(p[:, 0], p[:, 1]) == pytest.approx((5.29e-8, 9.07, -0.588), rel=0.01)
    assert twiss(p[:, 2], p[:, 3]) == pytest.approx((3.15e-8, 20.39, -0.748), rel=0.01)
    assert p[:, 4].std() == pytest.approx(0.913e-3, rel=1e-3)
    assert abs(p[:, 5].mean()) < 1e-6 and p[:, 5].std() == pytest.approx(1.72 / 750.0, rel=0.01)
