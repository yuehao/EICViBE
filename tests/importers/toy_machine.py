"""A small machine's design files and its import recipe (ADR 0020): a FODO ring with a septum, an
injection line that lands through it and an extraction line that leaves through it, each with a section
the recipe cuts off.

    inj:   Q1 Q2 ISEPTUM | MARK.END JUNK            (kept through mark.end)
    ring:  QINJ MK B SEPTUM QD B  QF B QD B  QF B CAV QD B  QF B QD B
    ext:   JUNK MARK.START | ESEPTUM Q3 MON         (kept from after mark.start)
    dump:  DM                                       (from the marker after QINJ)
"""

from pathlib import Path

RING = """
BEAM, ENERGY=1.0, PARTICLE=ELECTRON;
QINJ: QUADRUPOLE, L=0.5, K1=0.4;
QF: QUADRUPOLE, L=0.5, K1=0.4;
QD: QUADRUPOLE, L=0.5, K1=-0.4;
B: SBEND, L=1.5, ANGLE=0.7853981633974483;
SEPTUM: KICKER, L=0.5;
CAV: RFCAVITY, L=0.0, VOLT=0.1, HARMON=8, LAG=0.0;
MK: MARKER;
RING: SEQUENCE, L=40;
  QINJ, AT=0.25; MK, AT=0.5; B, AT=1.75; SEPTUM, AT=3.25; QD, AT=5.25; B, AT=6.75;
  QF, AT=10.25; B, AT=11.75; QD, AT=15.25; B, AT=16.75;
  QF, AT=20.25; B, AT=21.75; CAV, AT=23.0; QD, AT=25.25; B, AT=26.75;
  QF, AT=30.25; B, AT=31.75; QD, AT=35.25; B, AT=36.75;
ENDSEQUENCE;
"""

INJ = """
BEAM, ENERGY=1.0, PARTICLE=ELECTRON;
Q1: QUADRUPOLE, L=0.3, K1=0.3;
Q2: QUADRUPOLE, L=0.3, K1=-0.3;
ISEPTUM: SBEND, L=0.5, ANGLE=-0.01, E1=-0.012, E2=0.002;
MARK.END: MARKER;
JUNK: QUADRUPOLE, L=0.2, K1=0.1;
INJ: SEQUENCE, L=5;
  Q1, AT=1.15; Q2, AT=2.15; ISEPTUM, AT=3.75; MARK.END, AT=4.0; JUNK, AT=4.6;
ENDSEQUENCE;
"""

EXT = """
BEAM, ENERGY=1.0, PARTICLE=ELECTRON;
JUNK: QUADRUPOLE, L=0.2, K1=0.1;
MARK.START: MARKER;
ESEPTUM: SBEND, L=0.5, ANGLE=-0.01, E1=0.002, E2=-0.012;
Q3: QUADRUPOLE, L=0.3, K1=0.3;
MON: MONITOR;
EXT: SEQUENCE, L=5;
  JUNK, AT=0.3; MARK.START, AT=0.6; ESEPTUM, AT=0.85; Q3, AT=2.15; MON, AT=3.0;
ENDSEQUENCE;
"""

DUMP = """
BEAM, ENERGY=1.0, PARTICLE=ELECTRON;
DM: MONITOR;
DUMP: SEQUENCE, L=1;
  DM, AT=0.5;
ENDSEQUENCE;
"""

RECIPE = """\
format: eicvibe-import 1
name: toy
designs: {designs}
branches:
  inj: {{file: madx/inj.madx, end_at: mark.end}}
  ring: {{file: madx/ring.madx, kind: ring, energy: 2.0e9, rf_voltage: 3.0e5}}
  ext: {{file: madx/ext.madx, start_after: mark.start}}
  dump: {{file: madx/dump.madx}}
connections:
  - septum:
      name: toy_septum
      ring: ring/septum
      injection: inj/iseptum
      extraction: ext/eseptum
      driven: [injection, extraction]
      offset: 0.03
      knife: {{inner: 0.02, thickness: 0.002}}
      source: a test
  - fork: {{from: ring, after: {{marker_after: qinj}}, to: dump}}
elements:
  ring.q[fd]: {{BoreP: {{radius: 0.03}}}}
  ring.cav: {{RFP: {{phase: 3.141592653589793}}, MetaP: {{description: above transition}}}}
devices:
  areas: {{inj: tij, ring: tr, ext: tex, dump: tdu}}
  series: {{ring: [Bend, Quadrupole]}}
  shared:
    toy_septum: {{home: circulation}}
"""


def toy(folder: Path, recipe: str = RECIPE) -> Path:
    """The design files under ``folder``/designs and a machine folder ``folder``/machine with the recipe
    (only); returns the machine folder."""
    designs = folder / "designs" / "madx"
    designs.mkdir(parents=True)
    for name, text in (("ring", RING), ("inj", INJ), ("ext", EXT), ("dump", DUMP)):
        (designs / f"{name}.madx").write_text(text)
    machine = folder / "machine"
    machine.mkdir()
    (machine / "import.yaml").write_text(recipe.format(designs="../designs"))
    return machine
