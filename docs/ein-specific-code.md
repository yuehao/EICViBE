# Code that knows the EIN, and code that only works for its current design

Audit of 2026-11-11. Two questions:
- **A.** Where the package itself holds the EIC's description, rather than the machine folder. Resolved
  by ADR 0020 the same day: the description is now in the machine folder's `import.yaml`.
- **B.** Which general code works only for the current EIN design: ultra-relativistic electrons, the BAR's septum and kickers, and the RCS workbook.

Line numbers are those of 2026-11-11.

## The answer in short

- **At runtime, everything comes from the machine folder.**
  - The viewer, the virtual accelerator, the engines, the notebooks API and the web client read `lattice/`, `devices/`, `naming.yaml`, `routes.yaml`, `pulses/`, `ramps/` and `beams/`.
  - None of them names an EIN branch, element, route or device.
- **The import tools now hold no EIN facts either** (ADR 0020).
  - `eicvibe.machines` is gone.
  - `eicvibe import FOLDER` and `eicvibe pulses FOLDER --solve` follow the folder's `import.yaml` and its pulse files' aims.
- **The general code still assumes the EIN's physics and topology in places** (part B):
  - β = 1 electrons;
  - one stored ring with one line in and one line out;
  - extraction defined by the septum's knife;
  - half-sine kickers, and the RCS's ramp waveform with one RF system;
  - shared magnets that are bends;
  - every instrument treated as a BPM.

## A. The EIC's description, moved into the folder (ADR 0020)

Until 2026-11-11 `eicvibe.machines` held these as Python. Each now lives in the EIN machine folder:

| What | Was | Now |
| --- | --- | --- |
| The design files, branch kinds, cuts (`mar.inj`, `mar.sep`), the LTR's initial conditions, the Bmad files to stage | `ein.py`: `EinSources`, `EIN_BMAD`, `_cut_*` | `import.yaml` `branches` |
| The joins: forks, including those at the marker after `mqa_us` and after `es.pip03`; the septum's traversals, driven sides, the 36.235 mm offset and its patches | `ein.py`: `build_ein`, `_join_through_septum` | `import.yaml` `connections` |
| The RCS pinned at 0.75 GeV and 1.69758 MV; the BAR cavity at π | `ein.py`: `RCS_INJECTION_*`, `BAR_RF_PHASE` | `branches.rcs`; `elements: bar.rfc` |
| The knife, the bores and the descriptions, with their sources | `ein.py`: `SEPTUM_KNIFE*`, `EIN_BORES`, `_DESCRIPTIONS` | the septum's `knife`; `elements` |
| Area prefixes, series wiring, shared magnets, device abbreviations | `ein.py`: `TEMPORARY_AREAS`, `EIN_SERIES`, `EIN_SHARED`; `preinjector.DEVICES` | `import.yaml` `devices` |
| The routes | `ein.py`: `EIN_ROUTES`, `ein_route` | `routes.yaml` only (people's) |
| The matching: three steps, the merge, the P1 quadrupoles, the beta limits | `ein.py`: `match_ein_lattice` | `import.yaml` `match` |
| The BAR's bumps: the 13.5 mm separation, onto the ETL's axis, BIUFB2 off | `ein.py`: `BAR_*`, `ein_pulses` | `pulses/bar.yaml`: each program's `aim` |
| The delivered beam (1.7 nC, PARMELA) and the ramp's workbook and sheets | `ein.py`, `rcs_database.py` defaults | `import.yaml` `beams`, `ramps` |
| Which magnet is which database row, the limits, the workbooks' sheets, supply types and ratings, the RCS quadrupole's 4 turns, the corrector's heading | `ein_magnets.py`; `magnet_tables.py` defaults | `import.yaml` `magnets` |
| The preinjector's branch and shared names, the survey comment where it ends, the capture cell, the gun line's 173 G solenoid, the reused names, the gun map's voltage | `preinjector.py` | `import.yaml` `preinjector` |

What stays in the package is format knowledge:
- the MAD-X, Bmad and PARMELA readers;
- the layouts of the EIC parameter databases and of the engineers' survey sheets (column titles, labelled cells);
- the EIC naming standard, which is the EIC's, not one design's.

## B. General code that works only for the current design

Severity:
- **breaks**: wrong for another design, silently;
- **limits**: refuses, or needs code, but says so;
- **cosmetic**: defaults or wording.

### Physics: ultra-relativistic electrons

| Assumption | Where | Severity |
| --- | --- | --- |
| A ramp's turn is the revolution at the speed of light: `ramp_period = L/c` | [domain/machine/ramps.py:189](../src/eicvibe/domain/machine/ramps.py#L189) | breaks (β < 1) |
| The RF frequency is fixed at the session's β0 through a momentum ramp; `RFP.frequency` is not a setting | [engines/xsuite.py:284](../src/eicvibe/engines/xsuite.py#L284), [:704](../src/eicvibe/engines/xsuite.py#L704), [engines/trackpad.py:345](../src/eicvibe/engines/trackpad.py#L345), [engines/model.py:59](../src/eicvibe/engines/model.py#L59) | breaks (β < 1) |
| A ramp's transition side is decided once, at injection | [virtual/ring.py:713](../src/eicvibe/virtual/ring.py#L713) | breaks (crossing transition) |
| A ramp must radiate ("the RF program makes up for synchrotron radiation") | [virtual/ring.py:686](../src/eicvibe/virtual/ring.py#L686) | limits |
| A ring radiates only if it ramps or has pulses, not by its species or energy: an electron ring without either never damps | [virtual/ring.py:218](../src/eicvibe/virtual/ring.py#L218) | breaks |
| No acceleration inside a branch: the engines ignore `RFP.gradient`, `dE_ref`, `L_active` and `multipass_phase`; routes refuse a change of momentum except in a ring listed as accelerated; one rigidity per branch | [engines/xsuite.py:931](../src/eicvibe/engines/xsuite.py#L931), [engines/trackpad.py:877](../src/eicvibe/engines/trackpad.py#L877), [domain/lattice/routes.py:95](../src/eicvibe/domain/lattice/routes.py#L95), [domain/machine/power.py:215](../src/eicvibe/domain/machine/power.py#L215) | breaks / limits |
| A branch given in fields (`Bn1`, `Bsol`) or with an EGun is "not for a lattice engine" (the preinjector's case) | [engines/model.py:171](../src/eicvibe/engines/model.py#L171) | limits |
| Lines (an accumulator's, a route's) track without RF or radiation: a buncher or linac section in a line is a drift | [virtual/ring.py:224](../src/eicvibe/virtual/ring.py#L224), [virtual/route.py:93](../src/eicvibe/virtual/route.py#L93) | breaks |
| Time stamps assume a constant revolution period | [virtual/history.py:227](../src/eicvibe/virtual/history.py#L227) | cosmetic |

### Topology: the BAR's injection and extraction

| Assumption | Where | Severity |
| --- | --- | --- |
| One stored ring per route. Everything before it is tracked as lines once; only the next line after it is tracked. RCS pulses on the `bar` route would push the bunch through the BAR as a line | [virtual/transfer.py:235-288](../src/eicvibe/virtual/transfer.py#L235) | breaks |
| Extraction is by the aperture of the ring element after the fork, the knife. Without one there, nothing is extracted and nothing is said | [virtual/transfer.py:351-355](../src/eicvibe/virtual/transfer.py#L351) | breaks |
| A ring that ramps cannot fire pulses, so the RCS cannot extract by kicker at flattop | [virtual/ring.py:769](../src/eicvibe/virtual/ring.py#L769), [:987](../src/eicvibe/virtual/ring.py#L987) | limits |
| One bunch per ring: the injected and stored bunches are one array | [virtual/pulses.py:86](../src/eicvibe/virtual/pulses.py#L86) | limits |
| A line gets its optics from a fork only if the fork lands at its start | [engines/model.py:323](../src/eicvibe/engines/model.py#L323) | limits |
| An occurrence is passed twice only in a ring with `turns`: no recirculation | [domain/lattice/routes.py:179](../src/eicvibe/domain/lattice/routes.py#L179) | limits |
| The traversals of a shared component agree in length to 1 % | [domain/lattice/topology.py:308](../src/eicvibe/domain/lattice/topology.py#L308) | limits |
| `connect_injection` and `connect_extraction` lay out the BAR's septum | [domain/lattice/builder.py:377](../src/eicvibe/domain/lattice/builder.py#L377) | cosmetic |

### Models shaped by one design

| Assumption | Where | Severity |
| --- | --- | --- |
| Pulses: half-sine only; one injection and one extraction program; one route, width and jitter for all of a ring's kickers | [domain/machine/pulses.py:27-94](../src/eicvibe/domain/machine/pulses.py#L27), [virtual/pulses.py:90](../src/eicvibe/virtual/pulses.py#L90) | limits |
| Ramps: one waveform, the RCS sheet's `smooth-linear-smooth` with its fields, including `linear_end` (past the last spin resonance) | [domain/machine/ramps.py:59](../src/eicvibe/domain/machine/ramps.py#L59), [web/src/admin/RampPanel.tsx:175](../web/src/admin/RampPanel.tsx#L175) | limits |
| One RF system: the voltage shared equally between the cavities, all at one phase; a harmonic cavity would be driven as accelerating | [domain/machine/ramps.py:163](../src/eicvibe/domain/machine/ramps.py#L163), [virtual/ring.py:752](../src/eicvibe/virtual/ring.py#L752) | breaks |
| One ramp and one set of pulses per ring. With several, the service keeps the last file; the CLI and `start_ring` keep the first. The RCS's 5, 10 and 18 GeV ramps cannot coexist | [va/service.py:127](../src/eicvibe/va/service.py#L127), [virtual/\_\_main\_\_.py:105](../src/eicvibe/virtual/__main__.py#L105), [notebook/\_\_init\_\_.py:212](../src/eicvibe/notebook/__init__.py#L212) | breaks |
| A ramp's capture keeps all its turns in memory (the RCS's 10⁴ turns, not 10⁶) | [virtual/ring.py:739](../src/eicvibe/virtual/ring.py#L739) | limits |

### Devices made from the lattice

| Assumption | Where | Severity |
| --- | --- | --- |
| Every instrument is a two-plane BPM unless tagged SCREEN, FARADAY_CUP or POLARIMETER, the preinjector's tags. MAD-X and Bmad monitors, single-plane ones included, all become two-plane BPMs | [domain/machine/generate.py:73](../src/eicvibe/domain/machine/generate.py#L73), [:295](../src/eicvibe/domain/machine/generate.py#L295), [importers/madx.py:645](../src/eicvibe/importers/madx.py#L645) | breaks |
| A shared component is a bend, a septum: a shared quadrupole, BPM, corrector or cavity gets no device and no name | [domain/machine/generate.py:270](../src/eicvibe/domain/machine/generate.py#L270), [:375-407](../src/eicvibe/domain/machine/generate.py#L375) | breaks |
| Every kicker gets a DC corrector supply, pulsed kickers too | [domain/machine/generate.py:289](../src/eicvibe/domain/machine/generate.py#L289) | limits |
| RF stations only for `RFCavity`: crab cavities and guns get none | [domain/machine/generate.py:297](../src/eicvibe/domain/machine/generate.py#L297) | limits |
| Without a registry, every instrument is a ring's BPM; a route's BPMs must be instruments even with one | [virtual/ring.py:94-113](../src/eicvibe/virtual/ring.py#L94), [virtual/route.py:54](../src/eicvibe/virtual/route.py#L54) | limits |
| Operations find correctors by `Kn0L`/`Ks0L` and quadrupoles by `Kn1`/`Kn1L` only, not by fields | [operations/model.py:23](../src/eicvibe/operations/model.py#L23) | limits |
| Naming follows EIC-SEG-RSI-009 (EIC-wide, not EIN-only); `ring_sectors` is the ESR's tunnel | [domain/machine/naming.py:41](../src/eicvibe/domain/machine/naming.py#L41), [:208](../src/eicvibe/domain/machine/naming.py#L208) | limits / cosmetic |

### Engines and readers

| Assumption | Where | Severity |
| --- | --- | --- |
| A line's initial optics are uncoupled: TwissP's coupling (`cmat*`), `phi_a/b` and the chromatic terms are dropped | [engines/model.py:224](../src/eicvibe/engines/model.py#L224), [engines/contracts.py:179](../src/eicvibe/engines/contracts.py#L179) | breaks |
| Bend frames: `ref_geometry` and `multipole_geometry` are ignored; `e*_rect` is read in the chord frame. Every EIN bend comes from MAD-X as ARC | [engines/convert.py:80](../src/eicvibe/engines/convert.py#L80), [engines/xsuite.py:953](../src/eicvibe/engines/xsuite.py#L953) | breaks (other frames) |
| The PARMELA distribution is read with the EIN deliverable's columns (m, βγ, total MeV), whatever the file is | [importers/parmela.py:91](../src/eicvibe/importers/parmela.py#L91) | breaks (unverified for other decks) |
| A PARMELA deck's positions advance only for the seven element types in the EIN's deck | [importers/parmela.py:63](../src/eicvibe/importers/parmela.py#L63) | breaks (unverified) |
| Bmad: Tao lists only branch 0; only `*.bmad` files beside the lattice are staged; the writer's `x_pitch` sign fix is applied without checking the writer's version | [importers/bmad.py:107](../src/eicvibe/importers/bmad.py#L107), [:129](../src/eicvibe/importers/bmad.py#L129), [:328](../src/eicvibe/importers/bmad.py#L328) | limits / breaks |
| Matching defaults: `beta_limit` 150 m; lines meeting are flat (no `eta_y`) | [engines/match.py:135](../src/eicvibe/engines/match.py#L135), [:40](../src/eicvibe/engines/match.py#L40) | cosmetic |
| Performance constants tuned on EIN rings (25 000 particles a GPU; 10 kicks a bend checked on the BAR) | [engines/xsuite.py:161](../src/eicvibe/engines/xsuite.py#L161), [:770](../src/eicvibe/engines/xsuite.py#L770) | cosmetic |
| `read_sdds` names RHIC's Blue and Yellow rings from the path | [diagnostics/formats.py:355](../src/eicvibe/diagnostics/formats.py#L355) | cosmetic |
| Orbit checks allow 5 % + 5 µm, from the default BPM model's 1 % gains, not the machine's own | [va/service.py:1219](../src/eicvibe/va/service.py#L1219) | limits |

## Bugs found on the way (not about generality)

- **The web errors editor drops each row's branch choice when it saves**, widening the errors to every branch. [ErrorsEditor.tsx:105](../web/src/components/ErrorsEditor.tsx#L105), [:125](../web/src/components/ErrorsEditor.tsx#L125)
- **A machine's proposals are always computed with Xsuite**, whatever engine the machine runs. [va/service.py:834](../src/eicvibe/va/service.py#L834), [operations/model.py:70](../src/eicvibe/operations/model.py#L70)
- **`add_bpms` gets duplicates and order wrong for names with `-`**, which the preinjector's names have. [store/device_files.py:350](../src/eicvibe/store/device_files.py#L350)
- **The web client has no Extract action**, so an accumulator's extraction can be fired only through the API. [web/src/api/va.ts:93](../web/src/api/va.ts#L93)
- **`eicvibe-virtual ring` and `start_ring` pass no pulses, route or delivered beam**, so from there the BAR runs as a plain ring that replaces its bunch on every injection. [virtual/\_\_main\_\_.py:159](../src/eicvibe/virtual/__main__.py#L159), [notebook/\_\_init\_\_.py:191](../src/eicvibe/notebook/__init__.py#L191)
