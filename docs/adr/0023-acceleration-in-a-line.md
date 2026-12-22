# ADR 0023: A line accelerates as its cavities' phases say

Status: accepted (2026-11-12). Scope: the design reference along a branch (`eicvibe.domain.lattice.reference`, `RFP.dE_ref`; amends ADR 0001), the engines' cavities in a line (amends ADR 0006), magnets' rigidities (amends ADR 0014), routes' joins (amends ADR 0007), the lines of route runs and ring transfers (amends ADR 0007 and 0019), the MAD-X importer's cavities (amends ADR 0002).

## Context

Until now a branch had one reference energy, its `BeginningEle`'s:
- the engines ignored `RFP.gradient`, `dE_ref`, `L_active` and `multipass_phase`;
- a route refused a change of momentum at a join except where it left a ring it was accelerated in;
- every magnet of a branch was normalized with its start's rigidity;
- the lines of a route run or of a ring's transfer tracked without their RF, so a cavity there was a drift.

On 2026-11-12 the user said that no acceleration inside a branch should not be the default: a line should follow the phase of its cavities. They chose:
- **phases relative to the reference particle**: the reference particle sees the cavity's phase plus phi0, and every other particle's longitudinal coordinate gives its arrival time after it, hence its own phase;
- **only the beam follows a change**: the design reference comes from the lattice's own values, so a phase or voltage changed by an operating mode or on a running machine moves the beam, and the magnets keep their fields, as in a real linac;
- **TrackPad, for now**: its particles gain the energy themselves while its reference stays the line's start's. The user will give TrackPad a reference energy increase later.

PALS (its RFP group) gives an RF element's reference energy change explicitly, `dE_ref`, default 0, and leaves it to the user to compute; the downstream reference is the upstream one plus `dE_ref`. Bmad computes it for an lcavity by tracking the reference particle. Its PALS writer turns both lcavity and rfcavity into RFCavity, without `dE_ref`.

## Decisions

1. **The design reference along a branch** (`branch_reference`): the start's, then at each cavity of a line, plus:
   - its `dE_ref` where the lattice gives one (PALS's; `RFP.dE_ref` is None when not given, where it was 0);
   - otherwise what the reference particle gains, `|q| V sin(phase + phi0)`:
     - phi0 is the `zero_phase`'s: ACCELERATING pi/2 (phase 0 the crest), BELOW_TRANSITION 0, ABOVE_TRANSITION pi;
     - V is the voltage, or the gradient times `L_active` (the element's length where not given).

   The gain comes in the cavity's middle, as the engines' cavities kick there.
   - A ring's reference is the same all round. Its cavities make up for losses or follow a ramp profile turn by turn (ADR 0013), and a `dE_ref` in a ring is refused.
   - A cavity that takes the reference below its rest energy is refused.
2. **Each magnet is normalized at the reference where it is.**
   - `rigidity_at(lattice, occurrence)` serves the supplies' currents, the generated device descriptions and the virtual accelerator's calibrations.
   - A string of magnets on one supply after a cavity keeps one field and different normalized strengths.
3. **Xsuite: a line's accelerating cavity is the cavity's kick, Xsuite's `ReferenceEnergyIncrease` and a linear map, all at its middle.**
   - With the RF on, the kick gives each particle its energy at its own phase, and the reference rises by the design gain.
   - With the RF off (transverse optics, a 4D orbit), the kick and the increase are off and the map scales px and py by p before over p after. The beam has the design acceleration: each particle keeps its momentum deviation, and its angles damp. The 4D optics equal the 6D ones (to 1e-15 on the test line).
   - Particles and optics that start part-way along a line start at the design reference there.
4. **TrackPad keeps the line's starting reference.** Its particles gain the energy themselves, and the adapter keeps their physics the design's:
   - each magnet's normalized strengths (a bend's implied field included) are multiplied by the momentum there over the start's, so its field is the design's;
   - each cavity's phase is advanced by omega times how much sooner the accelerated reference particle reaches its middle than a particle at the start's speed (`BranchReference.delays`);
   - coordinates coming in are put about TrackPad's reference (momenta, and the delay), and coordinates going out about the design reference where they leave;
   - pure quadrupoles are integrated in steps rather than in closed form (the finding below).

   TrackPad then agrees with Xsuite to 1e-13 on the test lines. It refuses what this cannot do: the optics of a line that accelerates (its Twiss cannot damp with a growing reference), and anything on it without the RF.
5. **A route's join compares the momentum where it leaves one branch with the next one's where it enters it.** A line that accelerates into the next branch at the momentum that branch starts with is one pass.
6. **Lines track with their RF**: a route run's shots, and a ring's injection and extraction lines (ADR 0019, 0021), so a buncher or a linac section acts on the beam. Their start's optics stay transverse. A route run's `effects` record it.
7. **Where the lattice's phases cannot give the reference, its importer says so with `dE_ref: 0`.**
   - MAD-X keeps one reference energy along a sequence and normalizes the strengths after a cavity to it. A MAD-X line's cavities accelerate the beam, never the reference; a ring's are left as they were.
   - The preinjector's reference is the gun's all along (ADR 0012). Its PARMELA phases are the deck's own, not relative to the beam's arrival: followed, they would take the reference below rest at prj-tbd1555. Its 17 cavities have `dE_ref: 0` in the importer and in the EIN machine folder's `lattice/prj.yaml`. The file was edited on 2026-11-12, and a copy of the original was kept.

## Consequences

- A linac section described in a lattice (a cavity with its voltage and phase, magnets normalized as Bmad's are) is tracked, and its optics computed, with its acceleration. Its magnets' currents come from the momentum at each.
- An operator's phase change in a line sends the beam downstream off energy: a BPM where there is dispersion sees it. The magnets do not follow.
- The EIN is unchanged:
  - its transfer lines have no cavities;
  - its rings keep their reference;
  - the preinjector is still given in fields, from its gun, which needs an injector code (ADR 0012), its reference the gun's (decision 7).
  - `eicvibe check` reports what it did before: eight of the preinjector's quadrupoles, given as fields, need 151 to 228 A of 150 A supplies.
- `RFP.dE_ref` is None by default; a lattice that gave 0 explicitly still means no change. Digests are unchanged, because defaults are not serialized.

## Upstream finding (TrackPad 0.2.0, for the user)

TrackPad's `LBend`, which the adapter uses for a pure quadrupole in closed form, advances z by the path length alone. It leaves out the velocity slip, L (1/beta0 - 1/beta), that its exact drift, its sextupoles, bends and integrated quadrupoles have.

For a proton at 1 GeV/c with delta 1e-3, through 1 m:
- Xsuite, and TrackPad's drift, sextupole and bend: 4.676e-4 m;
- TrackPad's closed-form quadrupole: 0.

The quadrupoles' share of -1/gamma^2 is missing from a ring's slip factor, which matters below a few GeV for protons and not for the EIN's electrons. A line that accelerates in TrackPad meets it at full size, its particles being far from TrackPad's reference, so the adapter integrates those quadrupoles in steps. Proposed: add the slip term to `_lbend_body`'s z, as `drift6` has it.

## Found on the way: the tune monitor and few particles

`tests/va/test_proposals.py`'s tune move failed about half the time after the demo ring's electrons began to radiate (ADR 0013, 2026-11-11; the run that day passed by chance). The virtual tune monitor takes the strongest line of the centroid spectra summed over the BPMs.

With the test machine's 50 particles, the vertical spectrum has lines at Q ± Qs as strong as Q itself (0.4 to 1.0 of it): 0.3257 and 0.302 about Qy = 0.3139. Without radiation they are there too, but the bunch's seeded sampling made the same line win every run. Quantum excitation makes each run different.

With 500 particles the sidebands are 0.15 to 0.17 of the betatron line, and the test passed six runs in six (78 s for its module against 18 s), so it now uses 500. A test with 200 still failed.

**The cause (found 2026-12-22).** The sidebands were as large as they should be; the betatron line was missing. A ring's bunch was sampled and then centred exactly on the closed orbit, so its centroid had no betatron oscillation to start with: with 50 particles the vertical line was 0.36 um where a sample's centre moves by about 17 um, while the sidebands (0.2 to 0.6 um), made by each particle's own tune, do not cancel. The chromaticity explains them: Q' sigma_delta / Qs = 0.05 gives sidebands of about 2.5 % of the line in amplitude (0.06 % in power).

The bunch now keeps the oscillation a sample has, the monitor averages spectra, and the test is back to the default 50 particles (ADR 0007, corrected the same day).

## Not done yet

- `multipass_phase`: a shared cavity traversed twice (an energy-recovery linac) gets no phase per pass.
- `ReferenceChangeP` on a Patch or a ReferenceChange element: still ignored by the engines.
- The viewer shows no reference energy along a branch.
- TrackPad's own reference energy increase (the user's), after which the adapter's re-referencing goes and its optics can follow a line that accelerates.

## Validation (2026-11-12)

- `tests/domain/lattice/test_reference.py`:
  - the gain for every `zero_phase`, a gradient with and without `L_active`, and an explicit `dE_ref` (0 too);
  - the magnets' rigidity on either side of the cavity;
  - the reference's earlier arrival;
  - a ring's constant reference, and its `dE_ref` refused;
  - a cavity below rest refused;
  - a route joining at the momentum reached, and one that does not.
- `tests/engines/test_conformance.py`, both engines:
  - electrons from 100 MeV/c through a 50 MV cavity between quadrupoles: the same as the part before it, the cavity's kick at each particle's arrival by hand, and the part after it built at 150 MeV/c, to 1e-9; the reference particle stays on the reference; a phase changed by 0.3 rad leaves the beam with 50 MV x cos(0.3);
  - protons from 1 GeV/c through two 300 MV cavities, the second 30 degrees off crest: energies and arrival times by hand, to 1e-9, the reference particle meeting the second 2.7 ns sooner than at its starting speed;
  - the line's optics: Xsuite's 4D and 6D beta equal the transfer matrices' with the cavity's diag(1, p0/p1) normalized by its determinant, to 1e-9; TrackPad refuses with its reason.
