# ADR 0013: A synchrotron's ramp: profiles in the machine files, a moving reference in the engines, a ramp on command

Status: accepted (2026-10-16). Scope: ramp profiles (`eicvibe.domain.machine.ramps`, `eicvibe.store.ramps`, the machine folder's `ramps/`, amending ADR 0005), their import from the RCS parameter database (`eicvibe.importers.rcs_database`, `eicvibe.machines.ein`), the engines' tracking with a moving reference (amends ADR 0006), and the virtual ring's ramp (amends ADR 0007) with its command in the service (amends ADR 0008). Amended by ADR 0020 (2026-11-11): the EIN's facts named here moved from `eicvibe.machines` to its machine folder's `import.yaml`. Amended 2026-11-11: a ramp's turns at the beam's own speed, the RF frequency following it, the stable phase turn by turn (below). Amended again 2026-11-11: a ramp neither needs nor switches on radiation; electrons radiate by default, protons and ions do not (below). Amended 2026-12-23: an RF program can be read by its energies (below).

## Context

The EIN's RCS is a rapid-cycling synchrotron: it takes the beam at 750 MeV and ramps it to 9 GeV in 108 ms, once a second. The RCS parameter database (`einlattices/03_RCS Parameter Database.xlsx`, V. Ranjbar) gives the ramp of the 40-cell ring in two sheets. "9GeV Lat" defines the energy as a waveform in turns: a 10 ms injection porch; a smooth start, quartic in the turn, over 4000 turns up to the largest ramp rate, 86.25 GeV/s; a linear ramp at that rate through the intrinsic spin resonances up to 8.813 GeV; a smooth end, quartic again, into 9 GeV; a 10 ms flattop; then the ramp down, a dwell, the return to injection and 744 ms of settling, which make the cycle 1 s. It also tabulates the waveform every millisecond with the dipole field and current (0.054 to 0.649 T; 287 to 3446 A with 6 turns and a 4 cm gap). "RF Ramp 9GeV Lat" gives the RF the designers computed for it: the two cavities' total voltage, from 1.698 MV (the value the virtual RCS has been pinned at, ADR 0007) to 15.9 MV, and the synchronous phase from the zero crossing, from 0 to 52°, every 0.75 ms of the ramp, with the radiation loss in it (12.45 MeV a turn at 9 GeV). Until now the virtual RCS stayed at injection.

The legacy EICViBE simulated this ramp (`docs/design/ramp_mode.md` there, read-only). What it learned: the reference must move inside the engine, turn by turn; a reference held fixed for a block of turns and stepped between blocks both modulates the machine at the block period (ε_x grew 2.7 times) and makes a phase-slip excursion that grows σ_δ; the RF's sign convention must be checked, not assumed; and synchrotron radiation is not optional in the upper half of the ramp, where the damping time is a fifteenth of the ramp and the RF program is built around the loss.

The engines differ there. Xsuite tracks radiation (mean energy loss and damping, and quantum excitation) and moves a bunch's reference with `update_p0c_and_energy_deviations`, as its own energy programs do. TrackPad (0.2.0) radiates only in wigglers: its bends and quadrupoles carry a `rad` flag that tracking does not read, although its optics give the radiation integrals.

## Decisions

1. **A ring's ramp is a machine file: `ramps/<name>.yaml` and its RF table, `ramps/<name>.csv`** (the format ADR 0005 reserved `ramps/` for, defined now from real data). The YAML holds the ring (`branch`), the energy program as its designers' waveform and parameters (`injection`, `extraction`, `linear_end` in eV of total energy, `rate` in eV/s, `smooth_turns`), the injection porch, the flattop and the cycle in seconds, the cavities that share the RF (all of the ring's when none are listed), and its source with its SHA-256. The CSV holds the RF program: time from the ramp's start (s), voltage (V, all cavities), synchronous phase (rad, from the zero crossing, positive where the bunch gains energy) and the designers' energy at that time. The energy program is kept as parameters, not samples: it is evaluated turn by turn exactly as the designers' sheet does (`RampProfile`, `EnergyRamp`); the RF program is their table, interpolated linearly and held at its ends. A turn is the revolution period at the speed of light, as in their sheet. `eicvibe check` checks a ramp against its ring (`ramp_problems`): a ring, its cavities, its reference at the injection energy, an RF program that covers the ramp and was computed for its energies (to 1e-3); and, since 2026-12-22, cavities whose voltage settings (`devices/rf.yaml`) reach their share of it (`ramp_rf_problems`). A new machine's cavities start with twice the most its lattice or its ramps ask of them, a placeholder until their ratings are known. The virtual ring runs a ramp beyond them all the same: the check says so, it does not forbid it.
2. **The RCS's ramp comes from the parameter database** (`read_rcs_ramp`). The importer finds the parameters by the sheet's own labels (`E0=`, `Ef=`, `EendLR`, `RE=`, `N1=`, `t1=` to `t7=`, `Circ`), rebuilds the waveform and requires it to equal the sheet's millisecond table (it does, to 1e-15) and its ramp to last the sheet's `t2` (107.873 ms). `eicvibe import FOLDER --ramps` (the workbook and its sheets named in the folder's `import.yaml`, ADR 0020; until 2026-11-11 `python -m eicvibe.machines.ein FOLDER --ramp`) adds it to a machine folder, changing no other file; a new folder gets it with the rest.
3. **The engines track a moving reference** (amends ADR 0006). `track_beam(..., momentum=pc)` takes the reference momentum during each turn of the call. Magnets keep their normalized strengths, as a synchrotron's magnets track its energy; before each turn the bunch is put about that turn's reference (px, py and delta rescaled, zeta / beta0 kept). The coordinates are about the first turn's reference and the result about the last's. A ramp tracked call after call puts the bunch about the next call's first reference in between (`eicvibe.engines.adapter.rereferenced`), as the engines do between turns (corrected 2026-10-18, below). It needs the RF to act (effect longitudinal) and a ring's turns, and is the native `cycle` time scale of both engines. Xsuite rescales its particles as its energy programs do; TrackPad's adapter does it in its Julia loop and rebuilds the RF cavities every turn the reference moves (TrackPad normalizes a cavity's kick by the energy it was built with). Settings that ramp at the same time (the RF program) are the existing per-turn `Ramp`s. The conformance suite holds every engine to it: a ring whose reference rises as its cavity gives the energy keeps the bunch on the reference and damps the betatron action as 1/p (within 2e-4), and a reference that does not move tracks as without one.
4. **The virtual ring ramps on command** (the user's choice; amends ADR 0007 and 0008). A ring with a ramp profile holds its beam at injection, as before, until an operator ramps it (`RingRun.ramp()`; `POST /machines/{m}/beam` with `action: ramp`; the admin page's Ramp tab (decision 6) and the Ramp button in the viewer's machine menu; `eicvibe-virtual ring --ramp-at TURN`). Then, turn by turn, the reference follows the energy program and the cavities the RF program (the voltage shared equally, the synchronous phase on the stable side of the zero crossing: pi - phi_s above transition); engine calls end at extraction. At extraction, after the flattop, the bunch leaves (an `extract` event with its energy, particles, emittances, momentum spread and length) and the ring is at injection again: its ramp down, which has no beam, is not tracked and takes no turns; its RF settings are back and a fresh bunch is injected. The BPMs read every turn of a ramp, as of any turn, and the readings of the whole of it, from its first turn to extraction, are kept as a capture `ramp` (2026-10-20): a ramp is longer than the BPMs' buffer, which keeps its turns until the capture is saved at extraction (a run stopped before saves what it has); 58.5 MB for the RCS's 23 450 turns and 192 BPMs, the run's captures kept up to its retention (1 GB by default, the oldest dropped first). The admin page's Ramp tab names each ramp's capture, and the viewer's BPM view reads it as any capture. The events `ramp`, `flattop`, `extract`, `porch` and `inject` mark it; a machine's `cycle` says where it is (injection, ramping or flattop, and the energy), the run's info the profile. While it ramps the RF program sets the cavities: RF settings written then apply at injection (a warning event says so); magnet settings and kicks act as always; a ramping ring takes no new bunch. The ramp is a program of the ring's schedule (`eicvibe.virtual.schedule`, 2026-10-25): the reference momentum and the cavities' voltage and phase turn by turn, the same machinery as the ramps of setting changes (ADR 0007 decision 6), so corrections along the ramp can be added as further programs.
5. **Ramps run on Xsuite, with radiation; TrackPad leaves them** (the user's choice). A ring with a ramp profile tracks with Xsuite by default, with mean radiation and quantum excitation; a run without radiation damping refuses to ramp. TrackPad still tracks a moving reference (decision 3), for ramps without radiation and to check Xsuite. *Amended 2026-10-19:* TrackPad radiates since 607dc13 (below), so a ring ramps on either engine, each with its mean radiation and quantum excitation; Xsuite stays the default, four times as fast on the RCS. Xsuite's quantum excitation is its `quantum-kick` model since the same day (ADR 0015). A bunch's matching takes the normal modes of the one-turn map without radiation, about the closed orbit found with it (where the energy loss puts the bunch): radiation damps the map a little, and normal modes are a symplectic map's. *Amended again 2026-11-11 (below):* a ring with a profile ramps with or without radiation; whether it radiates is its run's or task's effects, by default its species'.
6. **The admin page has a Ramp tab** (amends ADR 0008), shown when a machine ramps, opened from the tab or a machine's Ramp… button. For the chosen ring it shows where the ring is (at injection, ramping or flattop; its energy; the turn of the ramp against extraction, with a progress bar), the control that starts a ramp with a reason for the log (for an operator on a shared machine, the owner on a sandbox; disabled with the reason when the machine refuses: stopped, ramping, or without its RF; until 2026-11-11 also on an engine without radiation), the profile's three programs against time from the ramp's start (energy, the cavities' voltage, the synchronous phase; one chart each, with the flattop and the ring's turn now), the profile's parameters and source, and the ramps of the machine's run with the bunch each extracted (particles extracted of those injected, energy, emittances, momentum spread, length). `GET /machines/{m}/ramp` gives it all (`RampView`): the programs sampled at 241 times, the cycle, the refusal, and the last 20 ramps from the run's events.

## Not done yet

- The supplies' currents during the ramp: magnets keep their normalized strengths, so their currents follow the energy through the design transfer functions (ADR 0014); the supplies' voltage, which limits how fast a current changes, is not modelled.
- What the real ramp has beyond the programs: tracking errors between magnet families, eddy currents at the start, and the RF's beam loops (radial and phase); the virtual beam follows the programs open loop.
- The extracted bunch goes nowhere: extraction into the RTE, which is the 10 GeV design while this ramp ends at 9 GeV.
- Cycling at 1 Hz, and the ramp down: the sheet's linear ramp down takes as long as the ramp up at the full rate, so it would go below zero energy; it has no beam and is not used here.
- Speed: one thread, about 110 turns a second with 20 particles; Xsuite's OpenMP contexts are not used.

## Amended 2026-11-11: a ramp's turns at the beam's own speed

Until this date a ramp's turn was the revolution period at the speed of light, L / c. That was the designers' sheet's turn, and right for electrons to 2e-7 at 750 MeV. The RF frequency stayed where each session built it, and the stable side of the zero crossing was chosen once, at injection. A proton or ion ramp, whose beta changes as it is accelerated, would have been timed and bunched wrongly. Now:

- **The waveform is in time; the turns are counted by adding up their periods** (`ramp_timing`, `RampTiming`).
  - The designers' sheet counts its waveform in turns at the speed of light, which here is only its unit of time.
  - Each turn lasts the revolution period at the energy it starts with, L / (beta c), the energy the waveform gives at that time.
  - The flattop is the first turn that starts at or after the waveform's end; extraction comes the flattop's time later, at the extraction energy's period.
  - The RF program is read at each turn's time.
  - On protons from 1.2 to 10 GeV (beta 0.62 to 0.996), the first turns are 1.6 times the sheet's, and the ramp has hundreds of turns fewer than its units of time count.
  - The RCS's and the demo's electron ramps keep their turns: 250 to the flattop and 300 to extraction on the demo ring.
- **A cavity keeps its harmonic number as the reference moves** (amends decision 3 and ADR 0006).
  - Both engines set its frequency to what it was built with times beta / beta0 on every turn of a moving reference, and restore it after the call.
  - Both measure the RF phase from the reference particle, which stays in step either way. The frequency sets the wavelength the rest of the bunch sees: kept at injection's, a proton ramp's bucket would have been 53 % too long at 3 GeV.
- **The stable side is chosen turn by turn** (amends decision 4): pi - phi_s while eta = alpha_c - 1 / gamma^2 > 0, phi_s below. A ring that crosses transition on its ramp jumps to the other side there, as a synchrotron's RF does.
- **The BPM records carry the beam's own time.** The slow orbit's time column adds up the turns' periods: a ramp's as its timing has them, others at the bunch's reference momentum.
  - `RunInfo.revolution_period` stays the period at injection.
  - The service's ramp view gives `flattop_time` and `extraction_time`, the cycle its `time`, and the Ramp tab plots against them.

Validation:
- the timing of an electron ramp (the sheet's turns) and of a proton ramp (each turn's period, the turn count against the integral of dt / T, the programs at each turn's time);
- on both engines, a turn of a proton ring at 1.2 GeV with its reference moved to 3 GeV against a turn of the ring built at 3 GeV, equal to 1e-9 (both differ by up to 53 % without the fix), and a synchronous proton keeping up with a moving reference;
- the RF program's phase across a transition put half way up the demo ramp;
- the BPM records' times over the demo ramp.

## Amended 2026-11-11: radiation is the run's, not the ramp's

Until this date a ring radiated, where its engine could, only if it had a ramp profile or pulsed kickers, and a run without radiation damping refused to ramp: "the RF program makes up for synchrotron radiation". An electron ring with neither never damped, and a ramp could not be studied without its radiation. The user (2026-11-11): ramping is not tied to radiation; what acts is the task's; electrons radiate by default in tracking, protons do not, and a task can turn it off.

- **What acts in a ring unless its run says otherwise** (`default_effects`): the RF, and for electrons and positrons (`RADIATING_SPECIES`) mean radiation and quantum excitation where the engine tracks them. Protons and ions: the RF only. Neither a ramp nor pulses change it.
- **A task turns it off** with `effects: [longitudinal]`, or states any other set (ADR 0021). A notebook or script passes `effects` to the run.
- **A ring ramps with its profile and its RF**, radiating or not. The RF program still has the designers' radiation loss in it: without radiation the bunch gains more than the reference, and settles at a smaller synchronous phase, ahead of it.
- **The virtual accelerator's machines** take the default: their electron rings radiate, ramping or not; the Ramp tab's refusal is no longer about radiation.
- The engine's default is unchanged: Xsuite for a ring with a ramp profile (four times as fast on the RCS), TrackPad otherwise where it is installed.
- **A bunch of few particles shakes more than a real one.** Quantum excitation moves the centroid of N macroparticles by about the beam size over the square root of N, where a real bunch of 10^10 electrons barely moves. The same noise was always there in a sampled bunch, which the tune monitor reads; with quantum excitation it is renewed every turn. A study of small orbit changes with a few particles turns the radiation off, or tracks more particles.
- Found on the way:
  - The viewer's check of a kick (`api/checks.py`) asked the engine for a closed orbit with the run's quantum excitation. Xsuite's search failed with an empty message, and its twiss refuses a stochastic radiation model. Now the check leaves quantum excitation out, as the ring's matching and the operations' model already did.
  - Xsuite now declares that its orbit and optics lack quantum excitation, as TrackPad's did, so such a request is refused with the reason.

Validation:
- the demo ring (electrons) radiates without a ramp or pulses, and a proton ring does not;
- a run with the RF only ramps, and one without its RF does not;
- a ramp task with `effects: [longitudinal]` ramps the demo ring and extracts all 16 particles at turn 400, its run recording the RF alone;
- the viewer's checks of a kick on the demo ring, now radiating: tune, phase, beta, orbit and detuning against the model, as before;
- the settings-ramp test turns the radiation off: one particle with quantum excitation shakes by the beam's whole size.

## Amended 2026-12-23: an RF program read by its energies

The RCS parameter database's two sheets for the 80-cell ring do not belong together. "18GeV" gives the energy waveform for a ring 1507.01 m around. "RF Ramp 18 GeV" was computed for one 1421.3 m around: its times fit the same waveform there to 6e-5, and its energy gain a turn says 1421.3 m too. It reaches each energy 0.57 ms before the energy sheet's ramp does, up to 4.6 % ahead in energy. The check that the RF program was computed for the ramp refused it, rightly, so the 18 GeV ring could not ramp.

- **`rf_by: energy` in the ramp's YAML reads the table by its energies**: at each turn, the values it has at the ramp's energy, whatever its times (`RfProgram.by`; `time`, the default, as before). The table itself stays the designers'. The recipe says it (`ramps: {rcs: {..., rf_by: energy}}`, ADR 0020), and only where a sheet is another ramp's.
- **Why this is sound here.** The sheet's voltage is one straight line in energy above 2 GeV, and the radiation loss goes by the energy. Only the energy gained a turn is the shorter ring's: 0.049 MV of 0.867 MV too little on the linear ramp, on voltages of 10 to 129 MV. That moves the synchronous phase by at most 0.2 degrees, which the beam finds by itself. All of 20 particles tracked on it reached 18 GeV (ADR 0020).
- **What is checked then**: that the energies increase and go from injection to extraction.

This is our choice, until the RCS's designers make a sheet for the ring as it is.

## Upstream finding (TrackPad 0.2.0), resolved in 607dc13 (2026-10-19)

TrackPad does not radiate in bends and quadrupoles: only wigglers emit (`_wig_radiation_kicks`), and the `rad` flag that `Bend` and `Quadrupole` carry is not read in tracking. Its optics compute the radiation integrals already. For an electron ring above a few GeV this is a physics gap, not a convenience: without the mean energy loss the RCS's RF program over-accelerates by 12.45 MeV a turn at 9 GeV (the bunch would slide about 50° in phase), and without damping and quantum excitation the flattop's emittance and energy spread are wrong. Proposal: the mean energy loss and its damping in bends and quadrupoles behind the existing flag (the wiggler's kick is the template), then quantum excitation.

TrackPad 607dc13 did it: `rad=1` gives the classical loss and damping in bends, thick multipoles and superconducting magnets, `rad=2` adds quantum excitation as Gaussian photon diffusion per integration slice (Sands' variance), its random numbers a hash of the seed, turn, element, particle and slice, so serial and threaded tracking agree; optics ignore `rad`. The adapter builds radiating copies of the magnets for a tracking call, gives every call (and every segment between BPMs, where TrackPad's element count starts again) its own seed, and finds a ring's closed orbit with radiation itself (Newton's method on a radiating turn), as TrackPad's finders ignore `rad`. The conformance suite holds both engines to Sands: one turn of a 3 GeV ring of 10 m bends loses U0 = (4 pi / 3) r_e m c^2 gamma^4 / rho to 2e-3, and quantum excitation spreads delta by sqrt(2 Cq gamma^2 (U0 / E) / rho) to 6 %.

## Correction (2026-10-18)

The virtual ring passed each call's final coordinates, which are about that call's last reference, to the next call as if about its first: every call boundary skipped one turn's step of the reference (4.3e-4 in delta at 1 GeV), a kick at the calls' period. Tracking through an engine host in calls of 16 turns showed it as a horizontal line at 1/16 (ADR 0015). The ring now puts the bunch about the next call's first reference (`rereferenced`: each particle's momentum kept, as the engines do between turns), and the conformance suite holds every engine to a ramp tracked in two calls being the ramp tracked in one (to 1e-9). The RCS figures below dated 2026-10-16 were taken with the fault, at calls of about 27 turns.

## Validation (2026-10-16)

- The waveform from the database's parameters equals its millisecond table to 1e-15 and lasts its 107.8734713797391 ms; the RF table's energies agree with it to 1.6e-6; the RCS of the machine folder passes `ramp_problems` (its circumference, 1506.934 m, is the sheet's).
- Both engines, a ring whose reference rises 1 % in 200 turns as its cavity gives the energy: the bunch stays on the reference (delta 4.9507e-5 after the last cavity, the last turn's gain, to 1e-7) and its action falls as p0/p (0.990183 against 0.990148); the engines agree to 1e-9.
- The demo ring, ramped by command from 2.000 to 2.010 GeV in 250 turns: flattop, extraction 50 turns later with every particle, and a fresh bunch at injection.
- The EIN's RCS (the machine folder's lattice, Xsuite, standard fidelity, radiation and quantum excitation, 20 particles), ramped by command: 21 461 turns to the flattop, extraction 1989 turns later with every particle, at 9 GeV, the bunch on the reference (mean delta -1.6e-4 and 4.5e-5 in two runs). At extraction, ε_x 51 and 56 nm (the database's equilibrium at 9 GeV: 49 nm), ε_y damped to 1e-15, σ_δ 0.80e-3 and 1.46e-3 (their mean 1.13e-3; the database's 1.14e-3), σ_z 19 mm. 210 s of wall clock for the 23 450 turns (800 s before Xsuite kept its monitored line between calls, ADR 0006).
- The admin page's Ramp tab, on the EIN's RCS (a scratch service, Xsuite, 20 particles): the ramp started from the tab; the tab followed it (energy, turn, the now marker on the programs) through the flattop to extraction, every particle extracted at 9 GeV (ε_x 33.7 nm, ε_y 1.3e-15 m, σ_δ 1.01e-3, σ_z 13 mm: the 20 particles' scatter about the runs above), and the ring back at injection with the control enabled.

## Validation after the correction (2026-10-18)

- The EIN's RCS, 20 particles, here: every particle extracted at 9 GeV; ε_x 83 nm, ε_y 1.1e-15 m, σ_δ 1.26e-3, mean delta 1.7e-4, σ_z 22 mm. Twenty particles scatter emittances by about a third.
- The same with 1000 particles, tracked on 32 threads of accphy1 (ADR 0015): 986 extracted at 9 GeV; ε_x 56 nm (the database's equilibrium: 49 nm), ε_y 2.2e-15 m, σ_δ 1.47e-3 (the database's: 1.14e-3), mean delta -3.4e-5, σ_z 41 mm. Fourteen particles were lost one by one from turn 21 008, near the end of the ramp, through the flattop: not understood yet (Xsuite converts no apertures, so a lost particle had left the bucket or reached its 1 m limit).

## Xsuite and TrackPad compared on the RCS (2026-10-19)

Both with radiation and quantum excitation, standard fidelity, the machine folder's RCS:

| | Xsuite (`quantum-kick`) | TrackPad (`rad=2`) |
|---|---|---|
| one turn's loss at 9 GeV, RF off | 12.4350 MeV | 12.4349 MeV |
| one turn's spread of delta at 9 GeV (2000 particles) | 8.25e-5 | 8.35e-5 |
| the same at 0.75 GeV | 1.6686e-7 | 1.6694e-7 |
| equilibrium at the 9 GeV flattop, 400 particles, turns 3500 to 4500: ε_x | 55.5 nm | 58.8 nm |
| σ_δ | 1.16e-3 | 1.09e-3 |
| σ_z | 18.1 mm | 16.8 mm |
| lost in 4500 turns at the flattop | 13 of 400 | 6 of 400 |
| a whole ramp, 100 particles: extracted | 100 | 98 |
| ε_x, σ_δ, σ_z at extraction | 48.5 nm, 1.18e-3, 16.0 mm | 50.5 nm, 1.07e-3, 19.5 mm |
| 20 particles, a turn at injection (M3 Max) | 6.2 ms | 27 ms |

Xsuite's twiss of the same flattop (9 GeV, 15.917 MV, radiation): U0 12.452 MeV (the database: 12.45), equilibrium ε_x 61.9 nm, σ_δ 1.128e-3, σ_z 16.1 mm, damping times 1460, 1446 and 719 turns, momentum compaction 1.860e-3, Qs 0.0312, harmonic number 2971, overvoltage 1.278. The engines agree with each other within the statistics of their bunches (400 particles: about 5 % on an emittance), and with this equilibrium; the database's 49 nm is not this lattice's.

**Finding: the flattop loses particles in both engines.** The linear RF bucket of the flattop is 6.3e-3 high (5.6 σ_δ: a quantum lifetime of minutes), but single particles started on the reference with a momentum offset, damping on, survive up to |δ| = 4e-3 and are lost from 5e-3, in both engines alike (to their last coordinates): they leave the bucket and fall behind it, losing their energy turn after turn. An acceptance of about 4.5e-3 (4 σ_δ) gives a quantum lifetime of about 0.7 s: 3 % lost in 4500 turns and 1.5 % in the 10 ms flattop, as tracked (the 1000-particle ramp lost 1.4 %). Neither the momentum compaction (1.851e-3 to 1.870e-3 over ±5e-3) nor the chromatic tunes explain it; the RF program's phase at the flattop (52.1 degrees) gives 12.56 MeV, 0.9 % above U0. Not understood yet.

## TrackPad's speed (2026-10-19)

TrackPad was four times slower than Xsuite on the RCS, for two reasons, both measured. The adapter gave every thick magnet 10 integration steps at the standard fidelity, where the bends (56 % of a turn) and sextupoles (17 %) need far fewer: bends at 2 steps and sextupoles at 1 change the tunes and chromaticity by nothing measurable, while the quadrupoles, integrated by drifts and kicks, need about 10 for tunes to 1e-5 (the error goes as the fourth power of the step). And TrackPad's radiation split every step in two around its kick, so a radiating magnet cost three times a conservative one (Xsuite: 17 % more).

The adapter now chooses steps as Xsuite chooses its kicks (ADR 0006), a pure quadrupole in closed form as TrackPad's `LBend(L, 0.0; K=k1)` (the expanded Hamiltonian, as Xsuite's thick quadrupole), and the optics of a lattice with an `LBend` are TrackPad's finite differences. TrackPad daad9e7 (2026-10-19, merged from a branch written for it) takes the radiation once per step, after it, at the step's mean, as Xsuite does, and lets `LBend` radiate; TrackPad's own suite passes on it (1936 tests), with six new `LBend` tests. The adapter uses closed-form quadrupoles only where `LBend` radiates (an older TrackPad keeps integrated ones); EICViBE's Julia environment has daad9e7.

| RCS, 20 particles, ms a turn | before | TrackPad 607dc13, new steps | TrackPad daad9e7, new steps | Xsuite |
|---|---|---|---|---|
| tracking | 11.4 | 4.1 | 2.7 | 5.3 |
| 200 particles, BPMs, quantum excitation | 266 | | 25.6 | 66.8 |

Tunes 28.20020, 27.43751 and chromaticity 0.990, 1.003 with daad9e7 (Xsuite 0.989, 1.004; TrackPad's 40 steps 0.993, 1.003). One turn at 9 GeV with quantum excitation, 20 000 particles: loss 12.4458 ± 0.0053 MeV and spread 8.383e-5 (Xsuite 12.4334 MeV, 8.380e-5). The flattop's equilibrium, 400 particles, turns 3500 to 4000: ε_x about 60 nm, σ_δ 1.12e-3, σ_z 16.7 mm (Xsuite's twiss: 61.9 nm, 1.128e-3, 16.1 mm), in 226 s for 4500 turns.

### On Julia's threads (2026-10-20)

A ramp on one thread fitted about 15 particles in a minute; eight to ten separate processes, each its own bunch, about 110, but nothing combined them. TrackPad's threaded `track!` already spread a bunch over threads, one chunk each and one wait a turn, but read no BPMs on the way, so the adapter cut the ring at its 192 BPMs and tracked the stretches on one thread. TrackPad 8e31071 (2026-10-20, merged from a branch written for it) lets `track!` observe the bunch after chosen elements (the survivors counted, their x and y added up, each thread's chunk on its own, combined after the turn), and makes its threaded loop cheap: a chunk passes through the turn as one object, one dynamic dispatch per element and nothing boxed (8 MB a turn allocated before, 0.2 MB now), and the check for wakes resolves only time-varying elements. The adapter then tracks the ring whole, one `track!` a turn of a ramp, on `auto` threads (12 on the M3 Max).

| RCS ramp path, ms a turn | 20 particles | 64 | 96 | 128 | 192 |
|---|---|---|---|---|---|
| one thread | 3.3 | 8.7 | | | |
| 12 threads | 1.53 | 2.15 | 2.41 | 2.85 | 3.46 |

Through the virtual accelerator (`eicvibe-virtual ring --engine trackpad`, 88 particles, the VA's own writing of BPM history adding about 17 %): ramp start to extraction in 62.3 s, every particle extracted at 9 GeV (ε_x 53.5 nm, σ_δ 1.245e-3, σ_z 17.6 mm). About 85 particles finish a ramp in a minute. TrackPad's suite passes with it, with 15 new tests of the observation (serial against the ring cut by hand, threaded against serial, with quantum excitation); EICViBE's Julia environment has 8e31071, and its tests pass on it (the threaded run against one thread, bit for bit).

The same run with the ramp's capture (2026-10-20): ramp start to extraction in 60.7 s, the capture `000000000178-ramp` holding turns 178 to 23 628, every reading finite, the intensity from 1 to 0.977 as two particles were lost at the flattop; the BPMs' rms orbit grew from 0.09 mm at injection to 0.23 mm near the flattop.
