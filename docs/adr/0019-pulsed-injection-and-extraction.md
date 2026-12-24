# ADR 0019: Pulsed kickers: a ring's injection and extraction, turn by turn

Status: accepted (2026-11-10). Scope: `pulses/<name>.yaml` in a machine folder (amends ADR 0005), `eicvibe.domain.machine.pulses`, `eicvibe.virtual.pulses`, `eicvibe.virtual.transfer`, the settings schedule (amends ADR 0007 and 0013 decision 4), `RingRun` and the virtual accelerator's `inject` and `extract` (amends ADR 0007 and 0008), the EIN's BAR (`eicvibe.machines.ein`, ADR 0018) and `notebooks/Ex02_bar_merging.ipynb`. Amended by ADR 0020 (2026-11-11): the EIN's facts named here moved from `eicvibe.machines` to its machine folder's `import.yaml`.

## Context

The BAR stacks the linac's bunches off-axis. Three ferrite kickers, BIUFB1 to BIUFB3, make a bump that brings the stored bunch close to the septum's knife for one turn while the next bunch comes out of the septum beside it. A second program of the same kickers takes the merged bunch over the knife into the ETL; it fires BIUFB3 early, BIUFB2 off (Lobach et al., NIM A 2026, §4.3, Fig. 7). Their pulses are 220 ns half-sines, the BAR's turn is 122 ns, and the pulse-to-pulse stability is about 1 % rms.

Before this ADR nothing modelled this. A virtual ring's `inject` replaced its beam with a bunch matched to the ring. A route shot along `bar` crossed the forks into the BAR and out again with the kickers off, so since ADR 0018 it ran 36 mm off the orbit. `Ex02_bar_merging` switched its own bump on for one engine call and off for the next, and placed the injected bunch on the design trajectory by hand. Settings that change under a circulating beam must change turn by turn, never at the boundaries of engine calls (ADR 0007), and a pulsed kicker's settings change fastest of all.

## Decisions

1. **A ring's pulsed kickers are machine files**: `pulses/<name>.yaml`, which people edit. A file names:
   - the ring, and the route its beam comes in and goes out by;
   - the pulses' shape (`half-sine`), their length from zero to zero (`width`, s), and their `jitter` (the rms of each pulse's peak, relative, pulse to pulse);
   - for each program (`injection`, `extraction`), the kicks: the kicker, the setting it sets (`Kn0L` means `MagneticMultipoleP.Kn0L`), the setting at the pulse's `peak`, and when the pulse peaks.

   A pulse peaks as the bunch passes its kicker, on the passage nearest the bunch's at the septum, or `turn` passages before or after it, `delay` seconds late. `eicvibe check` checks the ring, the route and each kicker.

   This is a program in time, kept as the designers' parameters, like a ramp (ADR 0013). It is not a setting: operators would tune the peaks and delays as they tune any setting, and doing so from the virtual accelerator is not done yet.
2. **What the bunch sees on a turn is the pulse where it passes the kicker.** The bunch passes kicker k on turn n at n T + s_k / v, so a firing (`eicvibe.virtual.pulses.fire`) gives each kick's setting on every turn its pulse reaches the bunch, with its peak drawn from the jitter.
   - A pulse centred on the bunch (the BAR's 220 ns against 122 ns) has ended when the bunch comes round, so it kicks once.
   - A pulse 20 ns late (0.164 of a turn) gives 96 % of its peak on its turn and 11 % on the next.
   - The extraction's BIUFB3, `turn: -1`, fires on the bunch's passage before the septum's.
3. **The settings schedule carries the pulses** (`Schedule.pulses`, ADR 0007, 0013 decision 4).
   - A firing's kicker moves by the pulse added to its own setting, and by nothing else: the pulse's ramp replaces any change or supply noise on that kicker for the call.
   - A firing stays until the turn after its last pulse has gone to the engine, so the engine is left at the kicker's setting. The engine call never has a step at its boundaries.
   - `Schedule.at(turn)` gives one turn's values.
4. **The turn a bunch crosses the septum is tracked in parts**, in an engine's single passes (`eicvibe.virtual.transfer.RingTransfer`, from a route that stores its beam in a ring), with the kickers at that turn's pulses:
   - **injection**: the stored bunch goes round from the ring's start to where the injected beam lands (the septum's exit). The injected bunch, sent from the route's start down the lines before the ring (`deliver`), joins it there, and both go on.
   - **extraction**: the stored bunch goes round to the fork the extracted beam leaves by (the septum's entrance). Particles inside the ring's aperture just after the fork (the BAR septum's knife) stay. The others go into the line through its apertures, and those inside the line's aperture (the same knife seen from the ETL) hit the knife.

   `ApertureP` acts in these passes at its element's ends, in RECTANGULAR and ELLIPTICAL shapes. Nothing else applies apertures yet (ADR 0006).
5. **A ring with injection pulses is an accumulator.** In `RingRun`:
   - `inject` sends a bunch down the lines, as a route run makes its bunches (`Injector`: a sample of the delivered beam, ADR 0012, or a Gaussian matched where the route starts, with the shot-to-shot jitter), and adds it to the stored one. The first bunch comes the same way.
   - `extract` fires the extraction pulses.
   - An event waits for the engine call before it and for the earliest of its pulses. Its turn is recorded like any other: the BPMs before the landing see the stored bunch, those after see both.
   - The `inject` and `extract` events record the kicks as fired, what each aperture took, and where the extracted bunch enters the line (its centroid and emittances there). An injection triggers a capture as before; an extraction triggers one of the turns before it.
   - Such a ring radiates where its engine can, as a ramping one does. *Amended 2026-11-11 (ADR 0013):* pulses no longer decide it; electrons radiate by default, protons and ions do not, and a task can turn it off. The virtual accelerator's `beam` action takes `extract`, and a ring machine's entry lists its programs (`pulses`) and those waiting (`firing`).
   - The lines have sessions of their own. Their settings and their magnets' errors reach those sessions, never the ring's, which takes no other branch's. A change to a line's magnet applies at once, as a line's magnets settle between pulses. The ring's schedule carries the ring's supplies' noise only.
6. **The EIN's BAR has its pulses** (`pulses/bar.yaml`; their aims and `eicvibe pulses FOLDER --solve` since 2026-11-11, ADR 0020): 220 ns half-sines, 1 % jitter. Their kicks are found on the folder's lattice by tracking (`ein_pulses`):
   - **injection**: a closed bump with the stored orbit 13.5 mm inside the injected beam where it leaves the septum (WEP1324);
   - **extraction**: BIUFB3 a turn early, then BIUFB1, BIUFB2 off, with the bunch's centre crossing into the ETL on its axis.

   The paper's kicks are written beside them.

**Wherever a ring is started, its pulses come with it** (2026-12-22): the virtual accelerator, `eicvibe-virtual ring` and a notebook's `start_ring` take the folder's pulses for the ring, their route and the beam delivered where it starts from one place (`eicvibe.virtual.ring_transfer`), and settings and errors reach the lines' branches too. `--no-pulses` and `pulses=False` start a matched bunch instead. The viewer's machine menu and the administration page have Inject and Extract for a running ring with those programs.

## The BAR's kicks

| | BIUFB1 | BIUFB2 | BIUFB3 |
| --- | --- | --- | --- |
| Injection, `Kn0L` (mrad) | 3.453 | 3.495 | 3.028 |
| Injection, the paper's deflection (mrad) | −3.54 | −3.39 | −3.13 |
| Extraction, `Kn0L` (mrad) | 3.605 | 0 | 0.655, a turn early |
| Extraction, the paper's deflection (mrad) | −3.28 | 0 | −1.00 |

- `Kn0L` > 0 deflects the electrons to −x, so the signs agree.
- The injection's kicks are the paper's to 3.3 %.
- The extraction shares its kick differently between BIUFB1 and BIUFB3, for about the same total. The paper's lattice is V9 and the files are V9.6, whose readme says the kickers moved and their settings changed. The paper does not state its extraction's landing condition.
- Xsuite and TrackPad find the same kicks to 0.03 %.

## Consequences

- **The virtual BAR accumulates** (a 40-particle smoke run, TrackPad, its RF at π: see Findings).
  - The first bunch came down the LTR and ITL at turn 0 and swung ±10 mm at the first BPM.
  - A second injection 5 ms later lost 4 stored particles on the knife: the stored bunch had not damped yet, as Ex02's 9 to 11 ms merging times say.
  - The extraction took 69 of 76 particles into the ETL, 0.7 mm and 0.08 mrad from its axis. 12 hit the knife, again because the second bunch had not damped.
  - 80 000 turns took 96 s.
- **`Ex02_bar_merging` places nothing by hand.**
  - The bunches come down the lines as delivered, 0.17 mm from the design trajectory; the notebook sets only their timing (ζ), as the linac's timing would.
  - The kicks come from the folder, with their jitter, and the injection and extraction turns are the virtual accelerator's code.
  - The notebook shows the waveforms and what the bunch sees of them, and it extracts the merged bunch into the ETL.
  - Five bunches of 100 particles merge in 8.2 to 10.6 ms each (9.3 to 11.0 ms before). One stored particle and 4 of 500 injected ones were lost on the knife.
  - Once εx was within 170 nm, at 50 ms, the merged bunch went into the ETL 0.20 mm and 0.011 mrad from its axis, and 3 of its 493 particles hit the knife (Findings).
  - TrackPad, 12 threads: 32 minutes.
- **Route shots along `bar` still cross the BAR in one pass**, 36 mm off its orbit (ADR 0018). A shot cannot be stored for the ring's damping time. The virtual BAR is where injection and extraction happen.

## Findings

- **The extracted bunch grazes the knife.** At the septum's entrance β_x is 16.0 m. The ETL's axis there is 36.235 mm out and the knife's outer face 32.4 mm, 3.8 mm from the extracted bunch's centre:
  - at the RCS's limit, εx 170 nm, that is 2.3σ, and a Gaussian loses 1 % on the knife;
  - at the BAR's equilibrium, 114 nm, it is 2.8σ, and a Gaussian loses 0.2 %;
  - clearing 3σ needs εx below 102 nm.

  With a 2 mm knife (the APS's page) it is 2.6σ at 170 nm. `Ex02` extracts as soon as εx is within 170 nm, and the merged bunch's tails are wider than a Gaussian's. It lost 3 of 493 particles on the knife (0.6 %), the knife 2.2σx from the bunch's centre (σx 1.82 mm), and 14 of 494 (2.8 %) in an earlier run with other random quantum excitation. Whether the design extracts later, or sends the extracted beam further out than the injected one comes in, is for the BAR's designers.
- **The BAR's RF cavity in the machine folder could not hold a stored beam** (fixed 2026-11-10). The design file gives `PHASE=0` (an Elegant RFCA, whose phase the designers set in their runs), and the import made it `RFP.phase` 0 with `zero_phase: BELOW_TRANSITION`, but the BAR is above transition (η = 0.079).
  - The virtual BAR warned, and its bunch was lost within 2000 turns. Ex01, Ex02 and the smoke runs set the phase to π.
  - The user's decision: π, in the rings' convention, the energy gain going as sin(phase) (`zero_phase: BELOW_TRANSITION`, MAD-X's 2π LAG, as the RCS file's cavities have).
  - The import sets it (since ADR 0020, `bar.rfc` under `elements` in the folder's `import.yaml`, with a description on the cavity). The machine folder's `lattice/bar.yaml` has it, edited by hand: a re-import would also have changed 25 quadrupoles matched in the folder.
  - The virtual BAR on the folder's own RF gives no warning and holds its 40 particles for 20 000 turns. Ex01 and Ex02 no longer set the phase.

## Not done yet

- The kickers' peaks and delays as settings an operator tunes from the virtual accelerator, and the kickers' timing jitter (the paper gives only their amplitude's).
- The lines' supply noise on the injected bunches (a route run's, pulse to pulse).
- Apertures in the engines, so that the knife acts on every turn (ADR 0006, 0018).
- The RCS's injection kicker and the RTE's extraction kickers as pulse programs (ADR 0007); the RCS's ramp still replaces its bunch at injection.
- Handing the virtual BAR's extracted bunch on to a route run along the ETL and the RCS, and 30 Hz injection on the linac's clock.

## Validation (2026-11-10)

- Unit tests:
  - the waveform, the turn values (centred, late, a turn early) and the jitter;
  - the schedule (a pulse on top of a setting, ownership over a change ramping in, the engine left at the setting);
  - the apertures at each end;
  - an injection turn (the BPMs before and after the landing), an extraction turn (each particle where the bump took it), and the file round trip and checks. All of these on a toy accumulator (`tests/virtual/accumulator.py`).
- A `RingRun` on the toy:
  - two bunches accumulate, and the BPMs after the landing read twice the charge from the injection turn on, those before from the next;
  - a matched bunch is extracted, all of it, near the line's axis, and leaves the ring empty.
- On the EIN (`test_the_bars_pulses_make_the_papers_bumps`), checked against Xsuite's closed orbit:
  - the injection bump stands 13.5 mm inside the injected beam and closes to 1e-8;
  - the extraction lands on the ETL's axis to 1e-8.
