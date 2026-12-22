# ADR 0022: What a BPM offers, and what a task asks of it

Status: accepted (2026-11-11). Scope: BPM acquisitions in `devices/diagnostics.yaml` (amends ADR 0003 and 0005), `Acquisition` and `MachineDescription.bpm_types`, a commissioning task's `diagnostics.bpms` (amends ADR 0021), averaged acquisitions in a run's history (amends ADR 0007).

## Context

On 2026-11-11 the user asked that each BPM have its own features, such as how many readings it keeps and the averaged readings it gives, so that a commissioning task asks for what a BPM can offer.

Real BPM electronics offer several acquisitions:
- **NSLS-II's**: raw ADC data; turn by turn on demand (1 µm); fast acquisition at 10 kHz (0.2 µm, a buffer of a million samples) for the orbit feedback; slow acquisition at 10 Hz in an 80-hour circular buffer (PAC2011 MOP211, IBIC2014 WECYB2).
- **RHIC's**: 1024 turns per trigger (a million on modified modules), and an average orbit over a programmable number of turns, 10 000 by default (PAC2005 RPAT028, PAC2009 TH5RFP013).

Until now a virtual run read every BPM of its ring or route turn by turn, with one buffer, one resolution and one wall-clock slow orbit for all of them.

## Decisions

1. **A BPM's acquisitions are device facts, in `devices/diagnostics.yaml`.** An acquisition has:
   - a `name`;
   - `turns`: each reading is the mean of this many turns (1: turn by turn, or a single pass's shot);
   - `buffer`: the latest readings it keeps;
   - `resolution`: mm rms of a reading at full intensity. None takes the error model's: its turn-by-turn resolution, or its orbit resolution for an average.

   `bpm_types` names kinds of electronics and their acquisitions. A BPM entry gives its `type`; one without takes `default`'s, and an entry's own `acquisitions` replace its type's (`MachineDescription.acquisitions(bpm)`). A machine that declares nothing reads every BPM turn by turn, as before.
2. **A task asks of its BPMs** (`diagnostics.bpms`): `select` (branch/name patterns, or all), the `acquisition` by name, and the `readings` to keep. Each BPM it selects must offer that acquisition, with a buffer of at least that many readings. `eicvibe check` and the runner refuse otherwise (`task_bpms`).
3. **A task's run records what it asks.**
   - It tracks the requested BPMs only, each turn by turn with its electronics' own resolution where they declare one.
   - An averaged acquisition is computed as the run goes. A reading is the mean of its BPMs' readings over its `turns` turns (or shots), counted from turn 0, without their turn-by-turn noise, plus its own `resolution`'s. The latest `buffer` are kept in `averages/<name>.bin`.
   - `BpmHistory.averaged(name)` returns them as an acquisition whose turns are its readings: its period is `turns` revolutions, and its metadata gives the turn and beam time each starts at.
4. **What a task asks is what it exports.**
   - For each turn-by-turn request, each capture is cut to the request's BPMs and its `readings` turns, with the trigger as far into them as it is into the capture: a buffer of that length, frozen when the capture is.
   - Each averaged acquisition goes to `averages/<name>.h5` (or `.sdds`).
5. **The EIN's BPMs are declared as assumptions**, until its BPM electronics are specified: NSLS-II's.
   - Everywhere: turn by turn, 100 000 kept, 1 µm.
   - The BAR's and the RCS's also average: `fast`, 10 kHz, which is 821 turns of the BAR and 20 of the RCS (1M kept, 0.2 µm); and `slow`, 10 Hz, 820 885 and 19 894 turns (an 80 h buffer: 2.88M).
   - The examples `bar-fill` and `rcs-ramp` ask for turn-by-turn captures and `fast`.

## Consequences

- A BPM is described by what its hardware does, and a task can no longer ask for what no BPM gives: a longer buffer, an averaging it lacks.
- A task that records fewer BPMs tracks less.
- The virtual accelerator's machines still read every BPM turn by turn with the run's defaults (tasks are for scripts only, ADR 0021). The wall-clock slow orbit stays the viewer's live display.
- Found on the way: `test_an_accumulator_adds_each_bunch_its_line_brings_to_the_stored_one` injected whenever its wait returned, so under load the turns it read had sometimes left the buffer. It now injects on a planned turn (ADR 0021).

## Not done yet

- **Planes:** single-plane BPMs. An instrument becomes a two-plane BPM; MAD-X's HMONITOR and VMONITOR included.
- **Raw ADC data and triggers:** an acquisition's trigger (on demand, continuous) is not modelled; captures come from the run's events.
- **The service and the viewer:** the virtual accelerator's machines honouring the BPMs' acquisitions, and the viewer showing averaged acquisitions.
- **The EIN's own BPM electronics**, when they are chosen.

## Validation (2026-11-11)

- `tests/virtual/test_bpm_acquisitions.py`, on the toy accumulator with its ring's BPMs declared (turn by turn, 256 kept, 1 µm; an average of 50 turns, 10 kept):
  - the diagnostics file keeps the types and each BPM's, and a line's BPM takes `default`;
  - a task asking two BPMs for 128 turn-by-turn readings and every BPM for the average gets six averages, at turns 0 to 250, each the mean of its turns' readings to the noise, and the kick's capture cut to two BPMs and 128 turns around the kick;
  - asking for 512 readings of a 256-reading buffer, an acquisition not offered, or BPMs that match nothing is refused by the check and the runner;
  - a BPM of an undeclared type, or an acquisition named twice, is refused.
- On the EIN, a copy of the folder: a short BAR task asking for `fast` recorded a reading every 821 turns of all ten BAR BPMs, and two BPMs' turn-by-turn captures.
