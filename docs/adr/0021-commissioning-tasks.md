# ADR 0021: Commissioning tasks: a simulation says what it does

Status: accepted (2026-11-11). Scope: `tasks/<name>.yaml` in a machine folder (amends ADR 0005), `eicvibe.store.tasks`, `eicvibe.virtual.tasks`, `eicvibe-virtual task`, `ev.run_task`, and `RingRun.plan` (amends ADR 0007).

## Context

A machine folder holds the machine's layout: the lattice, the devices and the routes. The web viewer needs it, and once the machine is ready it will show the real machine's readings by it. A simulation is something else: a commissioning study of the machine, which needs to know:
- where its beam starts and what that beam is;
- whether it is a ring turning, a transport line, or a ramp;
- how bunches come in and leave;
- what happens on which turn;
- how its diagnostics are kept.

Until now a simulation worked these out from the layout.
- `RingTransfer` took a ring's lines in and out from the route its pulses name, and assumed one stored ring with every line before it tracked once and only the next line after it (ADR 0019).
- A virtual-accelerator machine is `ring` or `route` with a target, its ramp, pulses and injected beam found by branch.

On 2026-11-11 the user asked to keep the layout as the machine's and to give each simulation its own task script, saying where it starts, its initial beam, ring, transport or ramp, and how its diagnostics are stored. They chose:
- YAML files in the machine folder's `tasks/`;
- `routes.yaml`'s `stored`, `turns` and `accelerated` kept, for the viewer's design optics;
- tasks for scripts, notebooks and the CLI only: the virtual accelerator's machines stay as they are.

## Decisions

1. **A commissioning task is a file, `tasks/<name>.yaml`**, beside the layout, edited and reviewed like the machine's other files (`eicvibe.store.tasks`). Its parts:
   - `kind`: `transport` (shots along a path, one pass each), `ring` (a ring turning), or `ramp` (a ring that ramps by its profile).
   - `engine`, `fidelity`, `effects`, `mode` (an operating mode's settings; without it, the mode the routes give its branches, and `design` for the lattice's own: ADR 0005, 2026-12-22) and `errors` (an error spec file). Without `effects`, a ring's run has the RF and, for electrons and positrons, synchrotron radiation, whether it ramps or not; `effects: [longitudinal]` turns the radiation off (amended 2026-11-11, ADR 0013).
   - Transport: `path`, its `branches` in beam order, with `stored`, `turns` and `accelerated` stated by the task, never read from `routes.yaml`; `shots` and `rate`.
   - Ring and ramp: `ring`, `turns`, and `ramp` (the profile) for a ramp.
   - `beam`, one of:
     - a delivered beam file (`delivered: ltr`);
     - another task's output (`from: bar-fill`: the beam its latest run handed on where this task's beam starts);
     - a Gaussian matched where it starts (`particles`, emittances, momentum spread, length, charge, seed).

     A delivered beam or another task's output comes at its own charge unless the task gives `charge`, in a ring as along a path, and what the task hands on has its share of it (2026-12-22; a ring had taken 1 nC, a path had ignored a `charge` given). In a ring it comes by the task's `injection`; a ring or ramp task that names one without an injection is refused, where it had quietly started with a Gaussian.

     Shot-to-shot `jitter` is none unless given.
   - `injection`: the lines a ring's bunches come down (`path`) and the pulse file whose injection program takes them in. `extraction`: the line the stored bunch goes into (`into`) and the pulse file whose extraction program takes it out. The task uses these programs and no other.
   - `events`: `inject`, `extract`, `ramp` and `kick` (with `x`, `y`), each before the turn it names.
   - `diagnostics`: the BPMs' buffer, the slow orbit's period (0: a sample per engine call), and the format the captures are exported in (`hdf5`, `sdds`, `none`).
2. **A task's run** (`eicvibe.virtual.tasks.run_task`, `eicvibe-virtual task FOLDER [NAME]`, `ev.run_task`) builds the run from the task alone:
   - a `RouteRun` along a route made of the task's path;
   - or a `RingRun` whose transfer is made of the task's injection lines, its ring and its extraction line.

   It runs to its end in `runs/<task>/<time>/`: the BPM history, the captures exported to `captures/` (a whole one as `<capture>-all`, beside the history's own `<capture>.h5`), and the last extracted bunch in `outputs/beams/<line>` for a task that starts `from` it.
3. **A ring's events come on their turns exactly** (`RingRun.plan`): the engine call before a planned command ends at its turn. The ring's first bunch comes at turn 0, as before.
4. **An extracted bunch is handed on where its line starts**, before the patch the line starts with (`Turn.left`), of those that cleared the knife. A run along the line starts there and goes through the patch once.

## Consequences

- **No simulation run from a task depends on routes.yaml.**
  - The single stored ring is a task's statement now: the BAR's task names the LTR and ITL as its injection lines and the ETL as its extraction line.
  - A machine of several rings is several tasks handing their beams on: the BAR's extracted bunch (`bar-fill`) goes down the ETL and the LTR (`bar-to-rcs`).
  - The virtual accelerator's machines still work their transfers out from the pulses' route (the user's choice).
- **The EIN machine folder has four example tasks**:
  - `bar-fill`: five bunches into the BAR and out into the ETL, as Ex02;
  - `bar-to-rcs`: its bunch down the ETL and the LTR;
  - `direct-shots`: the preinjector's beam down the LTR and once round the RCS;
  - `rcs-ramp`: the RCS ramped and extracted.

  A short `bar-fill` (one bunch, out after 3000 turns, 16 s) and the two transport tasks ran on a copy of the folder.
- **Found and fixed on the way:**
  - The extracted bunch had been taken past the line's patch, so a run along the line moved it 36 mm a second time.
  - A run whose delivered beam had fewer particles than it samples read that fraction of its charge (19 of 100 particles: 19 %).
  - A ring run's pulses had to name its route; any route now serves, and a task's is its own.
- **Not done yet:** the RCS's injection kickers as pulses, so a task cannot inject the BAR's bunch into the RCS ring yet (ADR 0019); and BPM subsets per task.

## Validation (2026-11-11)

- `tests/virtual/test_tasks.py`, on the toy accumulator's and the demo ring's machine folders:
  - a ring task injects at turns 0 and 60, kicks at 37 and extracts at 201 (its K_3 a turn early), exactly, then hands its bunch on and exports its captures;
  - a transport task starts with that bunch, reads all of its charge and what tracking it from the line's start gives (the patch once), and refuses to start before the first task has run;
  - a ramp task, its RF from an operating mode, ramps at turn 100, reaches the flattop at 350 and extracts at 400;
  - the task files' errors.
- On the EIN: a short `bar-fill` handed 19 particles (0.475 nC) to the ETL, and `bar-to-rcs` read 0.475 nC at every BPM of the ETL and the LTR, within 19 mm of the axis.
