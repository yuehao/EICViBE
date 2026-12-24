# ADR 0005: The machine as files people read and edit

Status: proposed (2026-10-07). Scope: `eicvibe.store`, `eicvibe.domain.machine.description`, the `eicvibe` command, and how the EIN and the viewer use them. Depends on ADR 0001 (lattice), ADR 0003 (registry, power circuits) and ADR 0004 (viewer).

## Decisions

1. **One folder per machine holds what people decide, split by subject.** The lattice, element names, power supplies (strings and transfer functions), other devices and operating settings each have their own file. Later, magnet measurements and ramp profiles get theirs. Physicists, engineers and operators edit their own files and review them in version control.
2. **These files are the source of truth.** Design files such as MAD-X are imported into them. Importing again compares the import with the files and shows the differences; the lattice files are replaced only when asked (`--write`). Naming, device and settings files are never rewritten by a tool after they are first written.
3. **YAML for structured data, CSV for long tables.** YAML allows comments and stays close to PALS. Measured excitation curves, and later measurement series and ramp tables, are CSV files that open in any spreadsheet. Round-trip YAML (`ruamel.yaml`) keeps comments where a tool updates a file.
4. **Files refer by name; occurrences keep an id; EIC names stand beside them.** Magnets and instruments are `branch/occurrence` (lattice names) and elements are referred to by name. Element definitions, branches, shared components and drifts are identified by their names: nothing attaches to them. Every other occurrence (a magnet, monitor, cavity or marker in the beam line) carries a stable `id`, which devices, settings, the virtual accelerator's log and BPM histories attach to through renames; a new occurrence may leave it out and gets one derived from its name. Each occurrence's EIC name is written beside it (`eic: ltr-q1:1`) so the files can be read with the names people use; it follows from `naming.yaml`, which `eicvibe build` (and every import) applies to the lattice files, reporting what changed, so renaming an area renames everything consistently and changes no identity. EIC names are never written as references, and an `eic` edited by hand is put back by the next build: a name of one's choosing goes into `naming.yaml`'s `names`. (Decided 2026-10-09; before, every definition and branch carried an opaque id too, and the EIC names were only in `build/registry.json`.)
5. **The registry is assembled from the files, every time.** `MachineDescription` (`eicvibe.domain.machine.description`) is what the files hold: the naming rules, the supplies with their circuits, magnets and transfer functions, the BPMs, RF stations and tune monitors. `assemble_registry` expands it with the naming rules into the registry of ADR 0003. The rule-based generator (`describe_machine`) only writes the starting files. Device ids derive from supply keys and lattice ids, never from names.
6. **Routes are named by their branches.** `routes.yaml` names each path the beam takes through several branches by its branches in beam order (the EIN: `direct: {branches: [ltr, rcs, rte], turns: {rcs: 1}, accelerated: [rcs]}`, `bar: {branches: [ltr, itl, bar, etl, ltr, rcs, rte], stored: [bar], turns: {rcs: 1}, accelerated: [rcs]}`); `route_through` works out where it enters and leaves each branch from the forks. `stored` names the rings the beam is stored in on the way (an accumulator): it leaves them on their periodic optics, whatever it came in with, so the optics after them do not depend on the line before (ADR 0004). `turns` goes round a ring that many full turns, from where the route came in, before going on to its fork: the EIN's routes go once round the RCS and about half a turn more to its extraction, then along the RTE (1.56 turns, 2347.7 m of RCS), so a ring's elements may be passed more than once, and only a ring's. `accelerated` names the rings the beam is accelerated in: it leaves them at the next branch's reference momentum (the RCS's 0.75 GeV/c to the RTE's 10 GeV/c), which is otherwise refused at a join. The importer writes it when there is none and never again. The viewer shows a route as it shows a branch (ADR 0004), and `eicvibe-virtual route` sends shots along it (ADR 0007).
   - **A route may have a mode of its own** (2026-12-22): `mode: bar` says the machine is set by `settings/bar.yaml` when the beam takes that route. The EIN's LTR has two settings, the designers': the lattice's own for the direct route, and `bar` for the route through the BAR. Each magnet still exists once, with one strength at a time.
   - **Every tool uses it unless told otherwise**: the viewer, notebooks, `eicvibe-virtual`, tasks and the virtual accelerator. With no mode given, a route has its own; a branch has the mode of the routes that pass it, where they all agree (the ITL and ETL have `bar`, the LTR the lattice's); a ring with pulsed kickers has its pulses' route's. `design` asks for the lattice's own settings, so no mode may be called that. Any other name is that mode.
   - **A mode sets only what a run contains.** A run of one branch takes the mode's values for that branch's magnets and leaves the rest.
7. **`build/` is generated and never edited.** `eicvibe build` writes the canonical lattice JSON, the registry and a manifest of the source files' checksums. Tools may read `build/`; people edit the source files. A machine folder can be a git repository of its own, with `build/` ignored: hidden files (`.git/`, `.gitignore`) are not among the machine's files, so they are not in the manifest and a git command does not make the viewer load the machine again (2026-12-22).

## Layout

```text
machine.yaml              index: name, root, branches in beam order, provenance of the lattice
                          (its files by path from this folder, as in beams/ and ramps/, and SHA-256)
lattice/<branch>.yaml     a branch: its element definitions, then its line in beam order
lattice/shared.yaml       components several branches pass through (the BAR septum)
naming.yaml               EIC naming rules: areas, tokens, shared magnets, explicit names
devices/power.yaml        supplies; circuits (one magnet, or a string in series); transfer functions
devices/transfer/*.csv    measured transfer functions: current, field
devices/diagnostics.yaml  BPMs and tune monitors
devices/rf.yaml           RF stations and the ranges of their settings
settings/<mode>.yaml      operating settings of a mode: parameter values by occurrence
beams/<branch>.yaml, .csv a bunch delivered at a branch's start by a code that tracked what comes
                          before it: its particles, charge, reference momentum and source (ADR 0012)
routes.yaml               the beam's paths through several branches, by branch name in beam order,
                          the rings the beam is stored in on the way, and the mode a route is set by
measurements/             reserved: the magnetic measurement database
ramps/<name>.yaml, .csv   a ring's ramp: its energy program (the designers' waveform, by its
                          parameters) and RF program (a table in time) (ADR 0013)
pulses/<name>.yaml        a ring's pulsed kickers: their waveform and the kicks of its injection
                          and extraction programs (ADR 0019)
sources.yaml              where the engineering data are recorded, outside the folder: named sources,
                          which the device files' numbers refer to, and components' records (ADR 0024)
build/                    generated: lattice.json, registry.json, manifest.json
```

Each file starts with a comment that explains its entries. A short entry is one line, so a branch's line or a list of individually powered supplies reads like a table; a string lists one magnet per line. For example, in `devices/power.yaml`:

```yaml
transfer:
  dipole-placeholder: {kind: polynomial, coefficients: [0.0, 0.001], field_unit: T, source: placeholder}
supplies:
  ltr/ltr_dip01: {sets: Kn0, transfer: dipole-placeholder, limits: [0.0, 876.0], magnets: [ltr/ltr_dip01]}
  rcs.b0: # 156 magnets in series
    sets: Kn0
    transfer: dipole-placeholder
    polarity: -1
    limits: [0.0, 109.0]
    magnets:
      - rcs/b0_1
      - {magnet: rcs/b0_17, transfer: b0-017}   # a measured curve for one magnet
```

A measured curve is `{kind: table, file: transfer/b0-017.csv, field_unit: T, source: measured}`. A service is `{kind: service, service: magnet-tf, magnet: B0-017, hysteresis: true, fallback: dipole-placeholder, field_unit: T}`.

## Workflow

- `eicvibe import FOLDER` imports the design files by the folder's recipe, `import.yaml` (ADR 0020; until 2026-11-11, `python -m eicvibe.machines.ein EIN_FOLDER`). The first run writes every file. Later runs print what the design files change and write the lattice files only with `--write`, keeping ids by name (`adopt_ids`).
- An import whose recipe has `match` steps is matched before it is written or compared (ADR 0006, 0020), so the lattice files hold a matched design. The EIN's has none since 2026-12-22: its strengths are the designers'. `--no-match` imports the design files' strengths as they are. `--match` matches the machine folder's own lattice files in place (`set_design`: each value into the element definition its occurrence places, edited in place so the file keeps its comments; a definition placed more than once, or a parameter an occurrence overrides, is refused); a design already matched writes nothing.
- **A tool that changes several files changes all of them or none** (`eicvibe.store.edits.edited`, 2026-12-21). It edits a copy; the copy must load; then its files replace the folder's, `machine.yaml` last, and a file someone saved meanwhile stops it. So an import that fails, or would leave a supply without its magnet, writes nothing and says why: edit the device files for the new lattice first, then import again. Each file is also written whole (`write_file`). Only a computer that stops between two of the final renames can still leave a mixture.
- **Modes can come from design files too** (2026-12-22): the recipe's `modes` names the files, and `eicvibe import --modes` writes their strengths into `settings/<mode>.yaml`, keeping people's other values and comments. A plain import says how the settings differ from the files (ADR 0020).
- `eicvibe check FOLDER` loads the folder and reports problems: references that do not resolve, strings whose magnets need different currents, lattice diagnostics. It checks every operating mode as well: values that do not resolve, strings the mode splits, values beyond a supply's limits or against its polarity, and a route or task that names a missing mode (2026-12-22). `eicvibe build FOLDER` also writes `build/`.
- `eicvibe-web FOLDER` serves the machine folder. A saved edit shows on the next request, an operating mode's too (its optics are computed again). A file that does not load leaves the last good revision in place, and the server logs the file and line.

## Not yet

- The format for `measurements/` (the magnetic measurement database: per-magnet measurement runs, harmonics, field maps). The plan is a YAML index with CSV series, defined from real data, not ahead of it. `ramps/` has its format from the RCS parameter database (ADR 0013, 2026-10-16): a YAML file with the energy program's parameters and a CSV with the RF program; family currents are not in it yet.
- Rewriting a lattice file loses comments inside it; the device, naming and settings files are not rewritten.
