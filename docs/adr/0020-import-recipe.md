# ADR 0020: A machine's description lives in its folder; the package knows no machine

Status: accepted (2026-11-11). Scope:
- `import.yaml` in a machine folder (amends ADR 0005), `eicvibe.store.recipe`;
- `eicvibe.importers.machine`, `.matching`, `.magnets` and `.preinjector` (the last was `eicvibe.machines.preinjector`, ADR 0012);
- `eicvibe.virtual.bumps` and pulse programs' aims (amends ADR 0019);
- the commands `eicvibe import` and `eicvibe pulses`, which replace `python -m eicvibe.machines.ein` (ADR 0003, 0005, 0012 to 0014, 0018, 0019).

It removes `eicvibe.machines`.

## Context

At runtime EICViBE already took the EIC from the machine folder alone. The viewer, the virtual accelerator, the engines and the notebooks read the folder's lattice, device, route, pulse, ramp and beam files, and none of them named an EIN branch or element.

The folder was written by `eicvibe.machines.ein`, which held the EIN's description as Python:
- the design files, how they join and where they are cut;
- the corrections: the RCS pinned at injection, the BAR's RF phase;
- the hardware the design files leave out: the septum's offset, its knife, the bores (ADR 0018);
- the routes, the naming placeholders and the series wiring;
- the matching's steps;
- the targets the BAR's kicks were solved to (ADR 0019);
- which magnet is which row of the parameter databases (ADR 0014);
- the preinjector's survey rules (ADR 0012).

So a re-import took these facts from the code, not from the folder, and `--pulses` rewrote `pulses/bar.yaml` from constants. Another machine, or the next version of this design, needed new code. On 2026-11-11 the user asked that the EIC's description be in the folder, not in the package, and chose this recipe file over two smaller steps.

## Decisions

1. **`import.yaml` is the machine's import recipe**, in its machine folder. People write and edit it, and no tool rewrites it. It says how the design files make the lattice files, each fact with its source in a comment. Its sections:
   - `designs`: where the design files are, from the folder.
   - `branches`: each branch's MAD-X file and kind; the Bmad design it is staged from; where it is cut (`end_at`, `start_after`); its initial conditions (a Bmad file's `BEGINNING[...]`); its energy and total RF voltage in place of the file's.
   - `preinjector`: the survey, the deck and what they leave to the machine (decision 7).
   - `connections`, in order:
     - `fork`: from a branch, at its end or after or before a place, into another, at its start or at a place's entrance or exit. A place is an occurrence's name, or `{marker_after: ELEMENT}`.
     - `septum` (decision 3).
   - `elements`: groups set on element definitions after joining, by name or pattern: corrections such as the BAR cavity's phase, and hardware such as bores and descriptions.
   - `beams`: a PARMELA distribution delivered at a branch's start. `ramps`: a ring's ramp from a parameter database's sheets.
   - `devices`: how the naming and device files start (area prefixes, series kinds, shared magnets, device abbreviations the repository lacks).
   - `match`: the design matched (decision 4). `magnets`: the supplies' transfer functions and limits (decision 6).
2. **`eicvibe import FOLDER` follows it** (`eicvibe.importers.machine`).
   - The first time, it writes the folder: the lattice files, the naming and device files from `devices`, the beams and the ramps.
   - Later it shows how the design files differ from the lattice files.
   - `--write` replaces the lattice files, keeping ids by name; `--devices` also updates the device files' references.
   - `--no-match` imports the design files' strengths as they are, and `--match` matches the folder's own lattice files in place.
   - `--ramps` and `--magnets` write those alone, and `--convert-bmad` stages the Bmad designs first.
   - `routes.yaml` is people's: the import reads it to match and never writes it.
3. **A septum is a kind of connection**, one magnet a ring and its lines pass. Its fields are its traversals (`ring`, `injection`, `extraction`, as `branch/name`), `offset`, `driven` and `knife`.
   - Patches at the lines' side of the traversals carry the offset along each face's angle (ADR 0018).
   - The driven traversals state their field (`Kn0`, so that a supply at 0 A means no field).
   - The knife (its inner face and thickness) is an aperture on each traversal, from each beam's side.
4. **The matching is data** (`eicvibe.importers.matching`). A step varies quadrupoles: by `branch/name` pattern, or every one inside a stretch. It does so until its stretches meet their targets.
   - A stretch runs along a branch of a named route, from where the route enters it (or just after an occurrence) to where it leaves (or an occurrence).
   - It starts with the route's optics, or with a stored ring's periodic optics where the route leaves that ring, or from another stretch.
   - It ends with another stretch's optics at a point, or with the periodic optics of the ring the route enters next (the quantities named).
   - A stretch's beta can be kept below a factor of its design peak along its route.
   - Where a target leaves out the dispersion, what is left of it is reported.
5. **A pulse program carries its aim** (`pulses/<name>.yaml`):
   - `separation`: a closed injection bump with the stored orbit that far inside the injected beam where it lands;
   - `onto_axis`: the extracted bunch's centre onto the line's axis;
   - `vary`: the kickers it finds.

   `eicvibe pulses FOLDER --solve` (`eicvibe.virtual.bumps`) finds the peaks by tracking and changes only the peaks and the kicks' source.
6. **The magnets' rules are data** (`eicvibe.importers.magnets`).
   - Databases: a workbook, the layout its reader knows (`transfer-lines`, `rcs`, `preinjector`), and the reader's options. The options are its sheets, its headings, which supply type rates which magnet, and the like.
   - Rules: the magnets a rule is for, and which row each one is. The row is found by name (with fallbacks), or the selected magnets in beam order are a kind's rows in order, checked by field.
   - A rule also names its transfer function and says what limits the supply and what current to check by.

   The workbook readers keep only the workbooks' layouts.
7. **The injector reader knows the survey and the deck, not the EIN** (`eicvibe.importers.preinjector`). From the recipe it takes:
   - the branches' and shared magnets' names;
   - the survey comment where the main line ends;
   - the capture cell that places the spin kicker;
   - the gun line's solenoid, the names the gun survey reuses, and the species.

   The names it chooses take the survey's own area prefix.
8. **`eicvibe.machines` is removed.** Nothing at runtime used it.

## Consequences

- **The new import reproduces the old one.** Checked against `eicvibe.machines` before it was removed:
  - The lattice is identical, apart from the two patches' descriptions, whose wording is now the recipe's.
  - The device description is identical apart from its order: the preinjector's branches now come after the others, in the lattice's order.
  - The matching gives the same 25 strengths, to the last digit, and the same dispersion left at BAR injection.
  - The BAR's peaks solve to the same values to the last digit.
  - The magnet plan is the same: 669 circuits, 13 transfer functions and 95 checks. The power file it writes is the same, but for the RCS corrector's note, which quotes its sheet heading instead of "the 2025-10-10 redesign".
- **The EIN machine folder has `import.yaml`, and `pulses/bar.yaml` has its aims.** The two patch descriptions in `lattice/itl.yaml` and `lattice/etl.yaml` were edited to the recipe's wording.
  - `eicvibe import` on it shows only the 25 matched strengths. A fresh match from the design files' strengths finds another solution for the LTR's merge than the folder holds (ADR 0018).
  - `machine.yaml`'s source names `eicvibe.importers.machine` and 11 files; the delivered beam's file is in `beams/ltr.yaml`'s source.
- **Gone with the module:**
  - `add_ein_preinjector`, the one-time migration of 2026-10-13;
  - `ein_registry(areas=..., series=...)`: edit the recipe's `devices` instead;
  - pulse widths and jitters written from constants: people edit the pulse file.
- **What stays in the package is format knowledge.** It is:
  - the MAD-X, Bmad and PARMELA readers;
  - the layouts of the EIC parameter databases (column titles, labelled cells) and of the engineers' survey sheets;
  - the EIC naming standard (EIC-SEG-RSI-009), which is the EIC's, not one design's.
- **General code that works only for the current design remains.** It assumes β = 1 electrons, one stored ring, extraction by the knife, half-sine kickers, one RF system and every instrument a BPM. `docs/ein-specific-code.md` (part B) lists it; this ADR does not change it.

## Validation (2026-11-11)

- **A toy machine** (`tests/importers/toy_machine.py`) is a FODO ring with a septum, an injection line, an extraction line and a dump. Its MAD-X files and recipe test:
  - the joins, the cuts and `marker_after`;
  - the septum's patches, field and knife;
  - the corrections and patterns, and a pattern that matches nothing;
  - a new folder, a re-import's diff and `--write`, and the device files the recipe starts;
  - a recipe's errors.
- **On the toy accumulator** (`tests/virtual/accumulator.py`):
  - the matching (a line into the ring it lands in, and a stretch that starts nowhere);
  - the pulse solver (a closed injection bump, and an extraction onto the line's axis with a kick a turn early) and the aims' checks.
- **On the EIN** (`tests/importers/test_ein_import.py`, `test_preinjector.py`, `test_magnets.py`, `test_rcs_database.py`): the tests of `eicvibe.machines`, ported to the recipe, and the folder against a fresh import.
