# ADR 0020: A machine's description lives in its folder; the package knows no machine

Status: accepted (2026-11-11); amended 2026-12-18 (a new design version, `floor`), 2026-12-20 (one branch replaced in place) 2026-12-21 (a match step's changes; the floor tied to a survey's frame) and 2026-12-22 (a renumbered line; given optics as a target; a beam carried to its branch's optics; magnets changed in place; the EIN's strengths and drifts the designers' again, and operating modes from design files) and 2026-12-23 (a second machine folder, for the 18 GeV RCS): below. Scope:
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
   - `floor` (2026-12-18): the branch that stays where its file puts it; the first branch's start is placed back from it. Or (2026-12-21) an element's exit at a place in a survey's frame: `{at: ELEMENT, x, y, z, theta, phi, psi}`.
   - `branches`: each branch's MAD-X file and kind; the Bmad design it is staged from; where it is cut (`end_at`, `start_after`); its initial conditions (a Bmad file's `BEGINNING[...]`); its energy and total RF voltage in place of the file's.
   - `preinjector`: the survey, the deck and what they leave to the machine (decision 7).
   - `connections`, in order:
     - `fork`: from a branch, at its end or after or before a place, into another, at its start or at a place's entrance or exit. A place is an occurrence's name, or `{marker_after: ELEMENT}`.
     - `septum` (decision 3).
   - `elements`: groups set on element definitions after joining, by name or pattern: corrections such as the BAR cavity's phase, and hardware such as bores and descriptions.
   - `in_place` (2026-12-22): magnets the machine has in another length than its design files, about their middles, or not at all, with nothing else moved.
   - `beams`: a PARMELA distribution delivered at a branch's start. `ramps`: a ring's ramp from a parameter database's sheets.
   - `devices`: how the naming and device files start (area prefixes, series kinds, shared magnets, device abbreviations the repository lacks).
   - `modes` (2026-12-22): operating modes whose strengths come from other design files of the same line.
   - `match`: the design matched (decision 4); a recipe without it takes the design's strengths as they are. `magnets`: the supplies' transfer functions and limits (decision 6).
2. **`eicvibe import FOLDER` follows it** (`eicvibe.importers.machine`).
   - The first time, it writes the folder: the lattice files, the naming and device files from `devices`, the beams and the ramps.
   - Later it shows how the design files differ from the lattice files.
   - `--write` replaces the lattice files, keeping ids by name; `--devices` also updates the device files' references.
   - `--no-match` imports the design files' strengths as they are, and `--match` matches the folder's own lattice files in place. A match that does not reach its targets is shown but never written (2026-12-21).
   - `--ramps`, `--magnets` and `--modes` write those alone, and `--convert-bmad` stages the Bmad designs first.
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

## Amended 2026-12-18: a new design version

The EIN's designers published einlattices 31f6a6e. Its changes:
- The LTR without its dogleg (`LTR/LTR_40_80`): quadrupoles renumbered 01 to 15, dipoles 01 to 04, 17 BPMs, and a new injection patch.
- The 40-cell RCS9GeV40CellV3: h = 2976, 1509.153069 m, the 18 GeV ring's large-bore straights, and the extraction kickers rearranged.
- The preinjector's rr18 release (ADR 0012).

The BAR, its lines and the RTE did not change. Adopting the version took only edits to the recipe, plus two additions to the code (`floor` and the rr18 layouts, ADR 0012). The way it was done is the way to do the next one:

1. **The design repository is a git checkout.** The recipe's header names the commit it was written for. `git diff --stat OLD NEW` on the files the recipe reads says what to look at. The version before stays beside it (`einlattices_previous`), and so does its machine (`machine_previous`), whose recipe points there.
2. **The parameter databases are kept outside the design repository** (`parameter_databases/`), because the repository does not carry them. Each database is dated in the recipe. A rule that would check a magnet against a row of an older design checks nothing instead.
3. **The new recipe is tried in a scratch folder.** That folder holds the recipe and `routes.yaml`, with the design folder linked. `eicvibe import` writes it fresh and matches it, then `eicvibe check` runs. A fresh folder is diffed against the old one to find what people added by hand:
   - the BPM types in `devices/diagnostics.yaml` (ADR 0022);
   - `devices/power.yaml` from `--magnets`;
   - `pulses/`, `tasks/` and `settings/`.

   These are carried over, and then `--magnets`, `eicvibe pulses --solve` and `eicvibe build` run.
4. **The recipe points at the designers' master files where they are** (the RCS's `.madx`). It stages a Bmad file only where there is no MAD-X master (`--convert-bmad`). Matching varies `{stretch: NAME}`, not quadrupole names, so renumbered magnets need no edit.
5. **The folder is installed beside the old one and checked in place.** `eicvibe import` reports that the lattice files match the design files, and the EIN tests pass with the new design's facts.

**`floor`.** LTR_40_80 gives no floor. The old start (`beam_pre_inj.bmad`) was the start of a line with a dogleg. Kept, it would have moved the RCS 13.8 cm, the RTE with it and the BAR 6 mm. With `floor: rcs`, the RCS stays where its file puts it, at the origin, as the tunnel does. The LTR's start is then placed back from it through the forks: the preinjector and the LTR move 13.9 cm sideways, and the BAR moves 6 mm. Placed this way, the old design's LTR starts where `beam_pre_inj.bmad` says, to 0.2 mm. The root branch stays the first (`ltr`), which is the tools' default branch. The new design's RTE starts 10 cm further along the RCS's straight than before, because V3's extraction septum marker moved.

**Validation (2026-12-18).**
- A toy recipe with `floor: ring` places its injection line where it must be to land on the ring, and an unknown branch is refused.
- The EIN folder of 31f6a6e matches its recipe, and its check is clean apart from the one supply its design exceeds.
- The BAR's peaks solve to the same values (to 1e-12).
- The matching converges: Bmag is 1 at P2, at the ITL and at the RCS. The dispersion left at BAR injection is H = 0.164 m (0.119 m before).
- The EIN tests (`tests/importers/test_ein_import.py`, `test_preinjector.py`, `test_magnets.py`, `test_rcs_database.py`, and the engine and operations tests on the EIN) hold the new design's facts.

## Amended 2026-12-20: one branch replaced in place

einlattices 9d6d948 changed only the RTE: its 261218 release replaces `RTE_10GeV.bmad` (deleted) with `rte40_261210.lat.bmad` (the 40-cell RCS, 9 GeV) and `rte80_261210.lat.bmad` (the 80-cell, 18 GeV). The new line is horizontal: 17 quadrupoles of 0.71 m, a 3° dipole, the MIT Bates FODO, two −3° dipoles, three Bates matching triplets and four 0.758 m quadrupoles, then the ESR's injection septa. The file goes on 60 m into the ESR; the recipe ends it at the patch onto the ESR's orbit (`end_at: esr_pat_inj__y`), 157.67 m from the extraction point.

With one branch changed, the machine was updated in place, with no new `_previous`:
1. The recipe's `rte` entry, its instruments' tags and its magnet rules were edited, and tried in a scratch folder first, as above.
2. `--convert-bmad` staged the RTE. The LTR's staged file came out byte for byte the same.
3. `eicvibe import --write` left every other branch's lattice file byte for byte the same.
4. **`--devices` does not fit a replaced branch.** It renames references and adds BPMs, but it gives new magnets no supplies and leaves the removed magnets' supplies behind. The RTE's entries in `devices/power.yaml` and `devices/diagnostics.yaml` were all generated, none edited by hand. So they were replaced by those of a fresh import of the same recipe; then `--magnets` and `eicvibe build` ran.

**Instruments that are not BPMs.** A design file may write current monitors, flags and collimators as monitors, as the RTE's does. The recipe tags them in `elements` (`tags: [CURRENT_MONITOR]`, `[SCREEN]`, `[COLLIMATOR]`; `COLLIMATOR` is new). The tags keep them out of the BPMs, in the device files the import writes and, since this amendment, in what `--devices` adds.

**Findings for the designers.**
- **BPM15 and COR13 are not in the line.** They are superimposed on `esr.il.pip02` (the pipe is `esr_il_pip02`) and on `rte_pip34` (there is none), and Bmad drops them without a word.
- **The RTE's copy of the RCS is V3 from before its straight quadrupoles were lengthened** (0.71 m against 0.81 m, h = 2971). It has the same optics at the extraction point (to 3e-4), so the RTE's match holds; the recipe cuts the copy.
- **The database's RTE rows (March 2025) are the line before this one.** Its 27 MIT Bates quadrupoles are still the rows' 12 and 15. The FODO now runs at K1 = 0.26 (its overlay `o_fodo`), 0.7% above the rows'.

**Validation (2026-12-20).**
- The RTE's optics from the RCS's periodic optics are Bmad's: β peaks 107.1 and 183.8 m, and β at the ESR 23.66 and 34.78 m.
- TrackPad and Xsuite agree on the RTE to 2e-7. The line before ran 12 cm off axis, and the two engines differed by 7e-3 there.
- `eicvibe check` reports only the supply its design exceeds, and the EIN tests hold the new RTE's facts.

**Open.**
- **Dispersion at the RTE's start.** The design starts the RTE with 8.5 mm of dispersion, made by the kicked orbit in the RCS's straight. Ours starts with the ring's, 0, until the extraction kickers run as pulse programs (ADR 0019).
- **EIC names.** Every instrument takes the abbreviation `b` in its EIC name, whatever its tag; the RTE's flags, current monitors and collimators are no exception.

## Amended 2026-12-21: a change of ours, matched after the design

*The EIN no longer has this change: its drifts and strengths are the designers' again since 2026-12-22 (the last amendment). What the code can do stays.*

Survey 2052M1006 (the design before) places the gun area where its infrastructure is. In the new design, rr18's last drift (`pre-dt7647`) is padded to 34.30 cm in s, but its survey's X and Z advance only 5 cm. With the RCS fixed, the cathode would be 28.66 cm short of where 2052M1006 has it: 29.30 cm of padding, less 0.51 cm (LTR_40_80 starts further back) and 0.13 cm (rr18's linac is longer on the floor than rr6's). The study `EIN/studies/ltr_drift_9d6d948` gives the details. The recipe now:
- sets `pre-dt7647` to 5 cm (`elements`);
- adds the 28.66 cm to the LTR's first drift, `dr001`, after the design is matched;
- matches only ltr_qua01 to 06 again for it.

The drift cannot undo the rest. The cathode stays 13.9 cm to the side of the linac's axis (the dogleg LTR_40_80 took out), and P1, P2 and the BAR stay 6.2 mm from 2052M1006's positions (the Penner bend).

**A match step may change the lattice.** A step's `elements` are applied as the recipe's own are, before the step matches. The steps before it do not see them; the steps after it and the written lattice keep them. A stretch's target may be `unchanged`: the optics, those named, that it ended with before the step's change.
- The EIN's step `p1` comes last. Steps `p2`, `itl` and `rcs` match the design as the designers give it. Then `p1` lengthens `dr001` and matches ltr_qua01 to 06 to the optics at P1 those steps gave. The ITL, the ETL and the LTR after P2 therefore keep their strengths, with the drift or without it.
- Changing `p2` instead (fixing the LTR before P1 and matching the ETL alone) met the same targets but changed the ITL, the ETL and the merge. Each match lands on one of many equally good solutions: by 1e-4, 3e-4 and 1.5% here.
- A step may set its own `keep_signs`. Step `p1`'s nearest match turns ltr_qua02 (new in LTR_40_80) from −0.016 to +0.60 m⁻². Its supply's polarity in `devices/power.yaml`, which is people's file, was changed by hand; the check reports a supply wired against its strength.
- `--no-match` imports without a step's changes, so the LTR comes out as the designers give it.
- `eicvibe import` places the lattice on the floor again after a step's changes. `--match` in place writes them too: element lengths and fields, and the floor they move (`set_elements`), not only strengths.

**A match with as many targets as strengths meets them exactly.** The pull towards the starting strengths only chooses among solutions. With it, step `p1` met P1's β only to 7e-7. Such a match is now polished without the pull. Steps with fewer targets than strengths (`p2`, `itl`, `rcs`) are not polished, so their results did not change.

The optics at P1 fix only five of the six strengths. β, α and the dispersion fix the horizontal transfer matrix, because the dispersion's invariant is conserved. β and α leave the vertical phase advance free. The import picks the solution nearest the strengths before. It is within 0.026 m⁻² of the study's first solution, with the same optics from P1 on.

**EIC names.** These count metres from the area's start, which is now 28.66 cm further back. So 17 LTR devices and 35 drifts take the next metre's number, e.g. ltr_cor01 ltr-t1 → ltr-t2 and ltr_qua03 ltr-q4 → ltr-q5. Their ids are kept, and no other machine file used the old names.

**Validation (2026-12-21).**
- **Reproduction.** The recipe before the change reproduces the lattice files before it, with no difference. The new recipe changes only the two drifts, ltr_qua01 to 06 and the LTR's start on the floor.
- **Optics.** Along both routes past P1, the optics are unchanged to 1.3e-9 in Xsuite and TrackPad. The peak β before P1 is 54.2/78.1 m (54.2/79.0 m before). The currents are 6.6 to 66.6 A.
- **Floor.** The RCS, BAR, ITL, ETL, RTE, P1 and P2 moved at most 3e-10 m. The cathode is 0.0000 cm along the linac from 2052M1006's (−0.64 cm before) and 13.89 cm to its side.
- **Checks and tests.** `eicvibe check` reports only the supply its design exceeds (pre-q1166). The tests cover the step's changes, the `unchanged` target and the polish. The EIN tests hold the drift and ltr_qua02's polarity.

## Amended 2026-12-21: the floor in the RTE survey's frame

**`floor` may tie an element's exit to a place.** `floor: {at: ELEMENT, x, y, z, theta, phi, psi}` gives the exit of an element placed once, in a survey's frame. The machine is moved as one body to put it there, so a line that changes before the element moves only its start. A branch name keeps its meaning: that branch stays where its file puts it.

**The EIN's floor is the RTE designers' global frame.** That is the frame of their 80-cell survey: `RTE/rte80_261210.lat.bmad` sets its BEGINNING in it (RTE 261218 release; RTE/README.md: only the 80-cell file's survey is correct). The tie is the RTE's end, the exit of the ESR's injection patch (`rte.esr_pat_inj__y`). Tao puts it at X −298.23320, Z 507.85508, and the heading is the ESR's injection straight, −2π/3. On 2026-12-21 the user chose this survey's RTE, 35 cm longer than `rte_261208.xlsx`'s, joined to our 40-cell RCS. The RCS goes where the RTE needs it. The study `EIN/studies/ltr_drift_9d6d948` compares the two surveys.

**Closures.** In this frame the BAR loop's closure angle read 2.1e-8 rad. The angle between two frames was the acos of the relative rotation's trace, which cannot resolve less than about 1e-8 rad. It is now atan2 of the rotation's skew part and trace, which is exact near 0, and the closure reads 0 again.

**Validation (2026-12-21).**
- **Reproduction.** The import differs from the lattice files before it only in the LTR's start on the floor (`FloorP` x, z, theta). The strengths are unchanged.
- **One body.** Relative to the RCS, no occurrence moved by more than 2.9e-13 m. The RCS's start is at X −433.0407, Z 943.5695, heading 0.93301 rad. The cathode is at X −554.9748, Z 879.2427, where the study's workbook puts it.
- **The survey.** Our RTE is the survey's to 0.010 mm: 133 elements matched by name and occurrence, with Tao printing 5 decimals. Our RCS's septum is its MAR_SEP to 0.003 mm. Our RCS's arcs are not the 80-cell RCS's, because its extraction straight is 1.110 m longer.
- **Tests.** A toy tie is checked: placement, one body, a line lengthened before it, and refusals. The EIN tests now hold the tie and the RTE's start on the survey's MAR_SEP. They check the LTR's start and heading relative to the RCS.

## Amended 2026-12-22: the LTR from the designers' branch, a line renumbered

*Later the same day the step `p1`, its strengths and the lengthened drift were taken out again (the last amendment). The LTR's version, its new names, the carried beam and the correctors stay.*

On 2026-12-22 the user chose the LTR of einlattices' branch `LTR` (38435e1, 2026-12-17), which is not merged into main. Against LTR_40_80:
- Every quadrupole and dipole is where it was. The correctors are 30.436 cm long (23 cm before) and come after their BPMs. Six screens and three beam current monitors are in.
- There is one more corrector, beside ltr_bpm10. It is called ltr_cor09, and the old 09, 10, 11 and 12 are now 10, 11, 12 and 14.
- The line starts from another beam: β 1.97 and 8.93 m, α 0.38 and −1.47 (9.07 and 20.39 m, −0.59 and −0.75 before).
- The Penner bends are 0.02 % weaker, so that the line meets the RCS at 9° exactly.

Its files are a checkout of that commit beside main's (`einlattices_ltr`, the LTR folder only). The recipe's `ltr` entry points there until the branch is merged.

**Occurrences the design renamed are given: `eicvibe import --renamed BRANCH/OLD=NEW`.** The import keeps ids by name, and finds a rename by itself only where a magnet of the same length stays in its place. In a renumbered line the old names are other magnets', so by name each corrector would have taken its neighbour's id, supply and limits. With the renames given, ids and (with `--devices`) supplies follow the magnets, and the added one is new. The renames are the import's, not the recipe's: they hold for one change of design only.

**A match target may be given optics: `target: {optics: {beta_x: ..., ...}}`.** P1 is an interface: the ITL and the ETL, and with them the LTR after P2, are matched to the beam there. The rule of 2026-12-21 holds for a new LTR too: a change before P1 is taken by the quadrupoles before P1 alone. So the recipe's one step is now `p1`:
- Its `elements` lengthen the first drift and set the 21 strengths from P1 on to those the steps `p2`, `itl` and `rcs` had found with LTR_40_80. Those steps are in the recipe at commit 0ea6387 of the machine folder, to be taken back if the BAR, the RCS or these lines change.
- It matches five quadrupoles to the optics at P1. ltr_qua04 keeps the design's strength, since only five of the six targets are independent.

**The dispersion past the BAR is no longer closed.** No bend comes before P1, so the dispersion's invariant there is the start's: 0.000259 m with the new beam, 0.001351 m with the beam the lines were matched for. The step gives P1 the nearest dispersion this allows. The beam through the BAR lands on the RCS's optics (dispersion within 0.02 mm). The beam past it has the right β and α and lands 30 mm off in dispersion, H = 0.00042 m, about 2 % of emittance growth at rr6's energy spread. The designers' own file lands 35 mm off. Closing it needs the ETL and the merge matched again.

**A delivered beam may be carried to its branch's optics: `beams: {ltr: {..., optics: branch}}`.** The only distribution there is at the LTR is rr6's, which the design no longer starts from. Its betatron motion is mapped linearly to the design's β and α, and its dispersion to the design's; its emittances, tails, energies and length stay. `optics: own`, the default, delivers it as PARMELA left it. `eicvibe import --beams` writes the beams again, alone.

**Validation (2026-12-22).**
- **The conversion.** Tao and the import agree on the branch's file: the places of 117 elements to 1e-13 m, the optics at P1, at P2 and at the end, and the injection angle to 1e-10.
- **What changed.** Of the lattice files only `ltr.yaml` did. `devices/power.yaml` changed by the renames and the new corrector's supply, taken from a fresh import.
- **Optics.** From P1 on, β is what it was to 1.4e-4 on both routes, in Xsuite and in TrackPad. The mismatch at the RCS is 2.5e-9. Before P1 the peak β is 54/67 m (54/78 m before) and the largest strength 3.45 m⁻² (4.05). Every polarity is as it was.
- **Floor.** The cathode is 0.6 mm further back along the linac than on 2026-12-21, and P1, P2 and the BAR moved 1 mm.
- **Tracking.** Of 1000 particles of the carried beam, all reach the BAR and 3 are lost in 4096 turns (999 and 2 before). Not carried, 25 are lost on the way.

**Open, for the designers.**
- **The starting beam.** No output of the preinjector in the repository has the new β and α: rr6 ends with 9.07 and 20.39 m, rr18 with about 7 and 63 m. The dispersion (16.5 mm, −11 mrad) is still rr6's.
- **The correctors.** Whether the designers agree to the RCS's corrector (308 mm of steel, 370 mm over its coils) in place of their 30.436 cm (below), and whether the short one is 10 cm (the parameter database) or 11.

**Magnets may differ from the design in place: `in_place`.** On 2026-12-22 the user asked for as few corrector types as possible (ADR 0014), and accepted the 30 mm of dispersion at the RCS, the ITL's and ETL's strengths and the new starting beam. The LTR's file has two correctors, 30.436 cm and 11 cm. `in_place` is a list of changes made in order after `elements`:
- `{elements: PATTERN, length: L}` gives the elements the length L about their middles. The drifts beside each take half the difference.
- `{elements: PATTERN, remove: true}` takes them out. The drift before each takes its length.

A drift placed elsewhere too gets a definition of its own where it changes. A magnet with no drift beside it, or no room, is an error. For the EIN, 13 correctors are 0.308 m and the short ltr_cor13 stays 11 cm (the user, the same day; it had first been taken out, and the EIN no longer uses `remove`). The middles of all elements stay to 1.3e-13 m on the floor, and the optics of both routes to 1e-11 in Xsuite and in TrackPad.

## Amended 2026-12-22: the designers' strengths, and two settings of the LTR

The user's rule of that day: no strength, no large length and no total length differs from the designers' without their approval. An audit of the EIN against its design files found 27 quadrupole strengths and two drifts that did, all ours. The strengths came from matching the LTR, ITL and ETL so that one setting served both routes (ADR 0006), the drifts from putting the gun area where survey 2052M1006 has it. No designer had approved either.

The designers run the LTR with two settings: `LTR_full_40` for the direct route and `LTR_P1` for the BAR. They differ in ltr_qua01 to 06, all before P1. The user chose to follow them:
- **The recipe has no `match` and no longer changes `pre-dt7647` or the LTR's first drift.** The lattice files hold the designers' strengths and lengths. The earlier steps are in the recipe at commit 0ea6387 of the machine folder.
- **`modes` in the recipe names a mode's design files.** The EIN's `bar` takes ltr_qua01 to 06 from `LTR_P1`. `eicvibe import --modes` writes them into `settings/bar.yaml`, with the file and its SHA-256 as their source. A plain import reports where the settings differ from the files. `--convert-bmad` stages these files too. A new folder gets its modes at once.
- **`routes.yaml` gives the route `bar` the mode `bar`**, so whatever follows that route is set for it (ADR 0005).

**What still differs from the design files**, each said in the recipe where it is:
- 13 LTR correctors are 30.8 cm long in place of 30.436 cm, about their middles (the RCS's type, ADR 0014);
- the RCS's cavities have 0.849 MV each in place of 1.12 MV, the ramp's value at injection;
- the BAR's cavity has the phase π, for a stored beam above transition.

**Validation (2026-12-22).** Xsuite and TrackPad give the same numbers.

| Route, in its own setting | Bmag x | Bmag y | Dispersion off by | Largest β x, y |
| --- | --- | --- | --- | --- |
| direct, into the RCS | 1.0000 | 1.0000 | 35.1 mm | 69, 110 m |
| through the BAR, into the BAR | 1.0001 | 1.0017 | 3.5 mm | |
| through the BAR, into the RCS | 1.8058 | 1.2317 | 41.5 mm | 87, 70 m |

- **The wrong setting is a large error**: either route in the other's setting is mismatched by 4.2 in x and about 1.2 in y.
- **Lengths.** Every branch is as long as its design file says. A repeated import reports no difference in the lattice or in the settings.
- **Floor.** The RCS, BAR, ITL, ETL and RTE did not move. The LTR starts 286.6 mm further forward, and the cathode moved 6.4 mm: the two drifts had nearly cancelled each other. The cathode is now about 7 mm further back along the linac than 2052M1006 has it.
- **Supplies.** No magnet changes polarity between the two settings, and none of the mode's currents is beyond its supply.
- **Tracking.** Of 200 particles of the delivered beam, all reach the BAR and 1 is lost in 2000 turns. A shortened `bar-fill` followed by `bar-to-rcs` runs through, each in the mode `bar`. With 800 turns between injections instead of 76 000 nothing damps, so the fill loses about half at each; the folder before this change loses as much. The full-length fill was not run again.

**Open, for the designers.** The BAR's beam arrives at the RCS mismatched (1.81 and 1.23). The strengths after P2 in `LTR_P2_40` are the direct file's, so they were not matched for the beam the BAR gives. Whether a third set of strengths is meant there is theirs to say.

## Amended 2026-12-23: a second machine folder, for the 18 GeV RCS

The designers have the RCS in two versions: 40 cells to 9 GeV and 80 cells to 18 GeV, each with its LTR and RTE. The user asked for the 18 GeV one as a machine of its own. It is a folder beside the first, `EIN/machine_18GeV` (name `ein-18gev`), with its own recipe, and not a mode or a variant within one folder: the rings differ in their elements, so nearly every file differs.

| | `EIN/machine` | `EIN/machine_18GeV` |
| --- | --- | --- |
| RCS | `RCS9GeV40CellV3`, 1509.153 m, 2 cavities | `RCSV6S1`, 1509.234 m, 8 cavities |
| LTR, direct | `LTR_full_40` | `LTR_full_80` |
| LTR, `bar` mode | `LTR_P1` | the same |
| RTE | `rte40_261210` | `rte80_261210` |
| Ramp sheets | `9GeV Lat`, `RF Ramp 9GeV Lat` | `18GeV`, `RF Ramp 18 GeV` (`rf_by: energy`, ADR 0013) |

- **The injector is in both recipes.** The preinjector, ITL, BAR and ETL are identical in the two folders, and the LTR but for nine strengths and two bends' fields. A change to them has to be made in both; a test compares them.
- **The RTE's start says where its beam is** (`elements: rte.lat_start: {ParticleP: ...}`, ADR 0018): the septa of this version steer the beam onto the axis.
- **Copied from the first folder, by hand:** `routes.yaml`, `pulses/`, `sources.yaml`, the BPM types and three tasks. `tasks/rcs-ramp.yaml` is new.

**Validation (2026-12-23).**
- The RCS's tunes, β and dispersion are those of `RCSV6S1.twiss` (Q 43.1297, 47.2100), and its survey is the designers' to 0.5 µm. The LTR and RTE are where Tao puts them.
- The direct beam lands in the RCS with Bmag 1.000 in both planes and 61 mm of dispersion error (35 mm at 9 GeV). Through the BAR the figures are those of 9 GeV: 1.000 and 1.002 into the BAR, 1.81 and 1.23 into the RCS.
- `eicvibe check` finds one thing, `pre-q1166`'s supply, as at 9 GeV.
- **Ramp.** `rcs-ramp` on Xsuite, with radiation: all 20 particles go from 0.75 to 18 GeV and are extracted after the flattop (turn 24 288 of the ramp, 122 ms), with ε_x 28.5 nm, σ_δ 1.41e-3 and σ_z 5.6 mm. Twenty particles say the ramp works, not how much it loses.
- **Direct shots.** 20 on TrackPad, no particle lost. The BAR tasks were not run in this folder: the BAR and its lines are the other folder's.

**Open, for the designers.** The larger dispersion error; an RF sheet for this ring; the 13 correctors of the RCS's type (as at 9 GeV).
