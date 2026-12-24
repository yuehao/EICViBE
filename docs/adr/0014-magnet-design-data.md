# ADR 0014: Magnets' field per ampere and supplies' limits from the designers' databases

Status: accepted (2026-10-16). Scope: transfer functions of source `design` (amends ADR 0003), the machine check of design currents against supply limits, `eicvibe.importers.magnet_tables`, `eicvibe.machines.ein_magnets`, `eicvibe.store.device_files.set_supplies`, and the EIN machine folder's `devices/power.yaml`. Amended by ADR 0020 (2026-11-11): the EIN's facts named here moved from `eicvibe.machines` to its machine folder's `import.yaml`. Amended by ADR 0024 (2026-12-22): each transfer function and limit names the database row it is from (`from`, `limits_from`), in place of the comment of decision 5; limits without one are assumed. Amended 2026-12-22 (one corrector type for the RCS, the LTR and the RTE; its February 2026 design): below.

## Context

Every supply of the EIN machine folder had a placeholder transfer function (1 mT per ampere for a dipole, 0.1 T/m for a quadrupole, 1 T/m² for a sextupole, 1 mT m for a corrector) and limits of twice its design current through it (ADR 0003). So the currents a person saw and set in the virtual accelerator were not the machine's: an LTR quadrupole read 109 A where its magnet takes 71.6 A, an RCS main dipole 54 A where it takes 287 A.

The EIC parameter databases in the EIN folder (`einlattices/01_PreInjector`, `03_RCS`, `04_LTR-RTE Transfer Line Parameter Database.xlsx`) give the magnets' coils and apertures, the currents their designers computed, and for some the most current they or their supplies take:

- the transfer lines' sheet (`magnets_feb2026`): every LTR and RTE dipole and quadrupole, its length, gap, turns, and its current at the line's top energy; the MIT Bates quadrupole's maximum (K1 6.75 at 0.75 GeV: 110.9 A);
- the RCS's (`9GeV Lat`, `Magnets9GeV`, `Magnets`): the 40-cell ring's dipole (6 turns, 4 cm gap), quadrupole (4 turns a pole, 2 cm bore), the strongest K1 and K2 at 9 GeV (0.662, 10), the 0.2 m sextupole (4 turns, 2 cm), the corrector redesigned for 13 mT m at 25.2 A (2025-10-10);
- the preinjector's (`magnets_Jul2025_latest`, `power supply`): its quadrupoles (10 turns a pole, 5 or 2 cm bore), solenoid coils (40 or 80 turns), gun dipole (40 turns, 10 cm gap), and its supplies' models (16 V 150 A for the linac quadrupoles, 30 V 50 A for the gun solenoids, 20 V 76 A and 100 V 150 A for the spin solenoids, 30 V 25 A for the gun dipole).

The BAR's database describes the older ring derived from the NSLS VUV ring, not the BAR of the machine folder (V9.6); the correctors of the lines and the preinjector have no coil in theirs.

## Decisions

1. **A transfer function from a magnet's design is of source `design`** (amends ADR 0003): its coil and aperture, as its designers give them; a property of the magnet type, not measured on the magnet. It sits between `placeholder` and `measured`; the viewer's inspector shows it.
2. **A magnet's field per ampere is its coil's, by the formula its designers used**, with the exact mu0 (`eicvibe.importers.magnet_tables`): a quadrupole's gradient 2 mu0 N I / r², a sextupole's 6 mu0 N I / r³, a solenoid's field mu0 N I / L, a dipole's 2 mu0 N I / g with N turns a coil (the lines' and the preinjector's sheets) or mu0 N I / g with N turns in all (the RCS's). The sheets round mu0 (1.257 G cm/A, 1/796178), so their currents are 3 to 5e-4 off ours.
3. **A supply's limits are its rating or its magnet's design maximum where the databases give one**: the MIT Bates quadrupole's 110.9 A (LTR, RTE); the RTE's QFH and QDH at 18 GeV, the line's top energy; the RCS's magnets at what its designers ask of them at 9 GeV (dipoles 3450 A, quadrupoles 791 A, sextupoles 79.7 A, correctors ±25.3 A); the preinjector's supply models. Elsewhere, twice the design current, as before, now through the real transfer function (or twice the designers' current where the lattice's is zero). A supply keeps its sign: unipolar, its wiring giving the field's sign, or bipolar.
4. **The machine check compares design currents with limits, and people see both.** `eicvibe check` (`MachineRegistry.power_problems`) reports a magnet whose design value needs a current beyond its supply's limits: a design its supply cannot run. A string's magnets are still checked for one current first. The viewer and the admin page show such a current in red, with the limits it is beyond (the inspector's power block, the setpoints, the settings table: the VA's settings say `beyond` and the element view its design current, beyond the limits too); and they mark a placeholder transfer function as one (an amber badge), since its current is not the real magnet's, beside `design` (blue) and `measured` (green). A setting's `source` is the least sure of its magnets'.
5. **The EIN machine folder takes them in its power file, in place** (`eicvibe import FOLDER --magnets`, by the rules of its `import.yaml`, ADR 0020; until 2026-11-11 `python -m eicvibe.machines.ein FOLDER --magnets`; `set_supplies`): the named transfer functions are added under `transfer:` with a comment saying where each comes from, and each circuit takes its transfer function and limits; nothing else in the file, or in the folder, changes. A magnet the databases give no coil for keeps its placeholder.
6. **What people measured or set stays** (2026-12-21). `--magnets` never replaces a transfer function of source `measured`, or a service's, nor the limits of the circuits that have it. Limits have no source in the file, so those that are neither the ones a folder starts with nor the databases' are taken as people's: they stay, the report lists them beside the databases', and `--limits` takes the databases'. A workbook the recipe names and that is not there is an error, no longer skipped.

## Findings

- **Eight preinjector quadrupoles need more than their supplies give.** The magnet table (July 2025, "updated for 1.5 nC") asks 151 to 228 A of the three 5 cm quadrupoles before the linac and of five 2 cm linac quadrupoles (the strongest, QD2_L13 at 14.3 T/m, 227.6 A), while the supplies' sheet (September 2024) has 16 V, 150 A supplies for them ("max operating current" 122 A). One of the two is out of date; `eicvibe check` lists them.
- The RCS dipoles are three strings (the 156 main bends, and the arc ends' 2 and 4) of one magnet type: at 9 GeV the main string needs 3444 A, the others 1722 and 2583 A.
- The RCS's sextupoles have a supply each in the machine folder, where its designers' plan has two families (80 focusing, 80 defocusing) on two supplies.

## Not done yet

- The supplies' dynamics: the databases give some magnets' resistance and inductance (the RCS's 13 mT m corrector 5.2 Ohm; the BAR's and the 18 GeV RCS's magnets) and some supplies' voltages, which limit how fast a current can change; the virtual accelerator ramps settings over a fixed number of turns instead.
- Correctors of the transfer lines and the preinjector, septa, kickers, the RTE's dipoles, the spin line's magnets (whose energy is not settled, ADR 0012) and the BAR: no coil in the databases.
- Measured excitation curves, and saturation: the design transfer functions are linear (the RCS dipole at 0.65 T, the preinjector's quadrupoles at up to 0.29 T on the pole).

## Validation (2026-10-16)

- Design currents through the new transfer functions against the databases' own, where the magnet and its strength are the same: the LTR's quadrupoles 01 to 06 and dipoles 01, 02, 04, 05 within 3e-4; the RTE's quadrupoles at 10 GeV within 1e-3 (the sheet's Bρ = E/0.3 adds 7e-4), but QDH3, at zero in the lattice and K1 0.0085 in the sheet; the preinjector's 27 quadrupoles within 5.1e-4; the RCS's main dipole at injection 286.98 A against the sheet's 287.03 A. The LTR's quadrupoles 07 to 19 differ as they should: they were rematched for one LTR setting without a BAR mode (ADR 0007's EIN decisions; the designers' two settings are back since 2026-12-22, ADR 0020).
- The EIN machine folder: 669 circuits took 13 transfer functions; 66 supplies kept placeholders; only `devices/power.yaml` changed; `eicvibe check` reports the eight preinjector quadrupoles above.

## Amended 2026-12-22: one corrector type for the RCS, the LTR and the RTE

On 2026-12-22 the user asked for as few corrector types as possible. The lattice had six lengths of them outside the preinjector: the RCS's 0.3078 m, the RTE's 0.308 m, the LTR's 0.30436 and 0.11 m, the ITL's and ETL's 0.2 m, and the BAR's 0.222 m.

**The RCS's corrector is the type.** It gives 13 mT m and is 308 mm of steel, 370 mm over its coils. That is the RTE's length, and its strength covers what each line asks:

| Line | Asked | The corrector gives |
|---|---|---|
| RTE (`CORR`) | 0.2 mrad at 18 GeV: 12 mT m | 13 mT m |
| LTR (`LTR_CORR`) | 2 mrad at 0.75 GeV: 5 mT m | 13 mT m, 5.2 mrad |

One rule of the recipe gives its transfer function and ±15 A to all 209 (184, 13 and 12). The LTR's take its length (ADR 0020, `in_place`). The LTR's short one, ltr_cor13, stays a second type.

**Its design is the one of February 2026: 13 mT m at 15 A** (340 turns a pole, 1.5 Ohm, 0.081 H). The `Magnets` sheet has it as a picture under "Corrector parameters updated in Feb 2026"; the reader had taken the block before it, of October 2025, with 25.205 A. The reader's `corrector` option may now give the numbers beside the heading: `{heading, field, current}`. The heading must be in the sheet. So the RCS's correctors have the kick they had at their limit, at 0.6 of the current, and a current saved before this gives 1.68 times its kick. The picture's 5173 ampere turns are 15.2 A in 340 turns, 1.4 % more than its 15 A.

**The short corrector is kept, the user's decision of 2026-12-22.** ltr_cor13 (11 cm) stands in 22.2 cm, between ltr_bpm15 and ltr_qua14, where no other type fits. It was first taken out, then restored with a second type accepted. It keeps a placeholder transfer function and assumed limits: its row (`LTR_CORR12`) asks 2 mrad and gives 10 cm and no coil. At 11 cm, 5 mT m is 45 mT.

What it is worth was studied. A linear model of the line corrected 2000 random sets of errors: quadrupoles off by 0.2 mm rms, BPMs by 0.15 mm, bends by 1e-3 in field and 0.5 mrad in roll, the beam starting 0.5 mm and 0.1 mrad off. Its transfer matrices are Xsuite's.

| LTR | Orbit after correction, rms | Left at the septum's exit, x | y | Largest kick (95 %) |
|---|---|---|---|---|
| 13 and the short one | 0.22 / 0.20 mm | 94 um, 11 urad | 62 um, 7 urad | 4.0 mT m |
| 13 of one type | 0.22 / 0.20 mm | 140 um, 20 urad | 77 um, 11 urad | 4.0 mT m |
| 14 of one type, one after ltr_qua15 | 0.22 / 0.20 mm | 59 um, 3 urad | 49 um, 2 urad | 4.0 mT m |

To set the beam's angle at the septum by 1 mrad, ltr_cor13 with ltr_cor14, 0.8 m apart, need up to 14 mT m. ltr_cor12 with ltr_cor14 need up to 6. A corrector after ltr_qua15 would do best, but its middle would be 37 cm from the RCS's axis, beside the RCS's own magnets: it needs their outlines first.

**One place is tight: ltr_cor04.** With its coils (31 mm beyond the steel at each end) the corrector is 7 mm from ltr_bpm04, and it reaches ltr_qua05's effective length, beyond which that quadrupole's own coils stand. The others have at least 7 mm to a BPM and 17 mm to a magnet. If the outlines do not fit, ltr_cor04 can go before ltr_qua04, where 66 cm are free: the orbit past the BAR is corrected as well. Its use for the beam into the ITL was not looked at.

**Not changed: the ITL's and ETL's 6 and the BAR's 8.** Between the quadrupoles beside icorr_1, ecorr_2 and ecorr_3 there are 319, 292 and 361 mm, less than the RCS's 370 mm. The BAR's have a skew quadrupole's winding too. The two could be one type, the BAR's (22 cm), if it fits in ecorr_2's 292 mm between the MIT Bates quadrupoles' coils, whose length is not in the databases.
