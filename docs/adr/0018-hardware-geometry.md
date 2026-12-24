# ADR 0018: Hardware geometry in the machine files: injection offsets, the septum's knife, magnets' bores

Status: accepted (2026-11-10). Scope: `BoreP` (amends ADR 0001), patches where a line's beam crosses a shared magnet off the ring's orbit (amends ADR 0004), the optics of a line that starts with patches (amends ADR 0006), and the EIN machine folder's BAR, ITL and ETL (`eicvibe.machines.ein`). Related: ADR 0005 (machine files), ADR 0007 (injection and extraction offsets in tracking). Amended by ADR 0020 (2026-11-11): the EIN's facts named here moved from `eicvibe.machines` to its machine folder's `import.yaml`.

## Context

The BAR's design paper (I. Lobach et al., "Beam Accumulator Ring design for the Electron–Ion Collider Injector Complex", NIM A 2026, DOI 10.1016/j.nima.2026.171918; accepted manuscript on OSTI, 3424266) and the BAR readme give the injection's geometry in hardware terms. The injected beam leaves the septum 36.235 mm outside the stored orbit, parallel to the bump (1.75 mrad). The septum's knife is 30 mm out, and nothing survives beyond it. The injected and extracted beams pass 33.6 mm off the axis of the two quadrupoles beside the septum, which are therefore re-machined from a 64.8 mm to a 100 mm bore. The transport lines' pipe narrows to 1″ where it passes the BAR's quadrupole. The paper also gives every magnet family's good-field radius and the radius its multipoles are quoted at.

The EIN machine folder had none of this. The floor plan joined the ITL and ETL to the BAR at the septum's pole faces, so the lines met the stored orbit at one point with a 1.75 mrad kink, as in the designers' own survey (`BAR_combined_madx_survey.csv`). A beam tracked down the ITL therefore entered the BAR on its orbit, and `notebooks/Ex02_bar_merging.ipynb` added the offset and an assumed blade by hand.

## Decisions

1. **The hardware's geometry lives in the lattice files, in PALS's groups where PALS has them.**
   - Where a line's beam crosses a shared magnet's face off the ring's orbit, it is a `Patch` (`PatchP`) between the line's traversal and its fork.
   - A septum's knife is an `ApertureP`: one-sided, so `RECTANGULAR`, with the plate's `thickness`.
   - A magnet's bore is in `BoreP`.
   - The numbers' sources are written beside them in the importer (`SEPTUM_OFFSET`, `SEPTUM_KNIFE`, `EIN_BORES`), and in `MetaP.description` where people will look for them (the patches, the BAR's septum, the re-machined Q1).
2. **`BoreP` is an EICViBE extension** (PALS describes the beam pipe, not the magnet around it), allowed on the magnet kinds (Bend, Multipole, Quadrupole, Sextupole, Octupole, Solenoid, Kicker). Its fields:
   - `radius`: the circle the pole tips touch;
   - `gap` and `width`: a dipole's, septum's or kicker's gap between its poles, on the reference orbit;
   - `good_field_radius`;
   - `reference_radius`: where the multipole content is quoted, in units of 1e-4.

   Engines ignore it; it is for people, checks and clearances.
3. **The EIN septum's injection and extraction are patches.**
   - The ITL ends with `injection_offset`: from the injected orbit on the septum's exit face to the stored one, 36.235 mm along the face and turned by the bend's e2. In the ITL's frame: x_offset −36.2349 mm, z_offset +63.4 µm, y_rot +1.75 mrad.
   - The ETL starts with `extraction_offset`: x_offset +36.235 mm, y_rot +1.75 mrad (e1). The BAR's fork lands on it.
   - The forks now join orbits, as PALS does. The septum's faces stay those of one rectangular magnet, and the loop LTR → ITL → BAR → ETL → LTR closes to 1e-14 m.
   - The BAR now sits 36.2 mm further from the LTR than in the designers' survey. P1 and P2, which the paper fixes on the LTR 21.8 m apart, are still 21.800 m apart.
4. **A line that starts with patches starts its optics on its axis past them** (`eicvibe.engines.model.entry_orbit`). This covers a line's own optics from its fork and a route's segment after a join. The patches say where the extracted beam crosses the septum, and the ring's extraction kickers put it there, so the line's design optics begin on its axis. Tracking still carries the coordinates as they are (ADR 0007): what a beam does with the kickers as set. *Amended 2026-12-23:* a line whose start states where its beam is (`ParticleP`: x, px, y, py) starts its optics there. The 80-cell RTE needs it: its two septa have a field of their own beside their bend angle (Bmad's `DG`), which brings a beam that the kickers left 31.1 mm and 4.65 mrad off onto the axis. A beam started on the axis would leave them 0.5 mrad off it. The recipe gives the start's coordinates from the design (`elements`, ADR 0020), and the orbit is on the axis past the septa to 3.5 µm.
   - This applies to the RTE too, whose optics ran 15 mm and 3.1 mrad off its axis from the start (4 cm further on) before.
   - The patches' 1.75 mrad turn is real for the dispersion. A kicked trajectory's px does not depend on δ, so it changes η′ by 1.75 mrad in the injected beam and at the ETL's start. The P2 match takes it up.
5. **Re-importing keeps identities when an import adds something.** The builder's ids follow the order things are made in, so a new element shifted later ids onto ids the folder had given other occurrences, and `adopt_ids` failed. A new entity whose id the old revision used now gets another one, so it cannot take an old entity's identity, or its devices.
6. **An in-place update keeps every float.** ruamel rebuilt some floats it read in exponent form a unit in the last place off (6.341121763384612e-05 written back as …611e-05). `yamlio` now writes ruamel's text only when it reads back exactly, and Python's shortest exact form otherwise.

## The values

| What | Value | Source |
| --- | --- | --- |
| Injected/extracted orbit on the septum's faces | 36.235 mm outside the stored orbit, 1.75 mrad | BAR readme (V9); Lobach et al. §4.3; WEP1324 (13.5 mm from the bumped beam) |
| Septum knife, inner face | x = 30 mm (BAR septum, `x_max`, both ends) | Lobach et al. Fig. 11 |
| Knife thickness | 2.4 mm (ITL/ETL septum: `x_min` = −3.835 mm at its exit/entrance) | APS PAR septum, PAC'95 FAP12 Table 1 (the BAR reuses its design, Lobach et al. §6); the APS's magnet page gives 2 mm |
| Septum gap | 22 mm | APS PAR septum, FAP12 |
| BAR Q1 (2, beside the septum) | bore radius 50 mm | Lobach et al. §6, Table 6 (100 mm aperture) |
| BAR Q2–Q4, ITL and ETL quadrupoles | bore radius 32.4 mm | MIT Bates, 64.8 mm (Lobach et al. §6) |
| Good-field radius | BAR dipoles 15 mm; quadrupoles and sextupoles 25 mm; ITL/ETL dipoles and quadrupoles 14 mm; correctors 20 mm | Lobach et al. §5.1 |
| Multipoles quoted at | BAR dipoles 20 mm; quadrupoles and sextupoles 25 mm; ITL/ETL 14 mm | Lobach et al. Eq. 5, §5.1 |
| BAR dipole gap | 55 mm on the reference orbit (the lattice's edge integral 0.01375 m = 0.5 × 27.5 mm) | Lobach et al. Table 4 |

## Consequences

- **A design particle tracked down the ITL lands on the injected trajectory**, x = 36.235 mm and px = −1.750 mrad in the BAR's coordinates, in Xsuite and TrackPad alike. `Ex02_bar_merging` reads the offset and the knife from the lattice.
- **Route shots along `bar` (`RouteRun`) now inject 36 mm off the orbit, and the stored beam reaches the ETL 36 mm off its axis.** This is the RCS's and RTE's situation in ADR 0007: the bumps and kickers are not set in any mode, and a one-pass route cannot fire a one-turn pulse.
- **The matched design moved a little**, re-matched from the folder's own strengths:
  - P1's quadrupoles (ltr_qua08, ltr_qua09) by about 10%;
  - the ITL's, ETL's and merge quadrupoles by under 1%;
  - the dispersion left at BAR injection is now 177 mm with a slope of 82 mrad, H 0.110 m (it was 185 mm, 86 mrad, 0.119 m).

## Findings

- **The designers' survey joins the lines at the stored orbit.** The ITL's last row and the BAR's first meet at (−1.308929, 0.2) with only the 1.75 mrad kink, so the survey leaves out the 36 mm. The paper's facts need the offset: the 30 mm knife, Q1's re-machined bore, the 1″ pipe past Q1 (and the readme's "the pipe now clears Q1"). Which one the building layout follows is for the BAR's designers to say.
- **A fresh import matches from the design files' strengths and lands on another solution for the LTR's merge quadrupoles** than the folder holds (ltr_qua16 Kn1 0.04 against the folder's 1.03). This change was applied matching from the folder's own strengths. A plain `eicvibe import FOLDER --write` (ADR 0020) would replace that solution.

## Not done yet

- **Engines do not apply apertures yet** (`Effect.APERTURES`, ADR 0006). The knife acts in tracking only where a notebook checks it, as Ex02 does.
- **The BAR's octagonal chamber and the lines' pipes are not entered.**
  - The BAR chamber is ±40 mm × ±20 mm (Lobach et al. Fig. 11, ref. 52).
  - The lines' pipe is 1.5″, and 1″ near the BAR's quadrupole.
  - One profile is shared by every element of a line, and how the files should say that once is open.
- **No mode sets the injection and extraction kickers' one-turn programs.** Done for the virtual BAR by ADR 0019 (pulse programs, turn by turn); route shots still cross the BAR in one pass.
- **Unknown so far:** the BAR sextupoles' bore, the dipoles' gap widths, the kickers' apertures, and the knife's thickness for the BAR's own septum (2.4 mm or the APS's 2 mm).

## Validation (2026-11-10)

- **Floor:** the ITL leaves the septum's exit face at (36.235 mm, 0, 0) and −1.75 mrad in the stored orbit's frame; the ETL enters the entrance face at (36.235 mm, 0, 0) and +1.75 mrad. The loop closes to 7e-15 m and 0 rad. P1–P2 is 21.800 m. The ITL's knife limit lies at x = 32.4 mm in the BAR's frame (`test_the_septum_knife_is_one_plate_seen_from_each_beam`).
- **Optics at equal strengths:** the ITL's and ETL's betas and alphas are unchanged to 3e-6 (the patches' 63 µm). Their η′ moves by 1.75 mrad.
- **Folder:** the EIN folder took 2 patches, 1 fork landing, 3 knife apertures, 26 definitions with `BoreP` and 2 descriptions, plus 25 re-matched strengths. `eicvibe check` reports only ADR 0014's eight preinjector quadrupoles. A further import changes nothing.
