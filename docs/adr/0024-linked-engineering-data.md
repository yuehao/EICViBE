# ADR 0024: Engineering data stay with their engineers: named sources, links and tools

Status: accepted (2026-12-22). Scope: `sources.yaml` in the machine folder (amends ADR 0005), `from` and `limits_from` in the device files (amends ADR 0003 and 0014), `eicvibe sources`, the inspector's records, `eicvibe.store.sources`, `eicvibe.store.tools`.

## Context

EICViBE is to serve the machine's design and construction as well as its commissioning (2026-12-21), so it needs more of what the engineers know. On 2026-12-22 the user decided how: the engineering data can be very complicated, so EICViBE links to external sources, may call engineering tools, and keeps only the necessary data in the machine folder.

Until now the folder could not say where a number was from. A transfer function said how sure it is (`placeholder`, `design`, `measured`), and its workbook was named only in a comment. A supply's limits said nothing: the 111 A of an MIT Bates quadrupole, from its designers, looked the same as the ±50 A of a corrector, which nobody has rated.

## Decisions

1. **The folder keeps a number only if the beam or a check needs it.** That is a magnet's field per ampere, a supply's limits, a cavity's range, a bore. Everything else about a component (drawings, travellers, resistances, cooling, cost, schedule) stays in its engineers' system, one link away. A number moves into the folder when a check starts to use it.
2. **A source is named once, in `sources.yaml`.** It has a title and a place: a `file` (relative to the folder), a `url`, a `document` number or a `tool`. It may have an `owner` and a `revision`. `read` and `sha256` say when the folder's numbers were last taken from it, and what its file was then. `{record}` in a url takes the record's name, so a reference opens its own page in a web system.
3. **A reference is `name#record`**, e.g. `lines#magnets_feb2026/LTR_DIP04`: the source, and where in it.
   - A transfer function and an RF station give it as `from`, a circuit's limits as `limits_from`.
   - **Limits without one are assumed**, and the viewer says so.
   - `source: placeholder | design | measured` stays as it was: how sure a number is, not where it is from.
4. **A component's own records are `links`**, by `branch/occurrence` or a pattern (`ltr/ltr_qua*`). They follow a renamed magnet as the device files do.
5. **The importer writes the references.** `eicvibe import --magnets` gives each transfer function and limit the row it came from. The recipe's database names are the source names. A second row of the same name in a sheet is `name (2)`. Limits it derives (twice the design current) get no reference.
6. **Changed is a problem, missing is not.** `eicvibe check` reports a file that changed since its numbers were taken, a reference to a source that is not named, and a link of no component. A file that is not on this computer is no problem: the machine folder is shared without the workbooks.
7. **A tool is named by the folder and run by the computer.** A source's `tool` and `inputs` say what to ask. The command is in the computer's own tools file (`$EICVIBE_TOOLS`, else `~/.config/eicvibe/tools.yaml`), so opening someone's machine folder never runs a program they chose. `sources.yaml` refuses a command.
   - The program gets one JSON object on its standard input and answers with one, so it can be in any language, with its own environment and licence.
   - It runs without a shell, in an empty scratch folder, with a time limit, and only from the command line (`eicvibe sources FOLDER --ask NAME`), never from the web server.
8. **A tool's answer is compared, never written.** EICViBE shows the field at the most current the supplies give, and the limits, beside the folder's. A person takes a number over, as from a report.

## A tool's question and answer

```json
{"format": "eicvibe-tool 1", "source": "ltr-dipole-model", "inputs": {"gap": 0.04}, "records": ["dip02"]}
```

```json
{"format": "eicvibe-tool 1", "revision": "v3",
 "records": {"dip02": {"transfer": {"kind": "table", "currents": [0, 475], "fields": [0, 0.93], "field_unit": "T"},
                       "limits": [0, 450]}}}
```

`records` are the ones the folder refers to (`""` for the source as a whole).

## The EIN machine, 2026-12-22

`eicvibe sources` on the machine folder, after `eicvibe import --magnets`. No number changed.

| Branch | Field per ampere: design | placeholder | Limits: recorded | assumed |
| --- | --- | --- | --- | --- |
| ltr | 18 | 27 | 16 | 29 |
| itl, bar, etl | 0 | 58 | 0 | 58 |
| prj, prj_gun, prj_spin | 35 | 72 | 35 | 72 |
| rcs | 537 | 16 | 537 | 16 |
| rte | 44 | 35 | 44 | 35 |

None is measured, and the ranges of all 20 RF stations are assumed.

The LTR's magnets are linked to their rows too. **Finding**: the database counts 12 correctors, the lattice had 13, and the designers' next one 14. The database is right for the line it describes (February 2026); LTR_40_80 (September 2026) has four before P1 instead of three. The designers' branch `LTR` (2026-12-17), which the machine took on 2026-12-22 (ADR 0020), adds one more, makes the long ones 30.4 cm instead of 23, and renumbers four of them. The machine has these 14: 13 of the RCS's type and the short one (ADR 0014, amended 2026-12-22).

## Not done yet

- **Owners and web addresses.** The workbooks are copies of 2026-10-16. Their owners, and where the current ones are kept, are the user's to give.
- **A real tool.** The call was tried with stand-in scripts only. The first real one may change what a tool is asked and answers.
- **Other numbers with a source in words**: the recipe's geometry facts (`source:` in `import.yaml`), bores and good-field radii (ADR 0018), beams and ramps (their files' own provenance).
- **Transfer-function services** (ADR 0003) are still an interface: no deployment has one.
- **A view for engineers**: `eicvibe sources`' table in the viewer, and a list of what each owner still has to give.
