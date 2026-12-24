"""``eicvibe`` for machine folders.

eicvibe check FOLDER      load the folder and report problems
eicvibe build FOLDER      check, then write build/
eicvibe import FOLDER     import the design files by the folder's import.yaml (ADR 0020): the first
                          time, write the folder; then show how they differ from the lattice files,
                          and with --write replace those. --match matches the lattice files in place,
                          --ramps writes the rings' ramps, --modes the operating modes the design files
                          give, --magnets the supplies' transfer functions.
                          Each writes all of its files or, where it fails, none
eicvibe pulses FOLDER     list the rings' pulse programs; --solve finds their kicks to their aims
eicvibe sources FOLDER    where the engineering data are recorded (ADR 0024): what rests on each source, and
                          what has none; --ask asks a source's engineering tool and shows how its numbers
                          differ from the folder's, which stay as they are
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

from .edits import edited
from .machine import build_machine, check_machine, load_machine, update_names
from .yamlio import FileError

_NOT_MATCHED = "the match did not reach its targets (NOT MATCHED above)"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eicvibe", description="Work with an EICViBE machine folder.")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="load the folder and report problems")
    check.add_argument("folder", type=Path)
    build = commands.add_parser("build", help="check, then write build/ (lattice, registry, manifest)")
    build.add_argument("folder", type=Path)
    imports = commands.add_parser(
        "import",
        help="import the design files by the folder's import.yaml (ADR 0020)",
        description="Import the design files by the machine folder's import.yaml (ADR 0020). The first "
        "time it writes the folder; later it shows how the design files differ from the lattice files, "
        "and --write replaces those (devices, naming, settings and routes people edited are kept). The "
        "import is matched first by the recipe's match steps, unless --no-match.",
    )
    imports.add_argument("folder", type=Path, help="the machine folder, holding import.yaml")
    imports.add_argument("--write", action="store_true", help="replace the lattice files with the import")
    imports.add_argument(
        "--devices",
        action="store_true",
        help="with --write: device references follow renamed magnets, and new instruments become BPMs",
    )
    imports.add_argument(
        "--renamed",
        action="append",
        default=[],
        metavar="BRANCH/OLD=NEW",
        help="an occurrence the design renamed, when its old name is now another's (a line renumbered); "
        "may be repeated. Its id, and with --devices its supply, follow it",
    )
    imports.add_argument(
        "--no-match", action="store_true", help="import the design files' strengths as they are"
    )
    imports.add_argument(
        "--match", action="store_true", help="match the folder's own lattice files in place, by the recipe"
    )
    imports.add_argument("--ramps", action="store_true", help="add or replace the rings' ramps (ramps/) only")
    imports.add_argument(
        "--beams",
        action="store_true",
        help="add or replace the beams delivered at branches' starts (beams/) only",
    )
    imports.add_argument(
        "--modes",
        action="store_true",
        help="put the operating modes the design files give into settings/ only; what people set there "
        "beside them is kept",
    )
    imports.add_argument(
        "--magnets",
        action="store_true",
        help="give the supplies the parameter databases' transfer functions and limits "
        "(devices/power.yaml only); measured transfer functions and limits people set are kept",
    )
    imports.add_argument(
        "--limits",
        action="store_true",
        help="with --magnets: the databases' limits in place of those people set, too",
    )
    imports.add_argument(
        "--convert-bmad", action="store_true", help="first stage the recipe's Bmad designs as MAD-X again"
    )
    imports.add_argument(
        "--bmad-bin", type=Path, help="the folder of Bmad's programs (tao, bmad_to_mad_sad_elegant)"
    )
    imports.add_argument("--engine", default="xsuite", help="the engine that matches: xsuite or trackpad")
    pulses = commands.add_parser("pulses", help="the rings' pulse programs; --solve finds their kicks")
    pulses.add_argument("folder", type=Path)
    pulses.add_argument("names", nargs="*", help="the pulse files (pulses/<name>.yaml); all by default")
    pulses.add_argument("--solve", action="store_true", help="find the kicks' peaks to their programs' aims")
    pulses.add_argument("--engine", default="xsuite")
    sources = commands.add_parser(
        "sources", help="where the engineering data are recorded, and what has no source (ADR 0024)"
    )
    sources.add_argument("folder", type=Path)
    sources.add_argument(
        "--ask",
        metavar="SOURCE",
        action="append",
        default=[],
        help="run this source's engineering tool, as this computer's tools file has it, and compare its "
        "numbers with the folder's; writes nothing",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "import":
            return _import(args)
        if args.command == "pulses":
            return _pulses(args)
        if args.command == "sources":
            return _sources(args)
        problems = check_machine(args.folder)
        machine = load_machine(args.folder)
    except FileError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    lattice, registry = machine.lattice, machine.registry
    occurrences = sum(len(b.occurrences) for b in lattice.branches)
    strings = sum(c.series for c in registry.circuits)
    print(
        f"{lattice.name}: {len(lattice.branches)} branches, {occurrences} elements, "
        f"{len(registry.devices)} devices, {len(registry.circuits)} power circuits ({strings} strings)"
    )
    for problem in problems:
        print(f"  {problem}")
    if args.command == "build":
        changes = update_names(args.folder)
        names = [c for c in changes if c.startswith("eic ")]
        for change in names[:20]:
            print(f"  {change}")
        if len(names) > 20:
            print(f"  … and {len(names) - 20} more EIC names")
        for change in changes:
            if change.startswith("ids "):
                print(f"  {change}")
        for path in build_machine(args.folder).values():
            print(f"wrote {path}")
        return 1 if [p for p in problems if not p.startswith("names: ")] else 0
    return 1 if problems else 0


def _import(args) -> int:
    from eicvibe.domain.lattice import with_design
    from eicvibe.importers import machine as importing
    from eicvibe.importers.matching import match_design, match_report

    from .beams import write_beam
    from .machine import (
        ROUTES_FILE,
        is_machine,
        load_lattice,
        read_routes,
        read_routes_file,
        set_design,
        set_elements,
    )
    from .ramps import write_ramp
    from .recipe import designs_folder

    folder = Path(args.folder)
    recipe = importing.recipe_of(folder)
    if args.limits and not args.magnets:
        print("error: --limits goes with --magnets", file=sys.stderr)
        return 1
    if args.convert_bmad:
        from eicvibe.importers.bmad import bmad_tools

        for source, conversion in importing.stage_bmad(
            folder, recipe, tools=bmad_tools(args.bmad_bin)
        ).items():
            print(f"{source} -> {conversion.madx}")
            for note in conversion.notes:
                print(f"  {note}")
    try:
        renamed = _renames(args.renamed)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if (args.match or args.ramps or args.beams or args.modes or args.magnets or renamed) and not is_machine(
        folder
    ):
        print(f"error: {folder} is not a machine folder yet: import its design files first", file=sys.stderr)
        return 1
    if args.ramps:
        found_ramps = importing.ramps(folder, recipe)
        with edited(folder) as draft:
            written = [path.relative_to(draft) for ramp in found_ramps for path in write_ramp(draft, ramp)]
        for path in written:
            print(f"wrote {folder / path}")
        return _report(folder)
    if args.beams:
        found_beams = importing.delivered_beams(folder, load_lattice(folder), recipe)
        with edited(folder) as draft:
            written = [path.relative_to(draft) for beam in found_beams for path in write_beam(draft, beam)]
        for path in written:
            print(f"wrote {folder / path}")
        return _report(folder)
    if args.modes:
        with edited(folder) as draft:
            lattice = load_lattice(folder)
            written = [p.relative_to(draft) for p in importing.write_modes(folder, lattice, recipe, draft)]
        for path in written:
            print(f"wrote {folder / path}")
        return _report(folder)
    if args.magnets:
        from eicvibe.importers.magnets import apply_magnets, magnets_report

        path, plan = apply_magnets(folder, recipe, limits=args.limits)
        print(f"wrote {path}")
        print("\n".join(magnets_report(plan)))
        return _report(folder)
    if args.match:
        if recipe.match is None:
            print(f"error: {folder}/import.yaml has no match steps", file=sys.stderr)
            return 1
        lattice = load_lattice(folder)
        routes = {r.name: r for r in read_routes(folder, lattice)}
        found = match_design(lattice, recipe.match, routes, engine=args.engine)
        print("\n".join(match_report(found, lattice)))
        if not found.success:
            print(f"error: {_NOT_MATCHED}: nothing written", file=sys.stderr)
            return 1
        if found.changed:  # a step changed the lattice: its changes, the floor they move and the strengths
            matched = importing.on_floor(with_design(found.lattice, found.values), recipe)
            changes = set_elements(folder, matched, lattice)
        else:
            changes = set_design(folder, found.values, lattice)
        print(
            f"set {len(changes)} values in the lattice files"
            if changes
            else "already matched: nothing written"
        )
        return 0

    reached = True
    assembled = importing.assemble(folder, recipe)
    if recipe.match is not None and not args.no_match:
        routes = {r.name: r for r in read_routes_file(folder / ROUTES_FILE, assembled.lattice)}
        found = match_design(assembled.lattice, recipe.match, routes, engine=args.engine)
        print("matched the design (--no-match imports it as it is):")
        print("\n".join(match_report(found, assembled.lattice)))
        reached = found.success
        if not reached and (args.write or not is_machine(folder)):
            print(
                f"error: {_NOT_MATCHED}: nothing written (--no-match imports the design files' strengths "
                "as they are)",
                file=sys.stderr,
            )
            return 1
        matched = with_design(found.lattice, found.values)
        assembled = importing.Assembled(
            importing.on_floor(matched, recipe) if found.changed else matched,
            assembled.notes,
            assembled.sources,
            assembled.madx_version,
            assembled.names,
        )
    if not is_machine(folder):
        written = importing.write_new_machine(folder, assembled, recipe)
        print(
            f"wrote a new machine folder, {folder} ({len(written)} files) "
            f"from {designs_folder(folder, recipe)}"
        )
    else:
        changes = importing.update_machine(
            folder, assembled, write=args.write, devices=args.devices, given=renamed
        )
        if not changes:
            print(f"{folder}: the lattice files match the design files")
        else:
            counts = Counter(f"{c.kind.value} {c.entity}" for c in changes)
            print(f"{folder}: the design files differ from the lattice files:")
            print("  " + ", ".join(f"{n} {what}" for what, n in sorted(counts.items())))
            for change in changes[:40]:
                print(f"  {change}")
            if len(changes) > 40:
                print(f"  ... and {len(changes) - 40} more")
            print(
                ("replaced the lattice files" + (" and updated the device files" if args.devices else ""))
                if args.write
                else "nothing written; --write replaces the lattice files, --devices also the device files"
            )
        if modes := importing.mode_changes(folder, load_lattice(folder), recipe):
            print(f"{folder}: settings/ differ from the design files (--modes writes them):")
            print("\n".join(f"  {change}" for change in modes))
        if not reached:
            print(f"{_NOT_MATCHED}: --write would refuse these strengths")
    return _report(folder) if reached else 1


def _renames(given: list[str]) -> dict[tuple[str, str], str]:
    """``--renamed branch/old=new``, as ``(branch, new name)`` to the old name."""
    renamed = {}
    for text in given:
        where, _, new = text.partition("=")
        branch, _, old = where.partition("/")
        if not (branch and old and new):
            raise ValueError(f"--renamed takes branch/old=new, not {text!r}")
        if (branch, new) in renamed:
            raise ValueError(f"--renamed gives {branch}/{new} to two occurrences")
        renamed[(branch, new)] = old
    return renamed


def _pulses(args) -> int:
    from .machine import load_lattice, read_routes
    from .pulses import read_pulses, write_pulses

    folder = Path(args.folder)
    found = read_pulses(folder)
    names = args.names or sorted(found)
    if unknown := [n for n in names if n not in found]:
        print(f"error: no pulses/{', '.join(unknown)}.yaml in {folder}", file=sys.stderr)
        return 1
    if args.solve:
        from eicvibe.virtual.bumps import solve_pulses

        lattice = load_lattice(folder)
        routes = {r.name: r for r in read_routes(folder, lattice)}
        for name in names:
            found[name] = solve_pulses(lattice, routes, found[name], engine=args.engine)
            print(f"wrote {write_pulses(folder, found[name])}")
    for name in names:
        pulses = found[name]
        print(
            f"{name}: ring {pulses.branch}, route {pulses.route}, "
            f"{pulses.shape.value} {pulses.width * 1e9:g} ns"
        )
        for which in ("injection", "extraction"):
            program = getattr(pulses, which)
            if program is None:
                continue
            kicks = ", ".join(
                f"{k.kicker} {k.peak * 1e3:.4f}" + (f" (turn {k.turn:+d})" if k.turn else "")
                for k in program.kicks
            )
            print(f"  {which}: {kicks} (mrad of {program.kicks[0].parameter})")
    return _report(folder) if args.solve else 0


def _sources(args) -> int:
    from .sources import sources_report
    from .tools import ToolError, ask, compared

    machine = load_machine(args.folder)
    if not args.ask:
        print(f"{machine.lattice.name}: " + "\n".join(sources_report(args.folder, machine)))
        return 0
    for name in args.ask:
        try:
            answer = ask(machine, name)
        except ToolError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        print("\n".join(compared(machine, name, answer)))
    return 0


def _report(folder: Path) -> int:
    try:
        problems = check_machine(folder)
    except FileError as error:
        print(f"error: {error}")
        return 1
    for problem in problems:
        print(f"  {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
