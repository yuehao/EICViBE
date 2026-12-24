"""Run a virtual ring or route and look at its BPM data: ``eicvibe-virtual``.

    eicvibe-virtual ring MACHINE --branch bar --out runs/bar1 [--turns N] [--kick-x RAD] [--kick-every N]
                    [--set rfc:RFP.voltage=120e3] [--engine trackpad] [--fidelity standard] [--particles 100]
                    [--mode MODE] [--errors errors.yaml] [--ramp-at TURN] [--no-pulses]
    eicvibe-virtual route MACHINE --route bar --out runs/bar-route [--mode MODE] [--shots N] [--rate 2]
                    [--errors errors.yaml]
    eicvibe-virtual route LATTICE --through ltr,rcs --out runs/direct
    eicvibe-virtual task MACHINE [NAME] [--runs runs]   a commissioning task, tasks/<name>.yaml (none: list)
    eicvibe-virtual show runs/bar1 [--turns 1024]
    eicvibe-virtual export runs/bar1 acquisition.h5 [--start TURN] [--turns 1024] [--format sdds]

``ring`` tracks until N turns (or Ctrl-C), recording every BPM every turn into
the run folder, with the magnets', supplies' and BPMs' errors of ``--errors``
(a YAML or JSON :class:`~.errors.ErrorSpec`, ADR 0011), and from turn ``--ramp-at`` ramps the ring
as the machine folder's ramp profile says (ramps/, ADR 0013). A ring whose kickers the folder pulses
(pulses/, ADR 0019) takes its bunches down the lines before it, unless ``--no-pulses``. ``route`` sends
shots along a route of the machine's ``routes.yaml`` (or through the branches given), recording every
BPM every shot. Each starts at the settings of the operating mode its route is run with (routes.yaml), the
lattice's own where it has none, or ``--mode``'s; ``show`` reads a run's folder, also while the run goes
on; ``export`` writes turns (or shots) to a file: HDF5, EICViBE's own (``read_hdf5``), or for
a ``.sdds`` file (or ``--format sdds``) the SDDS turn-by-turn layout, which
tools made for SDDS files read.
"""

import argparse
import signal
import sys
import time
from pathlib import Path

import numpy as np

from eicvibe.diagnostics import amplitudes, closed_orbit, tune, write_hdf5, write_sdds
from eicvibe.domain.lattice import mode_of, own_mode
from eicvibe.engines.contracts import Fidelity
from eicvibe.engines.remote import EngineHost

from .errors import ErrorSpec, MachineErrors
from .history import BpmHistory
from .ring import Beam, RingRun
from .route import RouteRun
from .transfer import delivered_at, ring_transfer, tracked_branches

MODE_HELP = (
    "an operating mode's settings, settings/<mode>.yaml, or design: the lattice's own; by default the mode "
    "its route is run with (routes.yaml)"
)


def _plain(data):
    """YAML's mappings and lists as plain dicts and lists."""
    if isinstance(data, dict):
        return {k: _plain(v) for k, v in data.items()}
    if isinstance(data, list):
        return [_plain(v) for v in data]
    return data


def _errors(path: Path | None, lattice, branches: list[str], registry) -> dict:
    """The run's ``errors`` and ``bpm`` arguments from an error spec file (YAML or JSON); none without."""
    if path is None:
        return {}
    from eicvibe.store.yamlio import read_yaml

    spec = ErrorSpec.model_validate(_plain(read_yaml(path)) or {})
    errors = MachineErrors(spec, lattice, list(dict.fromkeys(branches)), registry)
    print(
        f"errors from {path}: seed {spec.seed}, {len(errors.shifts) + len(errors.factors)} drawn, "
        f"{len(errors.supplies)} supplies fluctuating",
        flush=True,
    )
    return {"errors": errors, "bpm": spec.bpm_model()}


def _settings(lattice, branches: list[str], items: list[str]) -> dict[tuple[str, str], float]:
    values = {}
    for item in items:
        target, _, value = item.partition("=")
        name, _, parameter = target.partition(":")
        if not value or not parameter:
            raise SystemExit(f"--set wants OCCURRENCE:Group.parameter=value, not {item!r}")
        for branch in branches:
            try:
                values[(lattice.placement(name, branch=branch).id, parameter)] = float(value)
                break
            except KeyError:
                continue
        else:
            raise SystemExit(f"--set: no {name} in {', '.join(branches)}")
    return values


def _values(
    args: argparse.Namespace, lattice, branches: list[str], own: str | None
) -> dict[tuple[str, str], float]:
    """The settings a run starts with: an operating mode's (settings/<mode>.yaml: --mode's, or by default
    its route's ``own``), then each --set."""
    from eicvibe.store import is_machine, mode_values

    values, mode = {}, mode_of(args.mode, own)
    if mode is not None:
        if not is_machine(args.machine):
            raise SystemExit(f"mode {mode} needs a machine folder, whose settings/ holds the modes")
        try:
            values = mode_values(args.machine, mode, lattice, branches)
        except ValueError as error:
            raise SystemExit(str(error)) from None
        print(f"operating mode {mode}" + ("" if args.mode else ", the route's"), flush=True)
    return values | _settings(lattice, branches, args.set)


def _beams(path: Path) -> dict:
    """The beams a machine folder delivers at branch starts (none for a lattice file)."""
    from eicvibe.store import is_machine, read_beams

    return read_beams(path) if is_machine(path) else {}


def _ramp(path: Path, branch: str):
    """The ramp profile a machine folder gives a ring (None for a lattice file, or a ring without)."""
    from eicvibe.store import is_machine, read_ramps

    ramps = read_ramps(path) if is_machine(path) else {}
    return next((r for r in ramps.values() if r.branch == branch), None)


def _pulsed(path: Path, lattice, branch: str, routes: list) -> dict:
    """The run's ``pulses``, ``route`` and ``delivered`` arguments: a machine folder's for a ring whose
    kickers it pulses (none for a lattice file, or a ring without)."""
    from eicvibe.store import is_machine, read_pulses

    pulses = read_pulses(path) if is_machine(path) else {}
    mine = next((p for p in pulses.values() if p.branch == lattice.branch(branch).name), None)
    try:
        return ring_transfer(lattice, branch, mine, {r.name: r for r in routes}, _beams(path))
    except ValueError as error:
        raise SystemExit(f"{error}; --no-pulses runs {branch} without them") from None


def _load(path: Path):
    """A machine folder's, or a lattice file's, lattice, registry and routes.

    A lattice file ``<stem>_lattice.json`` takes the ``<stem>_registry.json`` and ``<stem>_routes.yaml``
    beside it, when they are there.
    """
    from eicvibe.domain.lattice import Lattice
    from eicvibe.domain.machine import MachineRegistry
    from eicvibe.store import is_machine, load_machine
    from eicvibe.store.machine import read_routes_file

    if is_machine(path):
        machine = load_machine(path)
        return machine.lattice, machine.registry, list(machine.routes)
    if not path.is_file():
        raise SystemExit(f"{path} is neither a machine folder nor a lattice file")
    lattice = Lattice.from_json(path.read_text())
    stem = path.name.removesuffix("_lattice.json")
    registry_file = path.with_name(f"{stem}_registry.json")
    registry = (
        MachineRegistry.model_validate_json(registry_file.read_text()) if registry_file.is_file() else None
    )
    return lattice, registry, list(read_routes_file(path.with_name(f"{stem}_routes.yaml"), lattice))


def _say_delivered(beam) -> None:
    if beam is not None:
        print(
            f"shooting the beam delivered at {beam.branch} ({len(beam.particles)} particles, "
            f"{beam.charge * 1e9:.3g} nC)",
            flush=True,
        )


def _host(command: str | None) -> EngineHost | None:
    """An engine host from its command (ADR 0015): the engine runs where the command starts it."""
    return EngineHost(command.split()[0], command) if command else None


def ring(args: argparse.Namespace) -> None:
    lattice, registry, routes = _load(args.machine)
    pulsed = _pulsed(args.machine, lattice, args.branch, routes) if args.pulses else {}
    branches = tracked_branches(lattice, args.branch, pulsed.get("route"))
    run = RingRun(
        lattice,
        args.branch,
        args.out,
        engine=args.engine,
        fidelity=Fidelity(args.fidelity),
        beam=Beam(particles=args.particles),
        chunk=args.chunk,
        ramp_turns=args.ramp_turns,
        buffer_turns=args.buffer,
        slow_period=args.slow,
        values=_values(
            args,
            lattice,
            branches,
            pulsed["route"].mode if pulsed.get("route") else own_mode(lattice, routes, [args.branch]),
        ),
        registry=registry,
        turns=args.turns,
        ramp=_ramp(args.machine, args.branch) if args.ramp_at is not None else None,
        host=_host(args.host),
        **pulsed,
        **_errors(args.errors, lattice, branches, registry),
    )
    if pulsed and pulsed["pulses"].injection is not None:
        way = ", ".join(pulsed["route"].branches)
        print(f"injecting along the route {pulsed['route'].name} ({way}), on its pulses", flush=True)
        _say_delivered(pulsed["delivered"])
    if args.ramp_at is not None and run.ramp_profile is None:
        raise SystemExit(f"{args.machine} has no ramp profile for {args.branch} (ramps/)")
    stopping = False

    def interrupt(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, interrupt)
    print(f"starting {args.branch} with {run.engine} in {args.out} ...", flush=True)
    kicking = bool(args.kick_x or args.kick_y)
    if kicking:
        run.kick(args.kick_x, args.kick_y)  # queued: it comes before the first turn
    run.start()
    matched = run.history.info.beam["matched"]
    print(f"bunch matched to {matched['to']}: {_matched_text(matched)}", flush=True)
    for warning in run.warnings:
        print(f"warning: {warning}", flush=True)
    started, shown = time.monotonic(), 0
    next_kick = args.kick_every if kicking and args.kick_every else None
    ramp_at = args.ramp_at
    try:
        while not stopping and not run.done:
            if run.error is not None:
                raise SystemExit(f"the run stopped: {run.error}")
            if next_kick is not None and run.turn >= next_kick:
                run.kick(args.kick_x, args.kick_y)
                next_kick += args.kick_every
            if ramp_at is not None and run.turn >= ramp_at:
                run.ramp()
                ramp_at = None
            if run.turn != shown:
                shown = run.turn
                rate = shown / max(time.monotonic() - started, 1e-9)
                cycle = run.cycle
                where = f"  {cycle['state']} {cycle['energy'] / 1e9:.4f} GeV" if cycle else ""
                print(f"turn {shown:>10}  ({rate:,.0f} turns/s){where}", flush=True)
            time.sleep(0.2)
    finally:
        run.stop()
    print(f"stopped at turn {run.turn}; read it with: eicvibe-virtual show {args.out}")


def route(args: argparse.Namespace) -> None:
    from eicvibe.domain.lattice import route_through

    lattice, registry, routes = _load(args.machine)
    if args.through:
        through = args.through.split(",")
        chosen = route_through(
            lattice, args.route or "route", through, mode=own_mode(lattice, routes, through)
        )
    else:
        named = {r.name: r for r in routes}
        if args.route not in named:
            known = ", ".join(named) or "none; give --through BRANCH,BRANCH,..."
            raise SystemExit(f"no route {args.route!r} in {args.machine} (routes: {known})")
        chosen = named[args.route]
    delivered = delivered_at(lattice, chosen, _beams(args.machine))
    _say_delivered(delivered)
    run = RouteRun(
        lattice,
        chosen,
        args.out,
        engine=args.engine,
        fidelity=Fidelity(args.fidelity),
        beam=Beam(particles=args.particles),
        rate=args.rate,
        values=_values(args, lattice, [s.branch for s in chosen.segments], chosen.mode),
        registry=registry,
        shots=args.shots,
        delivered=delivered,
        host=_host(args.host),
        **_errors(args.errors, lattice, [s.branch for s in chosen.segments], registry),
    )
    stopping = False

    def interrupt(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, interrupt)
    print(f"starting route {chosen.name} ({', '.join(chosen.branches)}) in {args.out} ...", flush=True)
    run.start()
    matched = run.history.info.beam["matched"]
    print(f"bunch matched to {matched['to']}: {_matched_text(matched)}", flush=True)
    shown = 0
    try:
        while not stopping and not run.done:
            if run.error is not None:
                raise SystemExit(f"the run stopped: {run.error}")
            if run.shot != shown:
                shown = run.shot
                print(f"shot {shown:>8}", flush=True)
            time.sleep(0.2)
    finally:
        run.stop()
    print(f"stopped at shot {run.shot}; read it with: eicvibe-virtual show {args.out}")


def task(args: argparse.Namespace) -> None:
    """Run a commissioning task (ADR 0021), or list them."""
    from eicvibe.store.tasks import read_task, task_names

    from .tasks import run_task

    if args.name is None:
        for name in task_names(args.machine):
            found = read_task(args.machine, name)
            print(f"{name}: {found.kind}" + (f", {found.description}" if found.description else ""))
        return
    started = time.monotonic()
    done = run_task(args.machine, args.name, args.runs)
    history = done.history
    first, end = history.span()
    took = time.monotonic() - started
    print(f"{args.name}: {end} {history.info.unit}s in {took:.0f} s; its run: {done.directory}")
    for event in history.events():
        if event["kind"] in ("inject", "extract", "ramp", "flattop", "loss", "error"):
            detail = {
                k: v for k, v in event.items() if k in ("particles", "left", "remaining", "energy", "into")
            }
            print(f"  turn {event['turn']}: {event['kind']} {detail}")
    for path in done.exports:
        print(f"  wrote {path}")
    for branch, beam in done.outputs.items():
        print(f"  hands on {len(beam.particles)} particles ({beam.charge * 1e9:.3g} nC) to {branch}")


def show(args: argparse.Namespace) -> None:
    history = BpmHistory.open(args.run)
    info = history.info
    first, end = history.span()
    print(
        f"run {info.id}: {info.lattice}/{info.branch}, {info.engine} ({info.fidelity}), "
        f"started {info.start:%Y-%m-%d %H:%M:%S} UTC"
    )
    unit = info.unit
    if info.kind == "route":
        print(f"{len(info.bpms)} BPMs; shots {first} to {end} kept; {1 / info.revolution_period:.4g} shots/s")
    else:
        kept = (
            f"the buffer holds turns {first} to {end}"
            if info.buffer_turns
            else f"turns {first} to {end} kept"
        )
        print(f"{len(info.bpms)} BPMs; {kept}; revolution {info.revolution_period * 1e6:.4f} us")
        slow = history.orbit()
        if len(slow.turn):
            every = f"every {info.slow_period:g} s" if info.slow_period else "one per chunk"
            print(f"slow orbit: {len(slow.turn)} samples, {every}")
        for capture in history.captures():
            partial = ", partial" if capture.get("partial") else ""
            print(
                f"capture {capture['id']}: {capture['kind']} at turn {capture['trigger']}, "
                f"turns {capture['first']} to {capture['first'] + capture['turns']}{partial}"
            )
    if matched := info.beam.get("matched"):
        print(f"bunch matched to {matched['to']}: {_matched_text(matched)}")
    for event in history.events():
        detail = {k: v for k, v in event.items() if k not in ("turn", "kind", "wall")}
        print(f"  {unit} {event['turn']:>10}  {event['kind']}  {detail if detail else ''}")
    if end == first:
        return
    tbt = history.turn_by_turn(turns=args.turns)
    if info.kind == "route":
        x, y = tbt.x.position, tbt.y.position
        print(f"latest {tbt.turns} shots from shot {tbt.first_turn}:")
        print(
            f"  trajectory rms x {np.nanstd(np.nanmean(x, 1)):.4f} mm  y {np.nanstd(np.nanmean(y, 1)):.4f} mm"
        )
        print(
            f"  shot-to-shot jitter x {np.nanmedian(np.nanstd(x, 1)):.4f} mm  "
            f"y {np.nanmedian(np.nanstd(y, 1)):.4f} mm"
        )
        print(f"  readings with no beam {np.isnan(x).mean():.1%}")
        return
    x, y = closed_orbit(tbt)
    print(f"latest {tbt.turns} turns from turn {tbt.first_turn}:")
    print(f"  tunes x {tune(tbt, 'x'):.5f}  y {tune(tbt, 'y'):.5f}")
    print(f"  orbit rms x {np.nanstd(x):.4f} mm  y {np.nanstd(y):.4f} mm")
    print(
        f"  oscillation amplitude x {np.nanmedian(amplitudes(tbt.x)):.4f} mm  "
        f"y {np.nanmedian(amplitudes(tbt.y)):.4f} mm"
    )


def _matched_text(m: dict) -> str:
    def g(v: float, digits: int = 4) -> str:
        return f"{v + 0.0:.{digits}g}" if abs(v) > 1e-12 else "0"  # no "-0"

    parts = [
        f"beta {g(m['beta_x'], 5)}, {g(m['beta_y'], 5)} m",
        f"alpha {g(m['alpha_x'])}, {g(m['alpha_y'])}",
        f"eta_x {g(m['eta_x'])} m",
    ]
    if m.get("x") or m.get("px") or m.get("y") or m.get("py"):
        parts.append(f"orbit x {m['x'] * 1e3:.4g} mm, px {m['px'] * 1e3:.4g} mrad, y {m['y'] * 1e3:.4g} mm")
    if "synchrotron_tune" in m:
        parts.append(f"Qs {m['synchrotron_tune']:.5f}, sigma_zeta {m['sigma_zeta'] * 1e3:.4g} mm")
    return "; ".join(parts)


def export(args: argparse.Namespace) -> None:
    history = BpmHistory.open(args.run)
    tbt = history.capture(args.capture) if args.capture else history.turn_by_turn(args.start, args.turns)
    form = args.format or ("sdds" if args.output.suffix == ".sdds" else "hdf5")
    (write_sdds if form == "sdds" else write_hdf5)(tbt, args.output)
    print(
        f"wrote turns {tbt.first_turn} to {tbt.first_turn + tbt.turns} "
        f"of {len(tbt.x.bpms)} BPMs to {args.output} ({form.upper()})"
    )


_HOST = (
    "run the engine elsewhere: the command that starts its server there, "
    "e.g. 'ssh aphpc /path/.venv/bin/eicvibe-engine serve --xsuite-context cuda:1' (ADR 0015)"
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="eicvibe-virtual", description="Virtual rings and routes and their BPM data."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    r = commands.add_parser("ring", help="track a ring turn after turn, recording its BPMs")
    r.add_argument("machine", type=Path, help="machine folder or lattice file")
    r.add_argument("--branch", required=True)
    r.add_argument("--out", type=Path, required=True, help="the run's folder (new)")
    r.add_argument("--engine", choices=["xsuite", "trackpad"], default=None)
    r.add_argument("--host", default=None, help=_HOST)
    r.add_argument("--fidelity", choices=["fast", "standard", "precise"], default="standard")
    r.add_argument("--particles", type=int, default=100)
    r.add_argument(
        "--chunk", type=int, default=1024, help="most turns an engine call tracks (each is sized to ~0.25 s)"
    )
    r.add_argument(
        "--ramp-turns",
        type=int,
        default=1024,
        help="turns a setting change ramps over (half cosine); 0 steps",
    )
    r.add_argument(
        "--buffer", type=int, default=4096, help="turns the BPMs' buffer keeps (and a capture holds)"
    )
    r.add_argument("--slow", type=float, default=1.0, help="the slow orbit's sample, s of wall clock")
    r.add_argument(
        "--turns", type=int, default=None, help="stop after this many turns; default: until Ctrl-C"
    )
    r.add_argument("--kick-x", type=float, default=0.0, help="kick at the start, rad")
    r.add_argument("--kick-y", type=float, default=0.0)
    r.add_argument("--kick-every", type=int, default=0, help="repeat the kick every N turns")
    r.add_argument(
        "--ramp-at",
        type=int,
        default=None,
        help="ramp the ring at this turn, as the machine folder's ramp profile says (ramps/; Xsuite)",
    )
    r.add_argument(
        "--no-pulses",
        dest="pulses",
        action="store_false",
        help="leave the ring's pulsed kickers (the machine folder's pulses/) out: a bunch matched to the "
        "ring instead of one injected down the lines before it",
    )
    r.add_argument("--mode", default=None, help=MODE_HELP)
    r.add_argument("--set", action="append", default=[], help="OCCURRENCE:Group.parameter=value")
    r.add_argument(
        "--errors", type=Path, default=None, help="the machine's errors: an ErrorSpec, YAML or JSON"
    )
    r.set_defaults(handler=ring)
    o = commands.add_parser("route", help="send shots along a route, recording its BPMs")
    o.add_argument("machine", type=Path, help="machine folder or lattice file")
    o.add_argument("--route", default=None, help="a route of the machine's routes.yaml")
    o.add_argument("--through", default=None, help="or the branches it passes, in beam order: ltr,rcs")
    o.add_argument("--out", type=Path, required=True, help="the run's folder (new)")
    o.add_argument("--engine", choices=["xsuite", "trackpad"], default=None)
    o.add_argument("--host", default=None, help=_HOST)
    o.add_argument("--fidelity", choices=["fast", "standard", "precise"], default="standard")
    o.add_argument("--particles", type=int, default=100)
    o.add_argument("--rate", type=float, default=2.0, help="shots per second, at most")
    o.add_argument(
        "--shots", type=int, default=None, help="stop after this many shots; default: until Ctrl-C"
    )
    o.add_argument("--mode", default=None, help=MODE_HELP)
    o.add_argument("--set", action="append", default=[], help="OCCURRENCE:Group.parameter=value")
    o.add_argument(
        "--errors", type=Path, default=None, help="the machine's errors: an ErrorSpec, YAML or JSON"
    )
    o.set_defaults(handler=route)
    s = commands.add_parser("show", help="what a run has recorded")
    s.add_argument("run", type=Path)
    s.add_argument("--turns", type=int, default=1024)
    s.set_defaults(handler=show)
    e = commands.add_parser("export", help="turns of a run as a file: HDF5, or SDDS")
    e.add_argument("run", type=Path)
    e.add_argument("output", type=Path)
    e.add_argument("--start", type=int, default=None, help="first turn; default: the latest turns")
    e.add_argument("--turns", type=int, default=1024)
    e.add_argument("--capture", default=None, help="a capture's id (eicvibe-virtual show lists them)")
    e.add_argument(
        "--format", choices=("hdf5", "sdds"), default=None, help="default: SDDS for a .sdds file, else HDF5"
    )
    e.set_defaults(handler=export)
    t = commands.add_parser("task", help="run a commissioning task of a machine folder (tasks/<name>.yaml)")
    t.add_argument("machine", type=Path, help="the machine folder")
    t.add_argument("name", nargs="?", default=None, help="the task; none: list the folder's tasks")
    t.add_argument(
        "--runs", type=Path, default=Path("runs"), help="where its run's folder goes: RUNS/NAME/TIME"
    )
    t.set_defaults(handler=task)
    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
