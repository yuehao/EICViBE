"""A ring's pulsed kickers: the programs that inject a beam into it and extract it (ADR 0019).

::

    pulses/<name>.yaml   the ring (branch), the route its beam comes in and goes out by, the pulses'
                         shape, length and jitter, and the kicks of its injection and extraction
                         programs, with their source

People edit it; ``eicvibe pulses FOLDER --solve`` finds its kicks' peaks to their programs' aims.
"""

from pathlib import Path

from eicvibe.domain.machine.pulses import PROGRAMS, RingPulses

from .yamlio import FileError, block, comment, flow, mapping, read_yaml, write_yaml

PULSES_DIR = "pulses"

_HEADER = """\
The pulsed kickers of ring {branch} (ADR 0019): the bumps that take the beam in and out by route
{route}. Each pulse is a {shape} {width_ns:g} ns long, from zero to zero. A kick's peak (the setting it
sets, Kn0L in rad) comes as the bunch passes its kicker, on the passage nearest the bunch's at the
septum, or `turn` passages before (-) or after it, `delay` s late. jitter: each pulse's peak, rms and
relative, pulse to pulse. The injected beam comes down the route's branches before the ring; the
extracted beam goes into the branch after it. aim: what `eicvibe pulses --solve` finds the peaks for,
by tracking: an injection bump closed after its kickers with the stored orbit `separation` m inside the
injected beam where it lands, or the extracted bunch's centre onto the line's axis; `vary` names the
kickers it finds (all by default)."""


def write_pulses(folder: Path, pulses: RingPulses, notes: dict[str, str] | None = None) -> Path:
    """Write a ring's pulses into a machine folder; ``notes`` comment kicks by kicker name (a design's
    value beside the computed one). Returns the file written."""
    items = [
        ("branch", pulses.branch),
        ("route", pulses.route),
        ("shape", pulses.shape.value),
        ("width", pulses.width),
        ("jitter", pulses.jitter),
    ]
    for which in PROGRAMS:
        program = getattr(pulses, which)
        if program is None:
            continue
        kicks = []
        for kick in program.kicks:
            entry = {"kicker": kick.kicker, "parameter": kick.parameter, "peak": kick.peak}
            entry |= {"turn": kick.turn} if kick.turn else {}
            entry |= {"delay": kick.delay} if kick.delay else {}
            kicks.append(flow(entry))
        body = mapping([("description", program.description)] if program.description else [])
        if program.aim is not None:
            aim = program.aim.model_dump(exclude_defaults=True)
            body["aim"] = flow({k: list(v) if isinstance(v, tuple) else v for k, v in aim.items()})
        body["kicks"] = block(kicks)
        items.append((which, body))
    if pulses.source:
        items.append(("source", mapping(pulses.source.items())))
    data = mapping(items)
    for which, note in (notes or {}).items():
        if which in data:
            comment(data, which, note)
    header = _HEADER.format(
        branch=pulses.branch, route=pulses.route, shape=pulses.shape.value, width_ns=pulses.width * 1e9
    )
    return write_yaml(Path(folder) / PULSES_DIR / f"{pulses.name}.yaml", data, header)


def read_pulses(folder: Path) -> dict[str, RingPulses]:
    """The rings' pulses in a machine folder, by name (the file's stem); none without a pulses folder."""
    directory = Path(folder) / PULSES_DIR
    out = {}
    for path in sorted(directory.glob("*.yaml")) if directory.is_dir() else ():
        data = read_yaml(path)
        if not isinstance(data, dict):
            raise FileError(path, "not a ring's pulses: it needs branch, route, width and kicks")
        try:
            out[path.stem] = RingPulses.model_validate(
                {"name": path.stem}
                | {k: v for k, v in data.items() if k not in PROGRAMS and k != "source"}
                | {w: _program(data[w]) for w in PROGRAMS if data.get(w) is not None}
                | {"source": dict(data.get("source") or {})}
            )
        except (ValueError, TypeError) as error:
            raise FileError(path, f"not a ring's pulses: {error}") from None
    return out


def _program(data) -> dict:
    if not isinstance(data, dict):
        raise ValueError("a program is {kicks: [...]} with an optional description and aim")
    program = {
        "description": data.get("description") or "",
        "kicks": [dict(k) for k in data.get("kicks") or ()],
    }
    if data.get("aim") is not None:
        program["aim"] = {k: list(v) if isinstance(v, list) else v for k, v in dict(data["aim"]).items()}
    return program
