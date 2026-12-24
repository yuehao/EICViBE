"""Engineering tools, asked for the numbers a machine folder has from them (ADR 0024).

A source of a machine folder may be a tool: a field code, a script over a parts database. The folder says
which tool and what to give it (``tool`` and ``inputs`` in sources.yaml); **what is run is this computer's
to say**, in its tools file (``$EICVIBE_TOOLS``, else ``~/.config/eicvibe/tools.yaml``), so that opening
someone's machine folder never runs a program they chose::

    tools:
      dipole-field: {command: [/opt/fields/bin/python, /opt/fields/dipole.py], timeout: 600}

The command, run without a shell in an empty scratch folder, gets one JSON object on its standard input
and writes one to its standard output; what it writes to its standard error is shown if it fails::

    {"format": "eicvibe-tool 1", "source": "ltr-dipole-model", "inputs": {...}, "records": ["dip02"]}
    {"format": "eicvibe-tool 1", "revision": "v3",
     "records": {"dip02": {"transfer": {"kind": "table", "currents": [0, 475], "fields": [0, 0.93],
                                        "field_unit": "T"},
                           "limits": [0, 450]}}}

``records`` are the ones the folder refers to ("" for the source as a whole); each may give a transfer
function (a polynomial or a table) and limits. The answer is compared with the folder and never written
into it: a person takes a number over, as they would from a report.
"""

import json
import os
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, ValidationError

from eicvibe.domain.machine import split_ref
from eicvibe.domain.machine.power import Approximation, transfer_field

from .sources import uses
from .yamlio import FileError, read_yaml

if TYPE_CHECKING:
    from .machine import Machine

FORMAT = "eicvibe-tool 1"
#: The tools file's place, unless it is ``~/.config/eicvibe/tools.yaml``.
TOOLS_FILE = "EICVIBE_TOOLS"
#: Numbers this close are the same.
SAME = 1e-3


class ToolError(ValueError):
    """A tool that is not there, failed, or did not answer as it should."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Tool(_Model):
    command: tuple[str, ...] = Field(min_length=1, description="The program and its arguments; no shell")
    timeout: PositiveFloat = Field(600.0, description="s")


class _Tools(_Model):
    tools: dict[str, Tool] = Field(default_factory=dict)


class Record(_Model):
    transfer: Approximation | None = None
    limits: tuple[float, float] | None = None


class Answer(_Model):
    format: Literal["eicvibe-tool 1"]
    revision: str | None = None
    records: dict[str, Record]


def tools_file() -> Path:
    return Path(os.environ.get(TOOLS_FILE) or "~/.config/eicvibe/tools.yaml").expanduser()


def known_tools() -> Mapping[str, Tool]:
    """The tools this computer has; none without a tools file."""
    path = tools_file()
    if not path.is_file():
        return {}
    try:
        return _Tools.model_validate(read_yaml(path) or {}).tools
    except ValidationError as error:
        raise FileError(path, str(error)) from None


def ask(machine: Machine, name: str) -> Answer:
    """What the tool of the machine's source ``name`` says now about the records the folder has from it."""
    source = machine.sources.sources.get(name)
    if source is None:
        raise ToolError(f"no source {name!r} in {machine.folder}")
    if source.tool is None:
        raise ToolError(f"source {name} is no tool's: {source.title}")
    tool = known_tools().get(source.tool)
    if tool is None:
        raise ToolError(f"this computer has no tool {source.tool!r}: name its command in {tools_file()}")
    found = (split_ref(use.ref) for use in uses(machine) if use.what != "components")
    records = sorted({record or "" for of, record in found if of == name})
    if not records:
        raise ToolError(f"no transfer function or limit of the folder is from {name}")
    question = {"format": FORMAT, "source": name, "inputs": source.inputs, "records": records}
    answer = _run(source.tool, tool, question)
    if missing := [r for r in records if r not in answer.records]:
        raise ToolError(f"tool {source.tool} did not answer for {', '.join(missing) or 'the source'}")
    return answer


def _run(name: str, tool: Tool, question: Mapping[str, Any]) -> Answer:
    try:
        asked = json.dumps(question)
    except TypeError as error:
        raise ToolError(f"the inputs of tool {name} are not plain values: {error}") from None
    with tempfile.TemporaryDirectory(prefix="eicvibe-tool-") as scratch:
        try:
            done = subprocess.run(
                tool.command, input=asked, capture_output=True, text=True, timeout=tool.timeout, cwd=scratch
            )
        except subprocess.TimeoutExpired:
            raise ToolError(f"tool {name} did not answer within {tool.timeout:g} s") from None
        except OSError as error:
            raise ToolError(f"tool {name} did not start: {error}") from None
    if done.returncode:
        said = done.stderr.strip().splitlines()[-5:]
        raise ToolError(f"tool {name} failed ({done.returncode}): " + "\n".join(said or ["it said nothing"]))
    try:
        return Answer.model_validate_json(done.stdout)
    except ValidationError as error:
        raise ToolError(f"tool {name} did not answer in the format {FORMAT}: {error}") from None


def compared(machine: Machine, name: str, answer: Answer) -> list[str]:
    """A tool's numbers beside the folder's: each transfer function by its field at the most current its
    supplies give, and each limit."""
    revision = f", revision {answer.revision}" if answer.revision else ""
    lines = [f"{name}{revision}:"]
    tops: dict[tuple[str, Any], float] = {}
    limits: dict[tuple[str, tuple[float, float]], list[str]] = {}
    for supply in machine.description.supplies:
        for circuit in supply.circuits:
            for magnet in circuit.magnets:
                if magnet.transfer.origin and split_ref(magnet.transfer.origin)[0] == name:
                    key = magnet.transfer.origin, magnet.transfer
                    tops[key] = max(tops.get(key, 0.0), *map(abs, circuit.limits))
            if circuit.limits_from and split_ref(circuit.limits_from)[0] == name:
                limits.setdefault((circuit.limits_from, circuit.limits), []).append(supply.key)
    for (ref, here), top in tops.items():
        theirs = answer.records[split_ref(ref)[1] or ""].transfer
        if theirs is None:
            lines.append(f"  {ref}: the tool gives no transfer function")
            continue
        if (theirs.field_unit, theirs.integrated) != (here.field_unit, here.integrated):
            lines.append(f"  {ref}: in {theirs.field_unit}, where the folder's is in {here.field_unit}")
            continue
        if theirs.kind == "table":
            top = min(top, theirs.currents[-1])
        ours, its = transfer_field(here, top), transfer_field(theirs, top)
        said = _difference(ours, its)
        lines.append(f"  {ref}: {ours:.5g} {here.field_unit} at {top:g} A here, {its:.5g} by the tool{said}")
    for (ref, here), supplies in limits.items():
        theirs = answer.records[split_ref(ref)[1] or ""].limits
        who = supplies[0] + (f" and {len(supplies) - 1} more" if len(supplies) > 1 else "")
        if theirs is None:
            lines.append(f"  {ref}: the tool gives no limits ({who})")
            continue
        same = all(abs(a - b) <= SAME * max(map(abs, here)) for a, b in zip(here, theirs, strict=True))
        lines.append(
            f"  {ref}: limits {here[0]:g} to {here[1]:g} here ({who}), "
            + ("the same by the tool" if same else f"{theirs[0]:g} to {theirs[1]:g} by the tool")
        )
    lines.append("nothing was written")
    return lines


def _difference(ours: float, theirs: float) -> str:
    if abs(ours - theirs) <= SAME * abs(theirs):
        return " (the same)"
    return f" ({(theirs - ours) / ours:+.2%})" if ours else ""
