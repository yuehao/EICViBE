"""Machine folders: the lattice, devices, power supplies and settings as files people read and edit.

YAML for structured data, CSV for long tables; see :mod:`.machine` for the
layout and ADR 0005 for the reasons.
"""

from .beams import DeliveredBeam, read_beams, write_beam
from .edits import edited
from .lattice_files import name_ids
from .machine import (
    Machine,
    Setting,
    build_machine,
    check_machine,
    eic_names,
    is_machine,
    load_lattice,
    load_machine,
    mode_names,
    mode_values,
    read_settings,
    set_design,
    source_files,
    update_names,
    update_settings,
    write_machine,
    write_settings,
)
from .pulses import read_pulses, write_pulses
from .ramps import read_ramps, write_ramp
from .yamlio import FileError

__all__ = [
    "DeliveredBeam",
    "read_beams",
    "write_beam",
    "FileError",
    "Machine",
    "Setting",
    "build_machine",
    "check_machine",
    "edited",
    "eic_names",
    "is_machine",
    "load_lattice",
    "load_machine",
    "mode_names",
    "mode_values",
    "name_ids",
    "read_pulses",
    "read_ramps",
    "read_settings",
    "set_design",
    "source_files",
    "update_names",
    "update_settings",
    "write_machine",
    "write_pulses",
    "write_ramp",
    "write_settings",
]
