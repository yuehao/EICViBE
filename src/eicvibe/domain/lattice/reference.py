"""The design reference particle's energy along a branch (ADR 0023).

A branch starts with its ``BeginningEle``'s reference particle. Along a line, each RF cavity changes the
reference energy by what the reference particle gains there: ``RFP.dE_ref`` where the lattice gives it
(PALS), otherwise its own RF phase's gain, ``|q| V sin(phase + phi0)``:

- ``phi0`` is the ``zero_phase``'s (``ACCELERATING``: pi/2, the crest at phase 0; ``BELOW_TRANSITION``: 0;
  ``ABOVE_TRANSITION``: pi), the RF phase the reference particle sees when it arrives;
- ``V`` is the voltage, or the gradient times ``L_active`` (the element's length where not given).

A particle arriving after the reference sees the phase less ``omega`` times its delay, which the engines
track. A ring's reference is the same all round: its cavities make up for the radiation, or follow a ramp
profile turn by turn, and never move the reference within a turn.

The reference comes from the lattice's design values only. Changing a cavity's phase or voltage moves the
beam, not the reference: the magnets keep their fields, as in a real linac, and the beam arrives
downstream off its energy.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .conventions import SPECIES, SPEED_OF_LIGHT, Species
from .elements import ElementKind
from .model import Lattice

#: phi0 of each ``RFP.zero_phase``: the reference particle's energy gain is |q| V sin(phase + phi0).
ZERO_PHASE = {"BELOW_TRANSITION": 0.0, "ACCELERATING": math.pi / 2, "ABOVE_TRANSITION": math.pi}


def rf_voltage(rf: Mapping[str, Any], length: float) -> float:
    """A cavity's peak voltage, V: its ``voltage``, or its ``gradient`` times ``L_active`` (its length
    where not given)."""
    voltage = rf.get("voltage") or 0.0
    if not voltage and rf.get("gradient"):
        voltage = rf["gradient"] * (rf.get("L_active") or length)
    return voltage


def cavity_gain(rf: Mapping[str, Any], length: float, charge: int) -> float:
    """The design reference particle's energy gain through a cavity, eV: ``dE_ref`` where given, else
    ``|q| V sin(phase + phi0)``."""
    if rf.get("dE_ref") is not None:
        return float(rf["dE_ref"])
    zero = str(rf.get("zero_phase") or "ACCELERATING")
    if zero not in ZERO_PHASE:
        raise ValueError(f"RF zero_phase {zero!r}: one of {', '.join(ZERO_PHASE)}")
    phase = (rf.get("phase") or 0.0) + ZERO_PHASE[zero]
    return abs(charge) * rf_voltage(rf, length) * math.sin(phase)


@dataclass(frozen=True)
class BranchReference:
    """The design reference along a branch: its total energy (eV) before each occurrence and after it."""

    branch: str
    species: Species
    energies: tuple[float, ...]
    """The total energy at the branch's start, then after each occurrence: one more than occurrences."""
    index: Mapping[str, int]
    """Each occurrence's position."""
    lengths: tuple[float, ...] = ()
    """Each occurrence's length, m."""

    @property
    def accelerates(self) -> bool:
        """Whether the reference energy changes along the branch."""
        return any(e != self.energies[0] for e in self.energies)

    def energy_in(self, occurrence: str) -> float:
        return self.energies[self.index[occurrence]]

    def energy_out(self, occurrence: str) -> float:
        return self.energies[self.index[occurrence] + 1]

    def pc_in(self, occurrence: str) -> float:
        return self.pc(self.energy_in(occurrence))

    def pc_out(self, occurrence: str) -> float:
        return self.pc(self.energy_out(occurrence))

    @property
    def pc_start(self) -> float:
        return self.pc(self.energies[0])

    @property
    def pc_end(self) -> float:
        return self.pc(self.energies[-1])

    def pc(self, energy: float) -> float:
        """Momentum times c, eV, at a total energy."""
        mass = self.species.mass
        return math.sqrt((energy - mass) * (energy + mass))

    def beta(self, energy: float) -> float:
        return self.pc(energy) / energy

    def gains(self) -> dict[str, float]:
        """The occurrences that change the reference energy, and by how much (eV)."""
        return {
            o: self.energies[k + 1] - self.energies[k]
            for o, k in self.index.items()
            if self.energies[k + 1] != self.energies[k]
        }

    def delays(self) -> tuple[float, ...]:
        """How much earlier the reference particle reaches the exit of each occurrence (and, first, the
        branch's start: 0) than a particle that kept the starting reference's speed would, s: the sum of
        each occurrence's length over c times (1 / beta_start - 1 / beta there). A cavity gives its gain
        in its middle, as the engines' cavities kick there."""
        first = 1.0 / self.beta(self.energies[0])

        def slip(length: float, energy: float) -> float:
            return length * (first - 1.0 / self.beta(energy)) / SPEED_OF_LIGHT

        out = [0.0]
        for k, length in enumerate(self.lengths):
            before, after = self.energies[k], self.energies[k + 1]
            out.append(out[-1] + slip(0.5 * length, before) + slip(0.5 * length, after))
        return tuple(out)


_CACHE: dict[tuple[int, str], tuple[Lattice, BranchReference]] = {}


def branch_reference(lattice: Lattice, branch: str) -> BranchReference:
    """The design reference along ``branch`` (a name or id; see the module).

    Raises ValueError for a branch without a reference particle of a known species, a cavity that takes
    the reference below its rest energy, or a ring whose cavity gives a ``dE_ref``.
    """
    layout = lattice.layout(branch)
    key = (id(lattice), layout.id)
    cached = _CACHE.get(key)
    if cached is not None and cached[0] is lattice:
        return cached[1]
    name = layout.branch.name
    conditions = lattice.initial_conditions(layout.id)
    reference = conditions.reference if conditions else None
    if reference is None or reference.species_ref not in SPECIES:
        raise ValueError(f"branch {name!r} needs a reference particle of a known species")
    species = SPECIES[reference.species_ref]
    if reference.pc_ref is not None:
        energy = math.hypot(reference.pc_ref, species.mass)
    elif reference.E_tot_ref is not None:
        energy = reference.E_tot_ref
    else:
        raise ValueError(f"branch {name!r} needs a reference particle with pc_ref or E_tot_ref")
    energies, index, lengths = [energy], {}, []
    for k, placed in enumerate(layout.placements):
        index[placed.id] = k
        lengths.append(placed.length)
        rf = placed.element.RFP if placed.kind is ElementKind.RFCAVITY else None
        if rf is not None:
            if layout.periodic:
                if rf.dE_ref:
                    raise ValueError(
                        f"{name}/{placed.name}: a ring's reference is the same all round; its dE_ref "
                        f"({rf.dE_ref:.6g} eV) would change it every turn"
                    )
            else:
                energy += cavity_gain(rf.model_dump(), placed.length, species.charge)
                if energy <= species.mass:
                    raise ValueError(
                        f"{name}/{placed.name} takes the reference {species.name} below its rest energy"
                    )
        energies.append(energy)
    found = BranchReference(layout.id, species, tuple(energies), index, tuple(lengths))
    if len(_CACHE) > 64:
        _CACHE.clear()
    _CACHE[key] = (lattice, found)
    return found
