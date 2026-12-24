"""Differences between two lattice revisions, matched by stable id.

Because entities are matched by id, a rename is one ``name`` change, and an
insertion is one added occurrence rather than a shift of everything after
it. Indices and s positions are derived and are not compared.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import Any

from .elements import ElementDefinition
from .ids import derived_id
from .parameters import GROUP_TYPES, TrackingP


class ChangeKind(StrEnum):
    ADDED = "added"
    REMOVED = "removed"
    MODIFIED = "modified"


@dataclass(frozen=True, slots=True)
class Change:
    """One difference. ``field`` is a dotted path such as ``MagneticMultipoleP.Kn1``."""

    kind: ChangeKind
    entity: str
    """``lattice``, ``element``, ``branch``, ``occurrence`` or ``shared_component``."""
    id: str
    field: str
    old: Any
    new: Any

    def __str__(self) -> str:
        target = f"{self.entity} {self.id}" if self.id else self.entity
        if self.kind is ChangeKind.MODIFIED:
            return f"{target}: {self.field} {self.old!r} -> {self.new!r}"
        return f"{target} {self.kind.value}: {self.old if self.kind is ChangeKind.REMOVED else self.new}"


def diff(old, new) -> tuple[Change, ...]:
    """Changes that turn lattice ``old`` into lattice ``new``."""
    changes: list[Change] = []
    changes += _compare("lattice", {"": _lattice_fields(old)}, {"": _lattice_fields(new)}, {}, {})

    changes += _compare(
        "element",
        {e.id: _element_fields(e) for e in old.elements},
        {e.id: _element_fields(e) for e in new.elements},
        {e.id: e.name for e in old.elements},
        {e.id: e.name for e in new.elements},
    )

    changes += _compare(
        "branch",
        {b.id: {"name": b.name, "kind": b.kind} for b in old.branches},
        {b.id: {"name": b.name, "kind": b.kind} for b in new.branches},
        {b.id: b.name for b in old.branches},
        {b.id: b.name for b in new.branches},
    )
    changes += _order_changes(old, new)

    old_occ = {o.id: (b, o) for b in old.branches for o in b.occurrences}
    new_occ = {o.id: (b, o) for b in new.branches for o in b.occurrences}
    changes += _compare(
        "occurrence",
        {i: _occurrence_fields(b, o) for i, (b, o) in old_occ.items()},
        {i: _occurrence_fields(b, o) for i, (b, o) in new_occ.items()},
        {i: f"{b.name}/{o.name}" for i, (b, o) in old_occ.items()},
        {i: f"{b.name}/{o.name}" for i, (b, o) in new_occ.items()},
    )

    changes += _compare(
        "shared_component",
        {c.id: _component_fields(c) for c in old.shared_components},
        {c.id: _component_fields(c) for c in new.shared_components},
        {c.id: c.name for c in old.shared_components},
        {c.id: c.name for c in new.shared_components},
    )
    return tuple(changes)


def _compare(
    entity: str,
    old: Mapping[str, dict[str, Any]],
    new: Mapping[str, dict[str, Any]],
    old_labels: Mapping[str, str],
    new_labels: Mapping[str, str],
) -> list[Change]:
    changes = [
        Change(ChangeKind.REMOVED, entity, i, "", old_labels.get(i), None)
        for i in sorted(old.keys() - new.keys())
    ]
    changes += [
        Change(ChangeKind.ADDED, entity, i, "", None, new_labels.get(i))
        for i in sorted(new.keys() - old.keys())
    ]
    for identifier in sorted(old.keys() & new.keys()):
        before, after = old[identifier], new[identifier]
        for key in sorted(before.keys() | after.keys()):
            a, b = _plain(before.get(key)), _plain(after.get(key))
            if a != b:
                changes.append(Change(ChangeKind.MODIFIED, entity, identifier, key, a, b))
    return changes


def _order_changes(old, new) -> list[Change]:
    """A ``branch.order`` change when occurrences present in both revisions are reordered."""
    changes = []
    new_branches = {b.id: b for b in new.branches}
    for branch in old.branches:
        other = new_branches.get(branch.id)
        if other is None:
            continue
        kept = {o.id for o in other.occurrences} & {o.id for o in branch.occurrences}
        before = [o.id for o in branch.occurrences if o.id in kept]
        after = [o.id for o in other.occurrences if o.id in kept]
        if before != after:
            changes.append(Change(ChangeKind.MODIFIED, "branch", branch.id, "order", before, after))
    return changes


def _lattice_fields(lattice) -> dict[str, Any]:
    return {"name": lattice.name, "root_branch": lattice.root_branch}


def _element_fields(e: ElementDefinition) -> dict[str, Any]:
    # Every group is flattened; an absent group contributes its defaults, so
    # adding a group of defaults is not a change.
    fields: dict[str, Any] = {"name": e.name, "kind": e.kind, "length": e.length, "tags": e.tags}
    for group_name, model in GROUP_TYPES.items():
        group = getattr(e, group_name)
        for name, info in model.model_fields.items():
            if group is not None:
                value = getattr(group, name)
            else:
                value = None if info.is_required() else info.default
            fields[f"{group_name}.{name}"] = value
        if isinstance(group, TrackingP):
            for program, table in group.programs().items():
                for name, value in table.items():
                    fields[f"{group_name}.{program}.{name}"] = value
    return fields


def _occurrence_fields(branch, occurrence) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "name": occurrence.name,
        "branch": branch.id,
        "element": occurrence.element,
        "tags": occurrence.tags,
    }
    for override in occurrence.overrides:
        fields[f"overrides.{override.group}.{override.parameter}"] = override.value
    if occurrence.fork is not None:
        for name, value in occurrence.fork.model_dump().items():
            fields[f"fork.{name}"] = value
    return fields


def _component_fields(component) -> dict[str, Any]:
    fields: dict[str, Any] = {"name": component.name}
    for traversal in component.traversals:
        fields[f"traversals.{traversal.role}"] = traversal.occurrence
    return fields


def _plain(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, tuple):
        return list(value)
    return value


def adopt_ids(new, old, renamed: Mapping[tuple[str, str], str] | None = None):
    """``new`` with the ids of ``old`` wherever an entity kept its name.

    A lattice imported again from changed design files gets fresh ids; with
    the ids of the revision it replaces, the elements, occurrences (by branch
    and name), branches and shared components that are still there keep their
    identity, so devices stay attached and :func:`diff` shows what changed.
    ``renamed`` maps occurrences that only changed name, ``(branch, new name)``
    to the old name: they keep their ids, and so do their elements, and the
    diff shows the new names. A name one occurrence gives up another may take
    (a line renumbered): the one that takes it is not the old one.
    """
    from .model import Lattice

    renamed = renamed or {}
    ids: dict[str, str] = {}
    old_branches = {b.name: b for b in old.branches}
    ids |= {e.id: old.element(e.name).id for e in new.elements if e.name in {x.name for x in old.elements}}
    for branch in new.branches:
        previous = old_branches.get(branch.name)
        if previous is None:
            continue
        ids[branch.id] = previous.id
        names = {o.name: o for o in previous.occurrences}
        given_up = {was for (at, _), was in renamed.items() if at == branch.name}
        for o in branch.occurrences:
            was = renamed.get((branch.name, o.name))
            match = names.get(was) if was else None if o.name in given_up else names.get(o.name)
            if match is None:
                continue
            ids[o.id] = match.id
            if was and o.element not in ids and match.element not in ids.values():
                ids[o.element] = match.element  # its element, renamed with it
    old_components = {c.name: c.id for c in old.shared_components}
    ids |= {c.id: old_components[c.name] for c in new.shared_components if c.name in old_components}
    # A new entity whose id the old revision used for something else (fresh ids that follow the
    # order entities were made in, after an insertion) gets another, or it would take that
    # entity's identity, and its devices with it.
    used = _ids_of(old) | set(ids.values())
    for entity in _ids_of(new) - ids.keys():
        if entity in used:
            prefix, n = entity.split("_", 1)[0], 0
            while (fresh := derived_id(prefix, entity, "renewed", str(n))) in used:
                n += 1
            ids[entity] = fresh
            used.add(fresh)
    return Lattice.from_dict(_replace_ids(new.to_dict(), ids))


def _ids_of(lattice) -> set[str]:
    """Ids of every element, branch, occurrence and shared component."""
    return (
        {e.id for e in lattice.elements}
        | {b.id for b in lattice.branches}
        | {o.id for b in lattice.branches for o in b.occurrences}
        | {c.id for c in lattice.shared_components}
    )


def _replace_ids(value: Any, ids: Mapping[str, str]) -> Any:
    if isinstance(value, dict):
        return {k: _replace_ids(v, ids) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace_ids(v, ids) for v in value]
    if isinstance(value, str):
        return ids.get(value, value)
    return value
