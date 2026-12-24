"""A machine's design matched as its recipe says (``match:`` in import.yaml, ADR 0020).

Each step varies quadrupoles' strengths together (:func:`eicvibe.engines.match.match_lines`) so that
stretches of the machine's routes end with their targets; later steps start from the earlier ones'
values. A stretch runs along one branch of a route, from where the route enters the branch (or just
after an occurrence) to where it leaves it (or an occurrence's exit). It starts with:

- the route's own optics, where the route starts;
- the periodic optics of a ring the route stores its beam in, where it leaves that ring, on the line's
  axis past its patches (an accumulator's beam leaves on the ring's optics, whatever came in);
- or another stretch's optics at a point (``start``).

It ends with another stretch's optics at a point (two paths that must meet with the same beam), with
the periodic optics of the ring its route enters next, where it lands (all of them, or those named),
or with given ones (``optics``: an interface that lines beyond it are matched to). Beta inside a
stretch with ``limit`` stays below the limit's factor times its design peak along its route (or its
floor). Where a stretch's target leaves out the dispersion, what is left of it is reported: the
dispersion and its slope against the ring's, and their invariant H.

A step may first change the lattice (``elements``: a change the steps before it did not see, such as a
drift lengthened); its stretches may then have to end with the optics they had before the change
(``unchanged``), so that what the steps before matched beyond them stays as it was. The changes stay:
the match's lattice is the one its values are for.
"""

import fnmatch
from collections.abc import Mapping
from dataclasses import dataclass

from eicvibe.domain.lattice import BranchKind, ElementKind, Lattice, Route, diff
from eicvibe.engines.match import SAME, At, Matched, Stretch
from eicvibe.store.recipe import Matching, MatchStep, MatchStretch

#: A periodic target's optics, all of them.
PERIODIC = ("beta_x", "alpha_x", "beta_y", "alpha_y", "eta_x", "etap_x")


@dataclass(frozen=True)
class DesignMatch:
    """The design matched: each step's match, and what is left where a target leaves out dispersion."""

    steps: dict[str, Matched]
    left: dict[str, tuple[float, float, float]]
    """By stretch: the dispersion it ends with less the ring's, its slope's (m, rad), and their H (m)."""
    lattice: Lattice | None = None
    """The lattice the values are for: the one matched, with the steps' changes (``elements``)."""
    changed: tuple[str, ...] = ()
    """The steps whose ``elements`` changed the lattice."""

    @property
    def values(self) -> dict[tuple[str, str], float]:
        """Every value found, the later steps last."""
        return {k: v for m in self.steps.values() for k, v in m.values.items()}

    @property
    def success(self) -> bool:
        return all(m.success for m in self.steps.values())


def match_design(
    lattice: Lattice,
    matching: Matching,
    routes: Mapping[str, Route],
    *,
    engine: str = "xsuite",
    fidelity: str = "standard",
) -> DesignMatch:
    """The design of ``lattice`` matched by ``matching``'s steps along ``routes`` (by name)."""
    from eicvibe.engines import engine as find_engine
    from eicvibe.engines import machine_optics
    from eicvibe.engines.contracts import Fidelity, Options
    from eicvibe.engines.match import match_lines

    model, options = find_engine(engine), Options(fidelity=Fidelity(fidelity))
    context = _Context(lattice, routes, model, options, machine_optics(model, lattice, options=options), {})
    steps: dict[str, Matched] = {}
    left: dict[str, tuple[float, float, float]] = {}
    values: dict[tuple[str, str], float] = {}
    changed: list[str] = []
    for step in matching.steps:
        branches = {s.name: s.branch for s in step.stretches}
        kept: dict[str, dict[str, float]] = {}
        if step.elements:
            kept = _ends_before(context, step, matching, branches, values)
            new = _changed(context.lattice, step)
            if diff(context.lattice, new):
                changed.append(step.name)
                whole = machine_optics(model, new, options=options)
                context = _Context(new, routes, model, options, whole, {})
        stretches = [context.stretch(s, matching, branches, kept) for s in step.stretches]
        keep_signs = matching.keep_signs if step.keep_signs is None else step.keep_signs
        found = match_lines(
            model, context.lattice, stretches, _vary(context.lattice, step, stretches), values=values,
            options=options, keep_signs=keep_signs, beta_limit=step.beta_limit,
        )  # fmt: skip
        steps[step.name] = found
        values = {**values, **found.values}
        for spec in step.stretches:
            target = spec.target
            if target is not None and target.periodic is not None and "eta_x" not in target.periodic:
                landing = context.landing(spec)
                after = found.stretches[spec.name].after
                left[spec.name] = _left(after, landing)
    return DesignMatch(steps, left, context.lattice, tuple(changed))


def _changed(lattice: Lattice, step: MatchStep) -> Lattice:
    """``lattice`` with a step's changes to its element definitions."""
    from eicvibe.domain.lattice import LatticeBuilder
    from eicvibe.importers.machine import correct

    builder = LatticeBuilder.from_lattice(lattice)
    correct(builder, lattice, step.elements, f"match: step {step.name}: elements")
    return builder.build()


def _ends_before(
    context: _Context, step: MatchStep, matching: Matching, branches: Mapping[str, str], values
) -> dict[str, dict[str, float]]:
    """The optics where each of a step's stretches with an ``unchanged`` target ends, before the step
    changes the lattice (with the values of the steps before), as targets: those it names."""
    from eicvibe.engines.match import match_lines

    if not any(s.target is not None and s.target.unchanged is not None for s in step.stretches):
        return {}
    plain = [s.model_copy(update={"target": None, "limit": False}) for s in step.stretches]
    stretches = [context.stretch(s, matching, branches) for s in plain]
    found = match_lines(context.model, context.lattice, stretches, [], values=values, options=context.options)
    return {
        s.name: {q: getattr(found.stretches[s.name].after, q) for q in s.target.unchanged}
        for s in step.stretches
        if s.target is not None and s.target.unchanged is not None
    }


@dataclass
class _Context:
    lattice: Lattice
    routes: Mapping[str, Route]
    model: object
    options: object
    whole: dict
    route_optics: dict

    def route(self, name: str) -> Route:
        if name not in self.routes:
            raise ValueError(f"match: no route {name!r}; the machine's are {', '.join(self.routes)}")
        return self.routes[name]

    def segment(self, spec: MatchStretch):
        """The route's segment the stretch lies in, and its index in the route."""
        route, branch = self.route(spec.route), self.lattice.layout(spec.branch).id
        ids = [p.id for p in self.lattice.layout(spec.branch).placements]
        found = []
        for k, segment in enumerate(route.segments):
            if segment.branch != branch:
                continue
            inside = ids[ids.index(segment.start) : ids.index(segment.end) + 1]
            names = {self.lattice.placement(o).name for o in inside}
            if all(n is None or n in names for n in (spec.after, spec.to)):
                found.append((k, segment))
        if len(found) != 1:
            raise ValueError(
                f"match: stretch {spec.name}: route {spec.route} passes {spec.branch} "
                f"{len(found)} times there; give `after` or `to` inside one pass"
            )
        return found[0]

    def ends(self, spec: MatchStretch) -> tuple[str, str]:
        _, segment = self.segment(spec)
        ids = [p.id for p in self.lattice.layout(spec.branch).placements]
        start, end = segment.start, segment.end
        if spec.after is not None:
            start = ids[ids.index(self.lattice.placement(spec.after, branch=spec.branch).id) + 1]
        if spec.to is not None:
            end = self.lattice.placement(spec.to, branch=spec.branch).id
        return start, end

    def stretch(
        self,
        spec: MatchStretch,
        matching: Matching,
        branches: Mapping[str, str],
        kept: Mapping[str, Mapping[str, float]] | None = None,
    ) -> Stretch:
        from eicvibe.engines.model import entry_orbit, route_start, shifted

        start, end = self.ends(spec)
        k, segment = self.segment(spec)
        route = self.route(spec.route)
        if spec.start is not None:
            initial = self.at(spec.start, branches)
        elif k == 0 and spec.after is None:
            initial, _ = route_start(self.model, self.lattice, route, options=self.options)
        elif k > 0 and route.segments[k - 1].branch in route.stored and spec.after is None:
            stored = route.segments[k - 1]
            leaving = _uncoupled(self.whole[stored.branch].at(stored.end))
            initial = shifted(leaving, entry_orbit(self.lattice, segment.branch, segment.start))
        else:
            raise ValueError(
                f"match: stretch {spec.name} needs a `start`: it does not start its route or leave a "
                "stored ring"
            )
        targets = None
        if spec.target is not None and spec.target.stretch is not None:
            targets = self.at(spec.target, branches)
        elif spec.target is not None and spec.target.unchanged is not None:
            if kept is None or spec.name not in kept:
                raise ValueError(
                    f"match: stretch {spec.name}: an `unchanged` target needs its step to change the "
                    "lattice (`elements`)"
                )
            targets = dict(kept[spec.name])
        elif spec.target is not None and spec.target.optics is not None:
            targets = dict(spec.target.optics)
        elif spec.target is not None:
            landing = self.landing(spec)
            targets = {q: getattr(landing, q) for q in spec.target.periodic or PERIODIC}
        limit = self.limit(spec, start, end, matching) if spec.limit else None
        return Stretch(spec.name, segment.branch, start, end, initial, targets, limit)

    def at(self, ref, branches: Mapping[str, str]) -> At:
        """Another stretch of the step's optics at one of its occurrences."""
        if ref.stretch not in branches:
            raise ValueError(f"match: no stretch {ref.stretch!r} in this step")
        return At(ref.stretch, self.lattice.placement(ref.at, branch=branches[ref.stretch]).id)

    def landing(self, spec: MatchStretch):
        """The periodic optics of the ring the stretch's route enters next, where it lands."""
        k, _ = self.segment(spec)
        route = self.route(spec.route)
        if k + 1 >= len(route.segments):
            raise ValueError(f"match: stretch {spec.name}: route {spec.route} enters no ring after it")
        nxt = route.segments[k + 1]
        layout = self.lattice.layout(nxt.branch)
        if layout.branch.kind is not BranchKind.PERIODIC:
            raise ValueError(f"match: stretch {spec.name}: {layout.branch.name} after it is not a ring")
        ids = [p.id for p in layout.placements]
        at, optics = ids.index(nxt.start), self.whole[nxt.branch]
        return optics.start if at == 0 else optics.at(ids[at - 1])

    def limit(self, spec: MatchStretch, start: str, end: str, matching: Matching) -> float:
        from eicvibe.engines import route_optics

        if spec.route not in self.route_optics:
            self.route_optics[spec.route] = route_optics(
                self.model, self.lattice, self.route(spec.route), options=self.options
            )
        optics = self.route_optics[spec.route]
        ids = [p.id for p in self.lattice.layout(spec.branch).placements]
        inside = set(ids[ids.index(start) : ids.index(end) + 1])
        betas = [b for o, b in zip(optics.occurrences, optics.beta_x, strict=True) if o in inside]
        betas += [b for o, b in zip(optics.occurrences, optics.beta_y, strict=True) if o in inside]
        return matching.limit.factor * max(max(betas), matching.limit.at_least)


def _vary(lattice: Lattice, step: MatchStep, stretches: list[Stretch]) -> list[tuple[str, str]]:
    """The quadrupoles a step varies (Kn1), in beam order of their branches."""
    by_name = {s.name: s for s in stretches}
    chosen: list[str] = []
    for item in step.vary:
        if isinstance(item, dict):
            stretch = by_name.get(item["stretch"])
            if stretch is None:
                raise ValueError(
                    f"match: step {step.name} varies the quadrupoles of no stretch {item['stretch']!r}"
                )
            ids = [p.id for p in lattice.layout(stretch.branch).placements]
            inside = ids[ids.index(stretch.start) : ids.index(stretch.end) + 1]
            found = [o for o in inside if lattice.placement(o).kind is ElementKind.QUADRUPOLE]
        else:
            branch, _, pattern = item.partition("/")
            found = [
                p.id
                for p in lattice.layout(branch).placements
                if p.kind is ElementKind.QUADRUPOLE and fnmatch.fnmatchcase(p.name, pattern)
            ]
        if not found:
            raise ValueError(f"match: step {step.name}: {item} names no quadrupole")
        chosen += [o for o in found if o not in chosen]
    return [(o, "MagneticMultipoleP.Kn1") for o in chosen]


def _uncoupled(at):
    from eicvibe.engines.contracts import TwissInit

    return TwissInit(**(at.model_dump() | {"x": 0.0, "px": 0.0, "y": 0.0, "py": 0.0}))


def _left(after, landing) -> tuple[float, float, float]:
    d_eta, d_etap = after.eta_x - landing.eta_x, after.etap_x - landing.etap_x
    gamma = (1 + landing.alpha_x**2) / landing.beta_x
    h = gamma * d_eta**2 + 2 * landing.alpha_x * d_eta * d_etap + landing.beta_x * d_etap**2
    return d_eta, d_etap, h


def match_report(found: DesignMatch, lattice: Lattice) -> list[str]:
    """What each step did, each strength it changed, and what is left of the dispersion."""
    lines = []
    for key, m in found.steps.items():
        for stretch, s in m.stretches.items():
            if not s.targets:
                continue
            lines.append(
                f"{key}, {stretch}: Bmag x {s.bmag_before[0]:.4g} -> {s.bmag_after[0]:.6g}, "
                f"y {s.bmag_before[1]:.4g} -> {s.bmag_after[1]:.6g}; peak beta {s.beta_max[0]:.4g} m, "
                f"{s.beta_max[1]:.4g} m" + ("" if m.success else "  NOT MATCHED within tolerance")
            )
        for (occurrence, parameter), value in m.values.items():
            start = m.start[(occurrence, parameter)]
            if value != start:
                lines.append(f"  {lattice.placement(occurrence).name:12s} Kn1 {start:+.6g} -> {value:+.6g}")
    for stretch, (d_eta, d_etap, h) in found.left.items():
        lines.append(
            f"left where {stretch} lands: dispersion {1e3 * d_eta:+.1f} mm, "
            f"its slope {1e3 * d_etap:+.1f} mrad, "
            f"H {h:.3g} m"
        )
    return lines


__all__ = ["PERIODIC", "SAME", "DesignMatch", "match_design", "match_report"]
