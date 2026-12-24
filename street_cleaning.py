"""Street Cleaning (CLIPP) - universal deterministic solver in a single file.

Usage:  python street_cleaning.py INSTANCE.txt [--algorithm universal]

The solution is written to data/output/<name>_solution.txt and the score is printed.

The solver uses no random numbers and no wall-clock limits: every stage is bounded by a
fixed amount of work (nodes, rounds, moves), so the same instance always gives the same
solution on every machine. Only the Python standard library is used (Python 3.10+).

Pipeline (see the `universal.py` section): optimal cleaning assignment for fixed routes,
an integer upper bound on the score, exact methods for small or structured instances
(branch and bound, Held-Karp, tree knapsack, independent depot branches), a giant tour
with an optimal Split DP, parallel insertion, the memoised DP with local search, polishing
(Or-opt, 2-opt, swap, relocate, 2-opt*, block LNS, exact windows, refill) and a final
branch and bound under a fixed node budget. A solution that reaches the upper bound is
reported as provably optimal.
"""

import argparse
import math
import sys
import threading
from array import array
from collections import OrderedDict, deque
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from fractions import Fraction
from heapq import heappop, heappush
from itertools import permutations, product
from math import gcd
from pathlib import Path
from time import perf_counter


# ============================================================================
# parser.py
# ============================================================================

@dataclass
class Street:
    id: int
    a: int
    b: int
    direction: int
    time: int
    length: int
    category: str
    requirement: int


@dataclass
class Instance:
    num_junctions: int
    num_streets: int
    max_time: int
    num_vehicles: int
    depot: int
    water_waste_penalty: float
    streets: list[Street]
    vehicle_types: list[str]


def parse_instance(path: str | Path) -> Instance:

    with open(path, encoding="utf-8") as source:
        try:
            n, m, t, c, s, w = source.readline().split()
            n, m, t, c, s = map(int, (n, m, t, c, s))
            w = float(w)
        except ValueError as exc:
            raise ValueError("Invalid header: expected N M T C S W") from exc

        streets = []
        for street_id in range(m):
            try:
                a, b, d, time, length, category, requirement = (
                    source.readline().split()
                )
                streets.append(Street(
                    id=street_id,
                    a=int(a),
                    b=int(b),
                    direction=int(d),
                    time=int(time),
                    length=int(length),
                    category=category,
                    requirement=int(requirement),
                ))
            except ValueError as exc:
                raise ValueError(
                    f"Invalid street record on line {street_id + 2}"
                ) from exc

        vehicle_line = source.readline()
        vehicle_types = vehicle_line.split()
        if not vehicle_line or len(vehicle_types) != c:
            raise ValueError(f"Expected a final line with {c} vehicle types")

    return Instance(n, m, t, c, s, w, streets, vehicle_types)


# ============================================================================
# solution data types (from solver.py)
# ============================================================================

VEHICLE_CAPACITIES = {"S": 10, "M": 20, "L": 30}


@dataclass
class VehicleRoute:
    vehicle_id: int
    vehicle_type: str
    capacity: int
    current_junction: int
    junctions: list[int]
    total_time: int = 0
    street_ids: list[int] = field(default_factory=list)
    cleaned_street_ids: list[int] = field(default_factory=list)


@dataclass
class Solution:
    routes: list[VehicleRoute]


# ============================================================================
# output.py
# ============================================================================

def write_solution(solution: Solution, path: str | Path) -> None:

    lines = [str(len(solution.routes))]
    for route in solution.routes:
        declared_step_count = len(route.street_ids)
        if len(route.junctions) != declared_step_count + 1:
            raise ValueError(
                f"Vehicle {route.vehicle_id}: {len(route.junctions)} junctions "
                f"do not match {len(route.street_ids)} traversed streets + 1"
            )
        junction_line = " ".join(map(str, route.junctions))
        if not (declared_step_count + 1 == len(route.junctions)
                == len(junction_line.split())):
            raise ValueError(f"Vehicle {route.vehicle_id}: serialized node count mismatch")
        lines.extend([
            str(declared_step_count),
            junction_line,
            " ".join(map(str, route.cleaned_street_ids)),
        ])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ============================================================================
# validator.py
# ============================================================================

def validate_solution(instance: Instance, solution: Solution) -> list[str]:

    errors: list[str] = []
    streets = {street.id: street for street in instance.streets}
    cleaned = set()
    if len(solution.routes) != instance.num_vehicles:
        errors.append(f"Expected {instance.num_vehicles} vehicle routes, "
                      f"got {len(solution.routes)}")

    for vehicle_id, route in enumerate(solution.routes):
        label = f"Vehicle {vehicle_id}"
        if vehicle_id >= len(instance.vehicle_types):
            errors.append(f"{label}: no such vehicle in instance")
            continue
        vehicle_type = instance.vehicle_types[vehicle_id]
        capacity = VEHICLE_CAPACITIES[vehicle_type]
        if route.vehicle_id != vehicle_id:
            errors.append(f"{label}: incorrect vehicle ID {route.vehicle_id}")
        if route.vehicle_type != vehicle_type or route.capacity != capacity:
            errors.append(f"{label}: vehicle type or capacity differs from instance")
        if not route.junctions:
            errors.append(f"{label}: empty junction route")
        else:
            if route.junctions[0] != instance.depot:
                errors.append(f"{label}: route does not start at depot")
            if route.junctions[-1] != instance.depot:
                errors.append(f"{label}: route does not end at depot")
            if route.current_junction != route.junctions[-1]:
                errors.append(f"{label}: current junction differs from route end")
        for junction in route.junctions:
            if not 0 <= junction < instance.num_junctions:
                errors.append(f"{label}: invalid junction ID {junction}")
        if len(route.street_ids) != max(0, len(route.junctions) - 1):
            errors.append(f"{label}: street count does not match route steps")

        total_time = 0
        traversed = set()
        for step, street_id in enumerate(route.street_ids):
            street = streets.get(street_id)
            if street is None:
                errors.append(f"{label}: invalid traversed street ID {street_id}")
                continue
            total_time += street.time
            if step + 1 >= len(route.junctions):
                continue
            a, b = route.junctions[step:step + 2]
            legal = (a, b) == (street.a, street.b) or (
                street.direction == 2 and (a, b) == (street.b, street.a)
            )
            if not legal:
                errors.append(f"{label}: illegal traversal of street {street_id} "
                              f"at step {step}: {a}->{b}")
            else:
                traversed.add(street_id)
        if total_time != route.total_time:
            errors.append(f"{label}: reported time {route.total_time} "
                          f"differs from traversal time {total_time}")
        if total_time > instance.max_time:
            errors.append(f"{label}: traversal time {total_time} "
                          f"> limit {instance.max_time}")

        for street_id in route.cleaned_street_ids:
            street = streets.get(street_id)
            if street is None:
                errors.append(f"{label}: invalid cleaned street ID {street_id}")
                continue
            if street_id not in traversed:
                errors.append(f"{label}: cleaned street {street_id} was not traversed")
            if capacity < street.requirement:
                errors.append(f"{label}: insufficient capacity for street {street_id}")
            if street.category == "C":
                errors.append(f"{label}: connector street {street_id} cannot be cleaned")
            cleaned.add(street_id)

    missing = sorted(street.id for street in instance.streets
                     if street.category == "M" and street.id not in cleaned)
    if missing:
        errors.append("Mandatory streets not cleaned: " + ", ".join(map(str, missing)))
    return errors


# ============================================================================
# scoring.py
# ============================================================================

@dataclass(frozen=True)
class Score:
    cleaned_length: int
    total_water_waste: float
    score: float
    coverage: float
    efficiency: float


def calculate_score(instance: Instance, solution: Solution) -> Score:

    errors = validate_solution(instance, solution)
    if errors:
        raise ValueError("Cannot score an invalid solution: " + "; ".join(errors))
    streets = {street.id: street for street in instance.streets}
    cleaned = set()
    waste = 0.0
    for vehicle_id, route in enumerate(solution.routes):
        capacity = VEHICLE_CAPACITIES[instance.vehicle_types[vehicle_id]]
        for street_id in route.cleaned_street_ids:
            street = streets[street_id]
            if street.category in {"M", "O"}:
                cleaned.add(street_id)
                waste += (capacity - street.requirement) * (street.length / 1000)
    length = sum(streets[street_id].length for street_id in sorted(cleaned))
    eligible = [street for street in instance.streets if street.category in {"M", "O"}]
    max_length = sum(street.length for street in eligible)
    max_waste = sum((30 - street.requirement) * (street.length / 1000)
                    for street in eligible)
    coverage = length / max_length if max_length > 0 else 0.0
    efficiency = 1.0 - waste / max_waste if max_waste > 0 else 1.0
    alpha = instance.water_waste_penalty
    value = alpha * coverage + (1.0 - alpha) * efficiency
    return Score(length, waste, value, coverage, efficiency)


# ============================================================================
# dp/io.py
#
# Problem model used by the DP solvers and its instance reader.
#
# The repository layout is read with `parse_instance`; the official
# statement's layout, which adds N coordinate lines after the header, is read here.
# ============================================================================

CAPACITY = VEHICLE_CAPACITIES


TYPE_OF_CAPACITY = {q: v for v, q in VEHICLE_CAPACITIES.items()}


@dataclass
class Problem:
    num_junctions: int
    num_streets: int
    time_limit: int
    num_vehicles: int
    depot: int
    alpha: float
    a: list[int]
    b: list[int]
    direction: list[int]
    time: list[int]
    length: list[int]
    category: list[str]
    requirement: list[int]
    fleet: list[str]
    coords: list[tuple[float, float]] | None = None
    name: str = "instance"
    l_max: float = 0.0
    w_max: float = 0.0
    capacities: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.capacities = [CAPACITY[v] for v in self.fleet]
        self.l_max = float(sum(self.length[j] for j in range(self.num_streets)
                               if self.category[j] != "C"))
        self.w_max = sum((30 - self.requirement[j]) * self.length[j] / 1000
                         for j in range(self.num_streets) if self.category[j] != "C")

    def cleanable(self, j: int) -> bool:
        return self.category[j] != "C"

    def delta(self, j: int, capacity: int) -> float | None:
        """Exact score contribution of cleaning street j with this capacity.

        Score = (1 - alpha) + sum of delta over cleaned streets (each once).
        None means the street cannot be cleaned by this capacity.
        """
        if self.category[j] == "C" or capacity < self.requirement[j]:
            return None
        coverage = self.alpha * self.length[j] / self.l_max if self.l_max > 0 else 0.0
        waste = 0.0
        if self.w_max > 0:
            waste = ((1.0 - self.alpha) * (capacity - self.requirement[j])
                     * self.length[j] / 1000 / self.w_max)
        return coverage - waste

    def fleet_capacities(self) -> list[int]:
        return sorted(set(self.capacities))

    def best_delta(self, j: int) -> float | None:
        """Best contribution of street j over vehicle types present in the fleet."""
        values = [d for q in self.fleet_capacities()
                  if (d := self.delta(j, q)) is not None]
        return max(values) if values else None


def problem_from_instance(instance, name: str = "instance") -> Problem:
    """Build the DP model from the repository's parsed `Instance`."""
    streets = sorted(instance.streets, key=lambda s: s.id)
    return Problem(
        instance.num_junctions, instance.num_streets, instance.max_time,
        instance.num_vehicles, instance.depot,
        # the parser keeps alpha in the historical `water_waste_penalty` field
        instance.water_waste_penalty,
        [s.a for s in streets], [s.b for s in streets], [s.direction for s in streets],
        [s.time for s in streets], [s.length for s in streets],
        [s.category for s in streets], [s.requirement for s in streets],
        list(instance.vehicle_types), None, name)


def instance_name(path: str | Path) -> str:
    """Output name, same convention as the command line: real cities become `<City>_instance`."""
    path = Path(path)
    return f"{path.parent.name}_instance" if path.stem == "instance" else path.stem


def read_problem(path: str | Path) -> Problem:
    with open(path, encoding="utf-8") as source:
        source.readline()
        second = source.readline()
    if len(second.split()) != 2:  # repository layout: no coordinate lines
        return problem_from_instance(parse_instance(path), instance_name(path))
    return _read_with_coordinates(path)


def _read_with_coordinates(path: str | Path) -> Problem:
    """Official layout: header, N coordinate lines, M streets, vehicle types."""
    with open(path, encoding="utf-8") as source:
        lines = [line for line in source.read().split("\n")]
    while lines and not lines[-1].strip():
        lines.pop()
    try:
        n, m, t, c, s = map(int, lines[0].split()[:5])
        alpha = float(lines[0].split()[5])
    except (ValueError, IndexError) as exc:
        raise ValueError("Invalid header: expected N M T C S alpha") from exc

    row = 1
    coords = None
    # Official layout has N coordinate lines (2 numbers) before the streets.
    if len(lines) > row and len(lines[row].split()) == 2:
        coords = []
        for i in range(n):
            x, y = lines[row + i].split()
            coords.append((float(x), float(y)))
        row += n

    a, b, d, tm, ln, cat, req = [], [], [], [], [], [], []
    for j in range(m):
        parts = lines[row + j].split()
        if len(parts) != 7:
            raise ValueError(f"Invalid street record {j} on line {row + j + 1}")
        a.append(int(parts[0]))
        b.append(int(parts[1]))
        d.append(int(parts[2]))
        tm.append(int(parts[3]))
        ln.append(int(parts[4]))
        cat.append(parts[5])
        req.append(int(parts[6]))
    row += m
    fleet = lines[row].split() if row < len(lines) else []
    if len(fleet) != c:
        raise ValueError(f"Expected a final line with {c} vehicle types")
    return Problem(n, m, t, c, s, alpha, a, b, d, tm, ln, cat, req, fleet,
                   coords, instance_name(path))


# ============================================================================
# dp/distances.py
#
# Shortest-path oracle: cached Dijkstra trees, reverse tree to the depot.
# ============================================================================

INF = 1 << 60


class Network:
    def __init__(self, problem: Problem) -> None:
        n = problem.num_junctions
        self.n = n
        self.out: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]
        self.rev: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]
        for j in range(problem.num_streets):
            a, b, t = problem.a[j], problem.b[j], problem.time[j]
            self.out[a].append((b, t, j))
            self.rev[b].append((a, t, j))
            if problem.direction[j] == 2:
                self.out[b].append((a, t, j))
                self.rev[a].append((b, t, j))
        for edges in self.out:
            edges.sort(key=lambda e: (e[1], e[2]))
        for edges in self.rev:
            edges.sort(key=lambda e: (e[1], e[2]))

    def tree(self, source: int, reverse: bool = False):
        """Full Dijkstra. Returns (dist, parent_node, parent_street).

        With reverse=True distances are *to* source and parent pointers give the
        next node/street on a shortest path towards source.
        """
        adjacency = self.rev if reverse else self.out
        dist = [INF] * self.n
        parent = [-1] * self.n
        street = [-1] * self.n
        dist[source] = 0
        heap = [(0, source)]
        while heap:
            d, u = heappop(heap)
            if d != dist[u]:
                continue
            for v, t, j in adjacency[u]:
                nd = d + t
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    street[v] = j
                    heappush(heap, (nd, v))
        return dist, parent, street


class Oracle:
    """Distances d(u, v) and shortest paths, with an LRU cache of Dijkstra trees."""

    def __init__(self, problem: Problem, network: Network | None = None,
                 cache_entries: int | None = None) -> None:
        self.problem = problem
        self.net = network or Network(problem)
        n = self.net.n
        if cache_entries is None:
            cache_entries = n if n <= 2000 else max(16, 20_000_000 // max(1, n))
        self.cache_entries = cache_entries
        self._trees: OrderedDict[int, tuple] = OrderedDict()
        self.depot = problem.depot
        self.dijkstra_runs = 0
        self.from_depot = self._tree(self.depot)
        self.to_depot = self.net.tree(self.depot, reverse=True)
        self.dijkstra_runs += 1

    def _tree(self, source: int):
        tree = self._trees.get(source)
        if tree is not None:
            self._trees.move_to_end(source)
            return tree
        tree = self.net.tree(source)
        self.dijkstra_runs += 1
        self._trees[source] = tree
        if len(self._trees) > self.cache_entries:
            self._trees.popitem(last=False)
        return tree

    def d(self, u: int, v: int) -> int:
        if u == v:
            return 0
        if v == self.depot:
            return self.to_depot[0][u]
        if u == self.depot:
            return self.from_depot[0][v]
        return self._tree(u)[0][v]

    def dist_row(self, u: int) -> list[int]:
        return self._tree(u)[0]

    def path(self, u: int, v: int) -> tuple[list[int], list[int]]:
        """Shortest path u -> v as (nodes incl. both ends, streets)."""
        if u == v:
            return [u], []
        if v == self.depot:
            return self.path_to_depot(u)
        dist, parent, street = self.from_depot if u == self.depot else self._tree(u)
        if dist[v] >= INF:
            raise ValueError(f"junction {v} unreachable from {u}")
        nodes, streets = [v], []
        x = v
        while x != u:
            streets.append(street[x])
            x = parent[x]
            nodes.append(x)
        nodes.reverse()
        streets.reverse()
        return nodes, streets

    def path_to_depot(self, u: int) -> tuple[list[int], list[int]]:
        dist, nxt, street = self.to_depot
        if dist[u] >= INF:
            raise ValueError(f"depot unreachable from {u}")
        nodes, streets = [u], []
        x = u
        while x != self.depot:
            streets.append(street[x])
            x = nxt[x]
            nodes.append(x)
        return nodes, streets


# ============================================================================
# dp/tour.py
#
# Service tasks (oriented streets) and giant-tour construction.
#
# A task is an oriented street encoded as oid = 2 * street + orientation, where
# orientation 0 runs A -> B and orientation 1 runs B -> A (two-way streets only).
# ============================================================================

def start(problem: Problem, oid: int) -> int:
    j = oid >> 1
    return problem.b[j] if oid & 1 else problem.a[j]


def end(problem: Problem, oid: int) -> int:
    j = oid >> 1
    return problem.a[j] if oid & 1 else problem.b[j]


def orientations(problem: Problem, j: int) -> tuple[int, ...]:
    return (2 * j, 2 * j + 1) if problem.direction[j] == 2 else (2 * j,)


def servable(problem: Problem, oracle: Oracle, oid: int) -> bool:
    """A single-task route depot -> task -> depot fits within the time limit."""
    j = oid >> 1
    return (oracle.from_depot[0][start(problem, oid)] + problem.time[j]
            + oracle.to_depot[0][end(problem, oid)] <= problem.time_limit)


@dataclass
class Selection:
    mandatory: list[int]
    optional: list[int]
    unreachable_mandatory: list[int]


def select_streets(problem: Problem, oracle: Oracle) -> Selection:
    """Streets worth serving: every servable M street, and O streets with a positive
    contribution for some vehicle type present in the fleet."""
    mandatory, optional, unreachable = [], [], []
    for j in range(problem.num_streets):
        cat = problem.category[j]
        if cat == "C":
            continue
        ok = any(servable(problem, oracle, oid) for oid in orientations(problem, j))
        if cat == "M":
            (mandatory if ok else unreachable).append(j)
        elif ok:
            best = problem.best_delta(j)
            if best is not None and best > 0:
                optional.append(j)
    return Selection(mandatory, optional, unreachable)


@dataclass
class Tour:
    """Giant tour: ordered tasks; legs[h] = d(end(task h), start(task h+1))."""
    tasks: list[int]
    legs: list[int]
    leg_paths: list = field(default_factory=list)  # optional cached (nodes, streets)

    def __len__(self) -> int:
        return len(self.tasks)

    def leg_path(self, problem: Problem, oracle: Oracle, h: int):
        if self.leg_paths and self.leg_paths[h] is not None:
            return self.leg_paths[h]
        return oracle.path(end(problem, self.tasks[h]), start(problem, self.tasks[h + 1]))


def legs_for(problem: Problem, oracle: Oracle, tasks: list[int]) -> list[int]:
    return [oracle.d(end(problem, tasks[h]), start(problem, tasks[h + 1]))
            for h in range(len(tasks) - 1)]


def make_tour(problem: Problem, oracle: Oracle, tasks: list[int]) -> Tour:
    return Tour(list(tasks), legs_for(problem, oracle, tasks), [])


def nearest_neighbor(problem: Problem, oracle: Oracle, streets: list[int],
                     second_every: int = 0, origin: int | None = None) -> list[int]:
    """Orientation-aware nearest-neighbour ordering (dense distance rows).

    Deterministic. With second_every = k > 0, every k-th step takes the second
    nearest task instead of the nearest one, which gives
    different (but reproducible) starting tours.
    """
    options = {j: [oid for oid in orientations(problem, j) if servable(problem, oracle, oid)]
               for j in streets}
    remaining = set(j for j in streets if options[j])
    mandatory_first = {j: 0 if problem.category[j] == "M" else 1 for j in streets}
    current = problem.depot if origin is None else origin
    order: list[int] = []
    step = 0
    while remaining:
        row = oracle.from_depot[0] if current == problem.depot else oracle.dist_row(current)
        step += 1
        if second_every > 0 and step % second_every == 0:
            ranked = sorted((row[start(problem, oid)], mandatory_first[j], oid)
                            for j in remaining for oid in options[j])[:2]
            best = ranked[-1][2]
        else:
            best_key, best = None, None
            for j in remaining:
                for oid in options[j]:
                    key = (row[start(problem, oid)], mandatory_first[j], oid)
                    if best_key is None or key < best_key:
                        best_key, best = key, oid
        order.append(best)
        remaining.discard(best >> 1)
        current = end(problem, best)
    return order


def nearest_neighbor_sparse(problem: Problem, oracle: Oracle, streets: list[int]) -> Tour:
    """Nearest-neighbour tour for large networks via incremental multi-target Dijkstra.

    Each step grows a Dijkstra ball from the current position until it reaches the
    start of an unserved task, so no all-pairs distances are needed. The leg paths
    found are cached in the tour.
    """
    adjacency = oracle.net.out
    starts: dict[int, list[int]] = {}
    for j in streets:
        for oid in orientations(problem, j):
            if servable(problem, oracle, oid):
                starts.setdefault(start(problem, oid), []).append(oid)
    pending = set(oid >> 1 for lst in starts.values() for oid in lst)
    tasks: list[int] = []
    legs: list[int] = []
    paths: list = []
    current = problem.depot
    while pending:
        dist = {current: 0}
        parent: dict[int, tuple[int, int]] = {}
        heap = [(0, current)]
        chosen = None
        while heap:
            d, u = heappop(heap)
            if d != dist[u]:
                continue
            bucket = starts.get(u)
            if bucket:
                live = [oid for oid in bucket if (oid >> 1) in pending]
                starts[u] = live
                if live:
                    live.sort(key=lambda oid: (problem.category[oid >> 1] != "M", oid))
                    chosen = live[0]
                    break
            for v, t, j in adjacency[u]:
                nd = d + t
                if nd < dist.get(v, INF):
                    dist[v] = nd
                    parent[v] = (u, j)
                    heappush(heap, (nd, v))
        if chosen is None:  # cannot happen when every task is servable
            raise ValueError("unreachable tasks remain")
        target = start(problem, chosen)
        if tasks:
            nodes, path_streets = [target], []
            x = target
            while x != current:
                x_prev, j = parent[x]
                path_streets.append(j)
                nodes.append(x_prev)
                x = x_prev
            nodes.reverse()
            path_streets.reverse()
            legs.append(dist[target])
            paths.append((nodes, path_streets))
        tasks.append(chosen)
        pending.discard(chosen >> 1)
        current = end(problem, chosen)
    return Tour(tasks, legs, paths)


def concatenate(problem: Problem, oracle: Oracle, parts: list[Tour]) -> Tour:
    tasks, legs, paths = [], [], []
    for part in parts:
        if not part.tasks:
            continue
        if tasks:
            legs.append(oracle.d(end(problem, tasks[-1]), start(problem, part.tasks[0])))
            paths.append(None)
        tasks.extend(part.tasks)
        legs.extend(part.legs)
        paths.extend(part.leg_paths if part.leg_paths else [None] * len(part.legs))
    return Tour(tasks, legs, paths)


def build_tour(problem: Problem, oracle: Oracle, streets: list[int], dense: bool) -> Tour:
    if dense:
        return make_tour(problem, oracle, nearest_neighbor(problem, oracle, streets))
    return nearest_neighbor_sparse(problem, oracle, streets)


def class_of(problem: Problem, j: int) -> int:
    """Smallest capacity present in the fleet that can clean street j (or 0)."""
    for q in problem.fleet_capacities():
        if q >= problem.requirement[j]:
            return q
    return 0


# ============================================================================
# dp/objective.py
#
# Route model, independent validator (per the official statement) and score.
# ============================================================================

@dataclass
class Route:
    vehicle: int
    capacity: int
    nodes: list[int]
    streets: list[int] = field(default_factory=list)
    cleaned: list[int] = field(default_factory=list)

    def duration(self, problem: Problem) -> int:
        return sum(problem.time[j] for j in self.streets)


@dataclass(frozen=True)
class Evaluation:
    score: float
    coverage: float
    efficiency: float
    cleaned_length: int
    waste: float
    errors: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return not self.errors


def evaluate(problem: Problem, routes: list[Route]) -> Evaluation:
    """Validate literally against the statement's rules and compute the score."""
    errors: list[str] = []
    if len(routes) != problem.num_vehicles:
        errors.append(f"expected {problem.num_vehicles} routes, got {len(routes)}")
    cleaned: set[int] = set()
    waste = 0.0
    for v, route in enumerate(routes):
        label = f"vehicle {v}"
        if route.capacity != problem.capacities[v]:
            errors.append(f"{label}: capacity mismatch")
        if not route.nodes or route.nodes[0] != problem.depot or route.nodes[-1] != problem.depot:
            errors.append(f"{label}: must start and end at depot")
        if len(route.streets) != len(route.nodes) - 1:
            errors.append(f"{label}: {len(route.streets)} streets for {len(route.nodes)} nodes")
        traversed = set()
        total = 0
        for k, j in enumerate(route.streets):
            if not 0 <= j < problem.num_streets:
                errors.append(f"{label}: unknown street {j}")
                continue
            u, w = route.nodes[k], route.nodes[k + 1]
            forward = (u, w) == (problem.a[j], problem.b[j])
            backward = problem.direction[j] == 2 and (u, w) == (problem.b[j], problem.a[j])
            if not (forward or backward):
                errors.append(f"{label}: illegal move {u}->{w} on street {j}")
            traversed.add(j)
            total += problem.time[j]
        if total > problem.time_limit:
            errors.append(f"{label}: time {total} > {problem.time_limit}")
        for j in route.cleaned:
            if j not in traversed:
                errors.append(f"{label}: cleans untraversed street {j}")
            elif problem.category[j] == "C":
                errors.append(f"{label}: cleans connector {j}")
            elif route.capacity < problem.requirement[j]:
                errors.append(f"{label}: capacity too low for street {j}")
            else:
                cleaned.add(j)
                waste += (route.capacity - problem.requirement[j]) * problem.length[j] / 1000
    missing = [j for j in range(problem.num_streets)
               if problem.category[j] == "M" and j not in cleaned]
    if missing:
        errors.append(f"{len(missing)} mandatory streets not cleaned (first: {missing[:10]})")
    length = sum(problem.length[j] for j in cleaned)
    coverage = length / problem.l_max if problem.l_max > 0 else 0.0
    efficiency = 1.0 - waste / problem.w_max if problem.w_max > 0 else 1.0
    score = problem.alpha * coverage + (1.0 - problem.alpha) * efficiency
    return Evaluation(score, coverage, efficiency, length, waste, tuple(errors))


def read_solution(problem: Problem, path, *, strict: bool = False) -> list[Route]:
    """Read a submission file, optionally requiring complete, unambiguous routes."""
    edge: dict[tuple[int, int], int] = {}
    ambiguous: set[tuple[int, int]] = set()
    for j in range(problem.num_streets):
        a, b = problem.a[j], problem.b[j]
        moves = [(a, b), (b, a)] if problem.direction[j] == 2 and a != b else [(a, b)]
        for move in moves:
            if strict and move in edge:
                ambiguous.add(move)
            edge[move] = j
    with open(path, encoding="utf-8") as source:
        lines = source.read().split("\n")
    count = int(lines[0])
    if strict and count != problem.num_vehicles:
        raise ValueError(f"Expected {problem.num_vehicles} routes, got {count}")
    routes, row = [], 1
    for v in range(count):
        if strict and row + 2 >= len(lines):
            raise ValueError(f"Vehicle {v}: incomplete route record")
        nodes = list(map(int, lines[row + 1].split()))
        cleaned = list(map(int, lines[row + 2].split()))
        if strict:
            steps = int(lines[row])
            if steps < 0 or len(nodes) != steps + 1:
                raise ValueError(f"Vehicle {v}: {steps} steps but {len(nodes)} junctions")
            if any(not 0 <= node < problem.num_junctions for node in nodes):
                raise ValueError(f"Vehicle {v}: invalid junction ID")
        row += 3
        streets = []
        for u, w in zip(nodes, nodes[1:]):
            if (u, w) in ambiguous:
                raise ValueError(f"Vehicle {v}: multiple streets for move {u}->{w}")
            street_id = edge.get((u, w), -1)
            if strict and street_id == -1:
                raise ValueError(f"Vehicle {v}: no street for move {u}->{w}")
            streets.append(street_id)
        routes.append(Route(v, problem.capacities[v], nodes, streets, cleaned))
    if strict and any(line.strip() for line in lines[row:]):
        raise ValueError("Unexpected content after final route")
    return routes


def additive_score(problem: Problem, routes: list[Route]) -> float:
    """Score via the additive identity (1 - alpha) + sum of delta (no duplicates)."""
    total = 1.0 - problem.alpha
    for route in routes:
        for j in route.cleaned:
            total += problem.delta(j, route.capacity)
    return total


def to_repo_solution(problem: Problem, routes: list[Route]) -> Solution:
    """Convert to the repository's Solution so validator.py/scoring.py/output.py apply."""
    return Solution([
        VehicleRoute(
            vehicle_id=v,
            vehicle_type=problem.fleet[v],
            capacity=route.capacity,
            current_junction=route.nodes[-1],
            junctions=list(route.nodes),
            total_time=route.duration(problem),
            street_ids=list(route.streets),
            cleaned_street_ids=list(route.cleaned),
        )
        for v, route in enumerate(routes)
    ])


def save_if_better(problem: Problem, routes: list[Route], path) -> tuple[bool, float | None]:
    """Write `routes` to `path` only if they are valid and score strictly higher than
    the valid solution already stored there, so saved results can only improve.

    Returns (written, previous score or None)."""
    path = Path(path)
    new = evaluate(problem, routes)
    previous = None
    if path.exists():
        try:
            old = evaluate(problem, read_solution(problem, path))
            previous = old.score if old.valid else None
        except (OSError, ValueError, IndexError):
            previous = None
    if not new.valid or (previous is not None and new.score <= previous + 1e-12):
        return False, previous
    write_solution(to_repo_solution(problem, routes), path)
    return True, previous


# ============================================================================
# dp/split.py
#
# Split dynamic programs: optimal partition of a giant tour into vehicle routes.
#
# Notation (0-based): tour tasks 0..n-1, a segment s..e is served by one vehicle as
# depot -> task s -> ... -> task e -> depot. With shortest-path distances
#
#     time(s, e) = from[s] + cum[e] - cum[s] + t[e] + to[e],
#     cum[h]     = sum_{x < h} (t[x] + leg[x]).
#
# By the triangle inequality time(s, e) is non-increasing in s and non-decreasing
# in e, so for each end e the feasible starts form a window [lo(e), e] whose left
# border never moves backwards. Segment values are additive (see io.Problem.delta),
# so every recurrence below is evaluated with a monotone deque in O(1) amortised
# per state, giving linear-time Split DPs (cf. Vidal 2016).
# ============================================================================

NEG = float("-inf")


@dataclass(frozen=True)
class Segment:
    capacity: int
    first: int  # task index s
    last: int   # task index e (inclusive)


class SplitData:
    """Prefix arrays shared by all Split variants for one tour."""

    def __init__(self, problem: Problem, oracle: Oracle, tour: Tour) -> None:
        self.problem = problem
        self.tour = tour
        n = self.n = len(tour)
        tasks = tour.tasks
        streets = [oid >> 1 for oid in tasks]
        self.streets = streets
        dfrom, dto = oracle.from_depot[0], oracle.to_depot[0]
        self.from_ = [dfrom[start(problem, oid)] for oid in tasks]
        self.to = [dto[end(problem, oid)] for oid in tasks]
        self.t = [problem.time[j] for j in streets]
        cum = [0] * (n + 1)
        for h in range(n):
            cum[h + 1] = cum[h] + self.t[h] + (tour.legs[h] if h < n - 1 else 0)
        self.cum = cum
        self.mandatory = [problem.category[j] == "M" for j in streets]
        self.m_prefix = [0] * (n + 1)
        for h in range(n):
            self.m_prefix[h + 1] = self.m_prefix[h] + self.mandatory[h]
        self._values: dict[int, list[float]] = {}
        self._windows: dict[int, list[int]] = {}

    def time(self, s: int, e: int) -> int:
        return self.from_[s] + self.cum[e] - self.cum[s] + self.t[e] + self.to[e]

    def task_value(self, h: int, q: int) -> float:
        d = self.problem.delta(self.streets[h], q)
        if self.mandatory[h]:
            return d  # None means q cannot serve it; excluded by the window
        return d if d is not None and d > 0 else 0.0

    def values(self, q: int) -> list[float]:
        """Prefix sums V_q[i] = sum of task values of tasks 0..i-1 for capacity q."""
        if q not in self._values:
            prefix = [0.0] * (self.n + 1)
            for h in range(self.n):
                v = self.task_value(h, q)
                prefix[h + 1] = prefix[h] + (v if v is not None else 0.0)
            self._values[q] = prefix
        return self._values[q]

    def window(self, q: int) -> list[int]:
        """lo[e] = smallest feasible start of a segment ending at e for capacity q
        (lo[e] = e + 1 when no segment can end at e)."""
        if q not in self._windows:
            T = self.problem.time_limit
            req = self.problem.requirement
            lo = [0] * self.n
            s = 0
            last_bad = -1
            for e in range(self.n):
                if self.mandatory[e] and req[self.streets[e]] > q:
                    last_bad = e
                if s < last_bad + 1:
                    s = last_bad + 1
                while s <= e and self.time(s, e) > T:
                    s += 1
                lo[e] = s
            self._windows[q] = lo
        return self._windows[q]

    def prefix_has_mandatory(self, i: int) -> bool:
        return self.m_prefix[i] > 0


def split_ordered(data: SplitData, capacities: list[int]) -> tuple[float, list[Segment]]:
    """Selective Split for a fleet in a fixed order (Solution A).

    State  P_k[i] = best value covering tour prefix 0..i-1 with vehicles 1..k,
                    every mandatory task of the prefix inside some route.
    P_k[i] = max( P_{k-1}[i],                                   vehicle k unused
                  P_k[i-1]                       if task i-1 is optional (skip),
                  V_q[i] + max_{s in [lo(i-1), i-1]} (P_{k-1}[s] - V_q[s]) )
    with q the capacity of vehicle k. Optimal for the given tour and order.
    """
    n = data.n
    prev = [NEG if data.prefix_has_mandatory(i) else 0.0 for i in range(n + 1)]
    choices: list[list[int]] = []
    for q in capacities:
        values = data.values(q)
        lo = data.window(q)
        cur = [NEG] * (n + 1)
        choice = [-1] * (n + 1)
        cur[0] = prev[0]
        window: deque[int] = deque()
        for i in range(1, n + 1):
            cand = i - 1
            if prev[cand] > NEG:
                key = prev[cand] - values[cand]
                while window and prev[window[-1]] - values[window[-1]] <= key:
                    window.pop()
                window.append(cand)
            low = lo[i - 1]
            while window and window[0] < low:
                window.popleft()
            best, how = prev[i], -1
            if not data.mandatory[i - 1] and cur[i - 1] > best:
                best, how = cur[i - 1], -2
            if window:
                s = window[0]
                value = values[i] + prev[s] - values[s]
                if value > best:
                    best, how = value, s
            cur[i], choice[i] = best, how
        choices.append(choice)
        prev = cur
    if prev[n] == NEG:
        return NEG, []
    segments: list[Segment] = []
    i, k = n, len(capacities) - 1
    while i > 0 and k >= 0:
        how = choices[k][i]
        if how == -1:
            k -= 1
        elif how == -2:
            i -= 1
        else:
            segments.append(Segment(capacities[k], how, i - 1))
            i, k = how, k - 1
    segments.reverse()
    return prev[n], segments


def split_min_routes(data: SplitData, capacity: int) -> list[Segment] | None:
    """Cover every task of the tour with the fewest routes of one capacity.

    R[i] = 1 + min_{s in [lo(i-1), i-1]} R[s], R[0] = 0. Because R is
    non-decreasing and the window only moves right, this is O(n).
    Returns None if some task cannot be served by this capacity.
    """
    n = data.n
    lo = data.window(capacity)
    R = [0] + [None] * n
    parent = [-1] * (n + 1)
    window: deque[int] = deque()
    for i in range(1, n + 1):
        cand = i - 1
        if R[cand] is not None:
            while window and R[window[-1]] >= R[cand]:
                window.pop()
            window.append(cand)
        while window and window[0] < lo[i - 1]:
            window.popleft()
        if window:
            s = window[0]
            R[i] = R[s] + 1
            parent[i] = s
    if R[n] is None:
        return None
    segments = []
    i = n
    while i > 0:
        s = parent[i]
        segments.append(Segment(capacity, s, i - 1))
        i = s
    segments.reverse()
    return segments


def vehicles_for(problem: Problem, segments: list[Segment]) -> list[tuple[int, Segment]]:
    """Give each segment a concrete vehicle of its capacity (fleet order)."""
    free: dict[int, list[int]] = {}
    for v in range(problem.num_vehicles - 1, -1, -1):
        free.setdefault(problem.capacities[v], []).append(v)
    assigned = []
    for seg in segments:
        pool = free.get(seg.capacity)
        if not pool:
            raise ValueError(f"no free vehicle of type {TYPE_OF_CAPACITY[seg.capacity]}")
        assigned.append((pool.pop(), seg))
    return assigned


# ============================================================================
# dp/assignment.py
#
# Route construction from Split segments and the optimal cleaning assignment.
#
# Lemma 1: once every vehicle's movement is fixed, choosing for each traversed
# street the vehicle with the largest delta (mandatory: always; optional: only if
# delta > 0) maximises the score, because the score is a sum of independent
# per-street terms (1 - alpha) + sum delta(j, q_j).
# ============================================================================

def route_from_tasks(problem: Problem, oracle: Oracle, vehicle: int, tasks: list[int],
                     tour: Tour | None = None, first_index: int = 0) -> Route:
    """depot -> tasks (in order, connected by shortest paths) -> depot.

    When the tasks are a contiguous slice of `tour` starting at `first_index`, the
    tour's cached leg paths are reused.
    """
    capacity = problem.capacities[vehicle]
    if not tasks:
        return Route(vehicle, capacity, [problem.depot], [], [])
    nodes, streets = oracle.path(problem.depot, start(problem, tasks[0]))
    nodes, streets = list(nodes), list(streets)
    for k, oid in enumerate(tasks):
        nodes.append(end(problem, oid))
        streets.append(oid >> 1)
        if k + 1 < len(tasks):
            if tour is not None:
                leg_nodes, leg_streets = tour.leg_path(problem, oracle, first_index + k)
            else:
                leg_nodes, leg_streets = oracle.path(end(problem, oid), start(problem, tasks[k + 1]))
            nodes.extend(leg_nodes[1:])
            streets.extend(leg_streets)
    back_nodes, back_streets = oracle.path_to_depot(end(problem, tasks[-1]))
    nodes.extend(back_nodes[1:])
    streets.extend(back_streets)
    return Route(vehicle, capacity, nodes, streets, [])


def routes_from_segments(problem: Problem, oracle: Oracle,
                         parts: list[tuple[SplitData, list[Segment]]]
                         ) -> tuple[list[Route], list[list[int]]]:
    """Materialise Split segments (possibly of several tours) as routes.

    Also returns each vehicle's ordered service list."""
    routes = [Route(v, problem.capacities[v], [problem.depot], [], [])
              for v in range(problem.num_vehicles)]
    services: list[list[int]] = [[] for _ in range(problem.num_vehicles)]
    all_segments = [(data, seg) for data, segs in parts for seg in segs]
    vehicles = vehicles_for(problem, [seg for _, seg in all_segments])
    for (data, seg), (vehicle, _) in zip(all_segments, vehicles):
        tasks = data.tour.tasks[seg.first:seg.last + 1]
        routes[vehicle] = route_from_tasks(problem, oracle, vehicle, tasks, data.tour, seg.first)
        services[vehicle] = tasks
    return routes, services


def assign_cleaning(problem: Problem, routes: list[Route]) -> list[str]:
    """Optimal cleaning assignment (Lemma 1). Overwrites route.cleaned.

    Returns a list of problems (mandatory streets nobody can clean)."""
    best: dict[int, tuple[float, int]] = {}
    for v, route in enumerate(routes):
        q = route.capacity
        for j in set(route.streets):
            d = problem.delta(j, q)
            if d is None:
                continue
            current = best.get(j)
            # tie-break: lower capacity, then lower vehicle id (deterministic)
            if current is None or (d, -q, -v) > (current[0], -routes[current[1]].capacity, -current[1]):
                best[j] = (d, v)
    for route in routes:
        route.cleaned = []
    for j, (d, v) in sorted(best.items()):
        if problem.category[j] == "M" or d > 0:
            routes[v].cleaned.append(j)
    missing = [j for j in range(problem.num_streets)
               if problem.category[j] == "M" and j not in best]
    return [f"mandatory street {j} not traversed by a capable vehicle" for j in missing]


def fill_idle_vehicles(problem: Problem, oracle: Oracle, routes: list[Route]) -> None:
    """Give vehicles without any move the cheapest depot -> x -> depot loop, so that
    every route has n >= 1 steps as the official format requires."""
    best = None
    for v_next, t, j in oracle.net.out[problem.depot]:
        back = oracle.to_depot[0][v_next]
        total = t + back
        if total <= problem.time_limit and (best is None or total < best[0]):
            best = (total, v_next, j)
    if best is None:
        return
    _, x, j = best
    for route in routes:
        if not route.streets:
            back_nodes, back_streets = oracle.path_to_depot(x)
            route.nodes = [problem.depot] + back_nodes
            route.streets = [j] + back_streets


# ============================================================================
# dp/knapsack.py
#
# Knapsack DP that spends each vehicle's spare time on extra optional streets.
#
# A candidate is a loop u -> a -> (street j) -> b -> u anchored at a node u the
# route already visits. Loops return to their anchor, so inserting any set of
# them adds exactly the sum of their costs: the selection problem is an exact
# 0/1 knapsack
#
#     K[i][w] = max(K[i-1][w], K[i-1][w - c_i] + p_i),
#
# with c_i the loop time (rounded *up* to buckets of beta seconds, so every
# selection is feasible) and p_i = delta(j, q) > 0. Rounds with growing budget
# fractions let later rounds anchor on loops inserted earlier, which chains
# neighbouring streets into longer detours.
# ============================================================================

def knapsack(weights: list[int], profits: list[float], capacity: int) -> list[int]:
    """Exact 0/1 knapsack; returns chosen item indices."""
    best = [0.0] * (capacity + 1)
    keep: list[bytearray] = []
    for w_i, p_i in zip(weights, profits):
        row = bytearray(capacity + 1)
        if w_i <= capacity:
            for w in range(capacity, w_i - 1, -1):
                value = best[w - w_i] + p_i
                if value > best[w]:
                    best[w] = value
                    row[w] = 1
        keep.append(row)
    chosen = []
    w = capacity
    for i in range(len(weights) - 1, -1, -1):
        if keep[i][w]:
            chosen.append(i)
            w -= weights[i]
    chosen.reverse()
    return chosen


def _insert_loops(route: Route, loops: list[tuple[int, list[int], list[int]]]) -> None:
    """Insert (anchor, nodes, streets) loops at the anchor's first visit."""
    positions = []
    for anchor, nodes, streets in loops:
        positions.append((route.nodes.index(anchor), nodes, streets))
    positions.sort(key=lambda x: -x[0])
    for p, nodes, streets in positions:
        route.nodes[p + 1:p + 1] = nodes[1:]
        route.streets[p:p] = streets


def fill_spare_time(problem: Problem, oracle: Oracle, routes: list[Route],
                    rounds: tuple[float, ...] = (0.35, 0.6, 0.85, 1.0),
                    max_items: int = 200, max_cells: int = 1500,
                    max_anchors: int = 400) -> int:
    """Knapsack-DP fill of spare time. Returns the number of streets added.

    Intended for networks where distance rows are cheap (dense oracle cache)."""
    T = problem.time_limit
    cleaned = {j for route in routes for j in route.cleaned}
    added = 0
    order = sorted(range(len(routes)), key=lambda v: (routes[v].capacity, v))
    for frac in rounds:
        for v in order:
            route = routes[v]
            q = route.capacity
            slack = T - route.duration(problem)
            budget = slack if frac >= 1.0 else int(slack * frac)
            if budget <= 0:
                continue
            anchors = list(dict.fromkeys(route.nodes))[:max_anchors]
            best: dict[int, tuple[int, int, int]] = {}  # street -> (cost, anchor, oid)
            pending = [j for j in range(problem.num_streets)
                       if j not in cleaned and problem.category[j] != "C"
                       and (d := problem.delta(j, q)) is not None and d > 0]
            if not pending:
                continue
            ends = {end(problem, oid) for j in pending for oid in orientations(problem, j)}
            back_rows = {b: oracle.dist_row(b) for b in ends}
            for u in anchors:
                row_u = oracle.from_depot[0] if u == problem.depot else oracle.dist_row(u)
                for j in pending:
                    for oid in orientations(problem, j):
                        go = row_u[start(problem, oid)]
                        if go >= INF:
                            continue
                        back = back_rows[end(problem, oid)][u]
                        cost = go + problem.time[j] + back
                        cur = best.get(j)
                        if cost <= budget and (cur is None or cost < cur[0]):
                            best[j] = (cost, u, oid)
            if not best:
                continue
            items = sorted(best.items(),
                           key=lambda kv: -problem.delta(kv[0], q) / max(1, kv[1][0]))[:max_items]
            beta = max(1, math.ceil(budget / max_cells))
            weights = [math.ceil(c / beta) for _, (c, _, _) in items]
            profits = [problem.delta(j, q) for j, _ in items]
            chosen = knapsack(weights, profits, budget // beta)
            loops = []
            for i in chosen:
                j, (cost, u, oid) = items[i]
                go_nodes, go_streets = oracle.path(u, start(problem, oid))
                back_nodes, back_streets = oracle.path(end(problem, oid), u)
                nodes = go_nodes + back_nodes
                streets = go_streets + [j] + back_streets
                loops.append((u, nodes, streets))
                cleaned.add(j)
                route.cleaned.append(j)
                added += 1
            _insert_loops(route, loops)
    return added


# ============================================================================
# dp/route_dp.py
#
# Route-level dynamic programs with memoization (used by memo.py, Solution B).
#
# 1. Windowed Held-Karp (exact DP over subsets, memoized).
#    For a window of k consecutive tasks of a route, entered from node `a` and
#    left towards node `b`, the cheapest order *and* orientation is
#
#        f(mask, last) = min over prev in mask - {last} of
#                        f(mask - {last}, prev) + d(end(prev), start(last)) + t(last)
#        f({x}, x)     = d(a, start(x)) + t(x)
#        best          = min over last of f(full, last) + d(end(last), b)
#
#    where `last` is an oriented task (two-way streets have 2 orientations).
#    The answer is memoized under (a, b, set of streets): when a window repeats
#    (later sweeps, other plans sharing the same routes) it is read, not solved.
#
# 2. Multiple-choice knapsack DP for insertion.
#    Each gap g between consecutive tasks of a route is a group; inserting
#    street j into gap g costs c(j, g) = d(E_g, start) + t_j + d(end, S_g) - d(E_g, S_g)
#    and is worth delta(j, q). Each street is offered in its cheapest gap and at
#    most one street per gap is chosen:
#
#        K[g][w] = max(K[g-1][w], max_{j in group g} K[g-1][w - c(j, g)] + delta_j)
#
#    Inserting into different gaps is additive, so the chosen set is feasible.
#    Rounds repeat because every insertion creates new gaps.
# ============================================================================

class RouteDP:
    def __init__(self, problem: Problem, oracle: Oracle, window: int = 7) -> None:
        self.problem = problem
        self.oracle = oracle
        self.depot = problem.depot
        self.window = window
        self.rows: dict[int, list[int]] = {}
        self.memo: dict[tuple, tuple[int, tuple[int, ...]]] = {}
        self.hits = 0
        self.misses = 0

    def row(self, u: int) -> list[int]:
        r = self.rows.get(u)
        if r is None:
            r = self.rows[u] = (self.oracle.from_depot[0] if u == self.depot
                                else self.oracle.dist_row(u))
        return r

    def duration(self, seq: list[int]) -> int:
        p = self.problem
        total, cur = 0, self.depot
        for o in seq:
            total += self.row(cur)[start(p, o)] + p.time[o >> 1]
            cur = end(p, o)
        return total + self.row(cur)[self.depot]

    # -- 1. windowed Held-Karp ---------------------------------------------
    def held_karp(self, a: int, b: int, streets: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
        """Cheapest a -> (all streets, any order/orientation) -> b. Memoized."""
        key = (a, b, tuple(sorted(streets)))
        stored = self.memo.get(key)
        if stored is not None:
            self.hits += 1
            return stored
        self.misses += 1
        p = self.problem
        k = len(streets)
        options = [orientations(p, j) for j in streets]
        f: dict[tuple[int, int], tuple[int, int, int]] = {}  # (mask, oid) -> (cost, prev mask, prev oid)
        ra = self.row(a)
        for x in range(k):
            for o in options[x]:
                f[(1 << x, o)] = (ra[start(p, o)] + p.time[o >> 1], 0, -1)
        for mask in range(1, 1 << k):
            for x in range(k):
                if not mask & (1 << x):
                    continue
                for o in options[x]:
                    state = f.get((mask, o))
                    if state is None:
                        continue
                    cost = state[0]
                    row_e = self.row(end(p, o))
                    for y in range(k):
                        if mask & (1 << y):
                            continue
                        nmask = mask | (1 << y)
                        for oy in options[y]:
                            c = cost + row_e[start(p, oy)] + p.time[oy >> 1]
                            old = f.get((nmask, oy))
                            if old is None or c < old[0]:
                                f[(nmask, oy)] = (c, mask, o)
        full = (1 << k) - 1
        best = None
        for x in range(k):
            for o in options[x]:
                state = f.get((full, o))
                if state is None:
                    continue
                c = state[0] + self.row(end(p, o))[b]
                if best is None or c < best[0]:
                    best = (c, o)
        order = []
        mask, o = full, best[1]
        while o != -1:
            order.append(o)
            _, pmask, po = f[(mask, o)]
            mask, o = pmask, po
        order.reverse()
        result = (best[0], tuple(order))
        self.memo[key] = result
        return result

    def reorder(self, seq: list[int]) -> list[int]:
        """Sweep Held-Karp windows over the route until no window improves."""
        p, k = self.problem, self.window
        seq = list(seq)
        if len(seq) < 2:
            return seq
        improved = True
        while improved:
            improved = False
            step = max(1, k // 2)
            for i in range(0, max(1, len(seq) - k + step), step):
                block = seq[i:i + k]
                if len(block) < 2:
                    continue
                a = self.depot if i == 0 else end(p, seq[i - 1])
                b = self.depot if i + len(block) >= len(seq) else start(p, seq[i + len(block)])
                current = self.row(a)[start(p, block[0])]
                for h, o in enumerate(block):
                    current += p.time[o >> 1]
                    nxt = start(p, block[h + 1]) if h + 1 < len(block) else b
                    current += self.row(end(p, o))[nxt]
                cost, order = self.held_karp(a, b, tuple(o >> 1 for o in block))
                if cost < current:
                    seq[i:i + len(block)] = list(order)
                    improved = True
        return seq

    # -- 2. multiple-choice knapsack insertion ------------------------------
    def insert(self, seq: list[int], capacity: int, candidates: set[int],
               max_cells: int = 2000) -> list[int]:
        p = self.problem
        seq = list(seq)
        slack = p.time_limit - self.duration(seq)
        if slack <= 0:
            return seq
        E = [self.depot] + [end(p, o) for o in seq]
        S = [start(p, o) for o in seq] + [self.depot]
        groups: dict[int, list[tuple[int, int, float, int]]] = {}  # gap -> (cost, oid, value, street)
        for j in candidates:
            value = p.delta(j, capacity)
            if value is None or value <= 0 or p.time[j] > slack:
                continue
            best = None
            for o in orientations(p, j):
                so, eo = start(p, o), end(p, o)
                row_e = self.row(eo)
                for g in range(len(seq) + 1):
                    ra = self.row(E[g])
                    if ra[so] >= INF:
                        continue
                    c = ra[so] + p.time[j] + row_e[S[g]] - ra[S[g]]
                    if c <= slack and (best is None or c < best[0]):
                        best = (c, g, o)
            if best is not None:
                c, g, o = best
                groups.setdefault(g, []).append((c, o, value, j))
        if not groups:
            return seq
        beta = max(1, math.ceil(slack / max_cells))
        W = slack // beta
        K = [0.0] * (W + 1)
        choice: list[tuple[int, list]] = []
        for g, items in groups.items():
            weights = [math.ceil(c / beta) for c, _, _, _ in items]
            new = K[:]
            pick = [-1] * (W + 1)
            for idx, (w_i, item) in enumerate(zip(weights, items)):
                value = item[2]
                for w in range(W, w_i - 1, -1):
                    v = K[w - w_i] + value
                    if v > new[w]:
                        new[w] = v
                        pick[w] = idx
            choice.append((g, items, weights, pick))
            K = new
        # backtrack: recover which item each group took
        w = max(range(W + 1), key=lambda x: K[x])
        chosen: dict[int, tuple] = {}
        for g, items, weights, pick in reversed(choice):
            idx = pick[w]
            if idx >= 0:
                chosen[g] = items[idx]
                w -= weights[idx]
        for g in sorted(chosen, reverse=True):
            c, o, value, j = chosen[g]
            seq.insert(g, o)
            candidates.discard(j)
        return seq


# ============================================================================
# dp/simple.py
#
# Solution A: giant tour + Selective Split DP + optimal assignment + knapsack DP.
#
# Two modes, chosen by instance size:
#   * ordered mode (small/medium): fleet sorted by capacity (L, M, S) and a giant
#     tour over all useful streets; split_ordered decides route boundaries and
#     which optional tasks to drop. Two deterministic tours are tried (one ordered
#     by requirement class, one purely nearest-neighbour) and the best is kept.
#   * class mode (large): every street is assigned to the smallest vehicle type
#     that can clean it (zero avoidable waste), one tour per class, and
#     split_min_routes covers each class tour with the fewest vehicles; if a class
#     lacks vehicles, split_ordered selects the most valuable subset.
# ============================================================================

DENSE_LIMIT = 2000          # junctions; dense distance rows are cached below this


ORDERED_CELLS = 3_000_000   # max n * C for the fleet-ordered split


@dataclass
class SimpleResult:
    routes: list[Route]
    evaluation: Evaluation
    services: list[list[int]]
    log: list[str]
    seconds: float


def _class_tours(problem: Problem, oracle: Oracle, selection: Selection, dense: bool,
                 classes_desc: bool = True) -> dict[int, Tour]:
    groups: dict[int, list[int]] = {}
    for j in selection.mandatory + selection.optional:
        groups.setdefault(class_of(problem, j), []).append(j)
    order = sorted(groups, reverse=classes_desc)
    return {q: build_tour(problem, oracle, groups[q], dense) for q in order}


def plan_ordered(problem: Problem, oracle: Oracle, tour: Tour):
    data = SplitData(problem, oracle, tour)
    caps = sorted(problem.capacities, reverse=True)
    value, segments = split_ordered(data, caps)
    return value, [(data, segments)]


def plan_by_class(problem: Problem, oracle: Oracle, tours: dict[int, Tour], log: list[str],
                  selection: Selection | None = None, dense: bool = False):
    parts = []
    total = 0.0
    counts: dict[int, int] = {}
    for q in problem.capacities:
        counts[q] = counts.get(q, 0) + 1
    for q, tour in tours.items():
        data = SplitData(problem, oracle, tour)
        segments = split_min_routes(data, q)
        if segments is not None and len(segments) <= counts.get(q, 0):
            log.append(f"class {q}: {len(tour)} tasks covered by {len(segments)}/{counts[q]} vehicles")
            value = data.values(q)[data.n]
        else:
            fleet = [q] * counts.get(q, 0)
            value, segments = split_ordered(data, fleet)
            log.append(f"class {q}: fleet short, selective split value {value:.6f}")
            if selection is not None:
                # A route must serve every task of its segment, so optional tasks lying
                # between mandatory ones can make the mixed tour uncoverable. A tour with
                # the class's mandatory streets first and its optional streets after lets
                # the Split DP cover the mandatory part and spend the remaining vehicles
                # on optional streets; keep whichever plan is better.
                mandatory = [j for j in selection.mandatory if class_of(problem, j) == q]
                optional = [j for j in selection.optional if class_of(problem, j) == q]
                first = concatenate(problem, oracle, [build_tour(problem, oracle, mandatory, dense),
                                                      build_tour(problem, oracle, optional, dense)])
                first_data = SplitData(problem, oracle, first)
                first_value, first_segments = split_ordered(first_data, fleet)
                log.append(f"class {q}: mandatory-first tour, selective split value {first_value:.6f}")
                if first_value > value:
                    data, value, segments = first_data, first_value, first_segments
            if value == NEG:
                raise ValueError(f"class {q}: mandatory streets cannot be covered")
        total += value
        parts.append((data, segments))
    return total, parts


def finish(problem: Problem, oracle: Oracle, routes: list[Route], dense: bool,
           log: list[str]) -> Evaluation:
    issues = assign_cleaning(problem, routes)
    if issues:
        log.extend(issues[:5])
    if dense:
        added = fill_spare_time(problem, oracle, routes)
        log.append(f"knapsack DP added {added} optional streets")
        assign_cleaning(problem, routes)
    fill_idle_vehicles(problem, oracle, routes)
    return evaluate(problem, routes)


def solve_simple(problem: Problem, oracle: Oracle | None = None) -> SimpleResult:
    started = perf_counter()
    log: list[str] = []
    oracle = oracle or Oracle(problem)
    selection = select_streets(problem, oracle)
    largest = max(problem.capacities)
    too_heavy = [j for j in selection.mandatory if problem.requirement[j] > largest]
    if too_heavy:
        raise ValueError(f"no vehicle in the fleet can clean mandatory streets {too_heavy[:10]}")
    if selection.unreachable_mandatory:
        raise ValueError(f"mandatory streets unreachable within T: {selection.unreachable_mandatory[:10]}")
    dense = problem.num_junctions <= DENSE_LIMIT
    n_tasks = len(selection.mandatory) + len(selection.optional)
    log.append(f"tasks: {len(selection.mandatory)} mandatory + {len(selection.optional)} optional")

    if dense and n_tasks * problem.num_vehicles <= ORDERED_CELLS:
        mandatory_only = Selection(selection.mandatory, [], [])
        plans = [
            ("class-ordered tour (M+O)", concatenate(problem, oracle, list(
                _class_tours(problem, oracle, selection, dense).values()))),
            ("nearest-neighbour tour (M+O)", build_tour(
                problem, oracle, selection.mandatory + selection.optional, dense)),
            ("class-ordered tour (M only)", concatenate(problem, oracle, list(
                _class_tours(problem, oracle, mandatory_only, dense).values()))),
            ("nearest-neighbour tour (M only)", build_tour(
                problem, oracle, selection.mandatory, dense)),
        ]
        best = None
        for label, tour in plans:
            value, parts = plan_ordered(problem, oracle, tour)
            if value == NEG:
                log.append(f"{label}: no feasible split")
                continue
            plan_log: list[str] = []
            routes, services = routes_from_segments(problem, oracle, parts)
            evaluation = finish(problem, oracle, routes, dense, plan_log)
            log.append(f"{label}: split {(1 - problem.alpha) + value:.6f} -> "
                       f"final {evaluation.score:.6f} ({plan_log[-1] if plan_log else ''})")
            if evaluation.valid and (best is None or evaluation.score > best[1].score):
                best = (routes, evaluation, services)
        if best is None:
            raise ValueError("no feasible split for any tour")
        routes, evaluation, services = best
    else:
        tours = _class_tours(problem, oracle, selection, dense)
        _, parts = plan_by_class(problem, oracle, tours, log, selection, dense)
        routes, services = routes_from_segments(problem, oracle, parts)
        evaluation = finish(problem, oracle, routes, dense, log)
    return SimpleResult(routes, evaluation, services, log, perf_counter() - started)


# ============================================================================
# dp/improve.py
#
# Local improvement of DP routes: Or-opt / 2-opt / flips + cheapest insertion.
#
# A route is a service sequence of tasks (oriented streets, see tour.py):
#
#     depot -> task 0 -> ... -> task n-1 -> depot   (shortest paths between tasks)
#
#     time = sum t(task) + sum d(end(task h), start(task h+1)) + depot legs.
#
# The Split DP fixes which tasks a vehicle serves; the order inside a route comes
# from the giant tour and contains avoidable deadheading. Here every route is
#
#   1. shortened by local search (first improvement until no move helps):
#        * Or-opt  : move a chain of 1-3 consecutive tasks elsewhere (optionally reversed)
#        * 2-opt   : reverse a block of two-way tasks (each task flips orientation)
#        * flip    : serve a two-way street in the other direction
#   2. extended by cheapest insertion: unserved streets with delta > 0 are inserted
#      where they add least time, best delta / added-time first, while the route
#      stays within T. Then step 1 runs again.
#   3. relocated between vehicles: a task moves to the route where it costs least
#      (only if that saves total time and loses no score); the freed time goes back
#      to step 2. The best evaluated state is kept.
#
# Distance rows come from the memoized oracle, so every d(u, v) is a list lookup.
# ============================================================================

class Sequencer:
    def __init__(self, problem: Problem, oracle: Oracle) -> None:
        self.problem = problem
        self.oracle = oracle
        self.depot = problem.depot
        self.rows: dict[int, list[int]] = {}

    def row(self, u: int) -> list[int]:
        r = self.rows.get(u)
        if r is None:
            r = self.rows[u] = (self.oracle.from_depot[0] if u == self.depot
                                else self.oracle.dist_row(u))
        return r

    # -- helpers ----------------------------------------------------------
    def nodes(self, seq: list[int]) -> tuple[list[int], list[int]]:
        p = self.problem
        return [start(p, o) for o in seq], [end(p, o) for o in seq]

    def duration(self, seq: list[int]) -> int:
        p, depot = self.problem, self.depot
        total, cur = 0, depot
        for o in seq:
            total += self.row(cur)[start(p, o)] + p.time[o >> 1]
            cur = end(p, o)
        return total + self.row(cur)[depot]

    def chain_cost(self, chain: list[int]) -> int:
        """Service + internal legs of a chain (without its two outer legs)."""
        p = self.problem
        total = 0
        for h, o in enumerate(chain):
            total += p.time[o >> 1]
            if h:
                total += self.row(end(p, chain[h - 1]))[start(p, o)]
        return total

    def two_way(self, o: int) -> bool:
        return self.problem.direction[o >> 1] == 2

    # -- local search -----------------------------------------------------
    def improve(self, seq: list[int], max_block: int = 40) -> list[int]:
        seq = list(seq)
        improved = True
        while improved:
            improved = (self._flip(seq) or self._or_opt(seq)
                        or self._two_opt(seq, max_block))
        return seq

    def _ends(self, seq):
        """prev_end(h) and next_start(h) helpers with the depot at both ends."""
        s_nodes, e_nodes = self.nodes(seq)
        depot = self.depot
        return ([depot] + e_nodes), (s_nodes + [depot])  # E[h] = end before h, S[h] = start at h

    def _flip(self, seq: list[int]) -> bool:
        p, changed = self.problem, False
        E, S = self._ends(seq)
        for h, o in enumerate(seq):
            if not self.two_way(o):
                continue
            a, b = E[h], S[h + 1]
            old = self.row(a)[start(p, o)] + self.row(end(p, o))[b]
            f = o ^ 1
            new = self.row(a)[start(p, f)] + self.row(end(p, f))[b]
            if new < old:
                seq[h] = f
                E[h + 1], S[h] = end(p, f), start(p, f)
                changed = True
        return changed

    def _or_opt(self, seq: list[int]) -> bool:
        p = self.problem
        n = len(seq)
        E, S = self._ends(seq)   # seq does not change until a move is applied (return)
        for length in (1, 2, 3):
            for i in range(0, n - length + 1):
                chain = seq[i:i + length]
                before, after = E[i], S[i + length]
                c_start, c_end = start(p, chain[0]), end(p, chain[-1])
                gain = (self.row(before)[c_start] + self.row(c_end)[after]
                        - self.row(before)[after])
                if gain <= 0:
                    continue
                variants = [(chain, c_start, c_end, 0)]
                if all(self.two_way(o) for o in chain):
                    rev = [o ^ 1 for o in reversed(chain)]
                    variants.append((rev, start(p, rev[0]), end(p, rev[-1]),
                                     self.chain_cost(rev) - self.chain_cost(chain)))
                rest = seq[:i] + seq[i + length:]
                rE = [self.depot] + [end(p, o) for o in rest]
                rS = [start(p, o) for o in rest] + [self.depot]
                best = None
                for j in range(len(rest) + 1):
                    if j == i:
                        continue  # original position
                    a, b = rE[j], rS[j]
                    base = self.row(a)[b]
                    for var, vs, ve, extra in variants:
                        cost = self.row(a)[vs] + self.row(ve)[b] - base + extra
                        if cost < gain and (best is None or cost < best[0]):
                            best = (cost, j, var)
                if best is not None:
                    _, j, var = best
                    seq[:] = rest[:j] + var + rest[j:]
                    return True
        return False

    def _two_opt(self, seq: list[int], max_block: int) -> bool:
        p = self.problem
        n = len(seq)
        E, S = self._ends(seq)
        for i in range(n):
            if not self.two_way(seq[i]):
                continue
            for k in range(i + 1, min(n, i + max_block)):
                if not self.two_way(seq[k]):
                    break
                block = seq[i:k + 1]
                rev = [o ^ 1 for o in reversed(block)]
                a, b = E[i], S[k + 1]
                old = (self.row(a)[start(p, block[0])] + self.chain_cost(block)
                       + self.row(end(p, block[-1]))[b])
                new = (self.row(a)[start(p, rev[0])] + self.chain_cost(rev)
                       + self.row(end(p, rev[-1]))[b])
                if new < old:
                    seq[i:k + 1] = rev
                    return True
        return False

    # -- moves between routes ---------------------------------------------
    def relocate(self, seqs: list[list[int]], capacities: list[int]) -> int:
        """Move single tasks to another vehicle when it saves total time.

        A task leaves route A (saving `gain` seconds) and is inserted where it
        costs least in route B (`cost` seconds, B must stay within T and be able
        to clean it without losing score). Accepted when cost < gain; the time
        freed in A is later used by cheapest insertion. Returns number of moves.
        """
        p = self.problem
        T = p.time_limit
        durations = [self.duration(s) for s in seqs]
        moves = 0
        for a in range(len(seqs)):
            h = 0
            while h < len(seqs[a]):
                seq_a = seqs[a]
                o = seq_a[h]
                j = o >> 1
                prev_end = self.depot if h == 0 else end(p, seq_a[h - 1])
                next_start = self.depot if h == len(seq_a) - 1 else start(p, seq_a[h + 1])
                gain = (self.row(prev_end)[start(p, o)] + p.time[j]
                        + self.row(end(p, o))[next_start] - self.row(prev_end)[next_start])
                d_a = p.delta(j, capacities[a])
                best = None
                for b in range(len(seqs)):
                    if b == a:
                        continue
                    d_b = p.delta(j, capacities[b])
                    if d_b is None or (d_a is not None and d_b < d_a - 1e-15):
                        continue
                    slack = T - durations[b]
                    E, S = self._ends(seqs[b])
                    for oo in orientations(p, j):
                        so, eo = start(p, oo), end(p, oo)
                        row_e = self.row(eo)
                        for k in range(len(seqs[b]) + 1):
                            ra = self.row(E[k])
                            if ra[so] >= INF or row_e[S[k]] >= INF:
                                continue
                            cost = ra[so] + p.time[j] + row_e[S[k]] - ra[S[k]]
                            if cost <= slack and cost < gain and (best is None or cost < best[0]):
                                best = (cost, b, k, oo)
                if best is None:
                    h += 1
                    continue
                cost, b, k, oo = best
                del seq_a[h]
                seqs[b].insert(k, oo)
                durations[a] -= gain
                durations[b] += cost
                moves += 1
        return moves

    # -- cheapest insertion -----------------------------------------------
    def insert(self, seq: list[int], capacity: int, candidates: set[int]) -> list[int]:
        """Insert streets from `candidates` (removed when used) while time allows."""
        p = self.problem
        T = p.time_limit
        seq = list(seq)
        duration = self.duration(seq)
        options = {j: [o for o in orientations(p, j)] for j in sorted(candidates)
                   if (d := p.delta(j, capacity)) is not None and d > 0}
        while options:
            slack = T - duration
            if slack < 0:
                break
            E, S = self._ends(seq)
            best = None
            for j, oids in options.items():
                value = p.delta(j, capacity)
                t = p.time[j]
                for o in oids:
                    so, eo = start(p, o), end(p, o)
                    row_e = self.row(eo)
                    for h in range(len(seq) + 1):
                        a, b = E[h], S[h]
                        ra = self.row(a)
                        to_s = ra[so]
                        if to_s >= INF or row_e[b] >= INF:
                            continue
                        added = to_s + t + row_e[b] - ra[b]
                        if added <= slack:
                            ratio = value / max(1, added)
                            if best is None or ratio > best[0]:
                                best = (ratio, added, j, o, h)
            if best is None:
                break
            _, added, j, o, h = best
            seq.insert(h, o)
            duration += added
            del options[j]
            candidates.discard(j)
        return seq


# ============================================================================
# dp/memo.py
#
# Solution B (detyra 13): Dynamic Programming with Memoization.
#
# Improvement of Solution A (`dp-simple`, simple.py). Solution A fills its DP
# tables bottom-up and recomputes everything for each of the 4 plans it tries.
# This solver stores the results of earlier computations and reuses them:
#
#   1. Top-down Split DP with a memo table.
#          P(k, i) = best value covering tour prefix 0..i-1 with vehicles 1..k
#      is a recursive function; every state (k, i) is computed once and then read
#      from the memo. Only states reachable from P(K, n) are ever evaluated.
#
#   2. Memoized range maximum (sparse table built on demand).
#      The Split transition needs max_{s in [lo, i-1]} (P(k-1, s) - V_q[s]).
#      ST(k, j, s) = max over the 2^j positions starting at s is memoized with
#          ST(k, j, s) = max(ST(k, j-1, s), ST(k, j-1, s + 2^(j-1))),
#      so each window maximum costs two memo lookups instead of a scan.
#
#   3. Memo shared between plans (across the whole run):
#        * delta(j, q) scores           key (street, capacity)
#        * giant tours                  key (streets, construction rule)
#        * Split results                key (tour tasks, fleet order)
#        * finished plans (routes, score) key (served tasks of every vehicle)
#      Different tours / fleet orders often lead to the same routes; the second
#      time the expensive route building + knapsack DP is skipped.
#
# Because repeated work is free, the solver explores many more plans than
# Solution A: every order of the vehicle classes x several nearest-neighbour
# variants x matching fleet orders (hundreds of Split runs instead of 4). Each
# per-class tour is built once and reused by every permutation. Solution A's
# plans are always included, so the search covers everything Solution A tries.
#
#   4. Route-level DPs on the 10 best plans (route_dp.py):
#        * windowed Held-Karp, f(mask, last) over subsets of 6 consecutive tasks,
#          memoized under (entry node, exit node, streets) - repeated windows in
#          later sweeps and in other plans are read from the memo (60-76% hits);
#        * multiple-choice knapsack DP that inserts optional streets into the
#          gaps between served tasks within the remaining time.
#
# This module is DP + memoization only. The extension with local search (not part
# of task 13) is `memo_ls.py`, registered separately as `dp-memo-ls`.
#
# Large networks (above DENSE_LIMIT junctions or ORDERED_CELLS) use Solution A's
# class mode with the memoized delta; on the city instances it already reaches
# score 1.0.
# ============================================================================

@dataclass
class Memo:
    """A dictionary of stored results with hit / miss counters."""
    name: str
    store: dict = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    def get(self, key, compute):
        try:
            value = self.store[key]
        except KeyError:
            self.misses += 1
            value = self.store[key] = compute()
            return value
        self.hits += 1
        return value

    def report(self) -> str:
        total = self.hits + self.misses
        rate = 100.0 * self.hits / total if total else 0.0
        return f"{self.name}: {len(self.store)} stored, {self.hits} hits / {total} lookups ({rate:.1f}%)"


@dataclass
class Stats:
    split_states: int = 0       # P(k, i) states computed by the top-down Split
    split_hits: int = 0         # P(k, i) reads answered from the memo
    table_states: int = 0       # states a full bottom-up table would fill (sum of n * K)
    rmq_states: int = 0
    rmq_hits: int = 0
    plans: int = 0
    log: list[str] = field(default_factory=list)


class MemoProblem(Problem):
    """Problem whose delta(j, q) results are memoized."""

    _delta_memo: Memo

    def delta(self, j: int, capacity: int) -> float | None:
        memo = self._delta_memo
        key = (j, capacity)
        try:
            value = memo.store[key]
        except KeyError:
            memo.misses += 1
            value = memo.store[key] = Problem.delta(self, j, capacity)
            return value
        memo.hits += 1
        return value


def memo_problem(problem: Problem) -> MemoProblem:
    problem.__class__ = MemoProblem
    problem._delta_memo = Memo("delta(j, q)")
    return problem


def split_memo(data: SplitData, capacities: list[int], stats: Stats) -> tuple[float, list[Segment]]:
    """Selective Split (same recurrence as split.split_ordered), top-down with memoization.

        P(0, i) = 0 if the prefix 0..i-1 has no mandatory task, else -inf
        P(k, 0) = P(k-1, 0)
        P(k, i) = max( P(k-1, i),                                  vehicle k unused
                       P(k, i-1)            if task i-1 optional,  task skipped
                       V_q[i] + max_{s in [lo(i-1), i-1]} (P(k-1, s) - V_q[s]) )
    """
    n, K = data.n, len(capacities)
    values = [data.values(q) for q in capacities]
    windows = [data.window(q) for q in capacities]
    mandatory = data.mandatory
    P: dict[tuple[int, int], tuple[float, int]] = {}    # (k, i) -> (value, choice)
    ST: dict[tuple[int, int, int], tuple[float, int]] = {}  # (k, j, s) -> (max key, argmax)
    counters = [0, 0, 0, 0]  # P computed, P hits, ST computed, ST hits

    def best(k: int, i: int) -> float:
        key = (k, i)
        stored = P.get(key)
        if stored is not None:
            counters[1] += 1
            return stored[0]
        counters[0] += 1
        if k == 0:
            result = (NEG if data.prefix_has_mandatory(i) else 0.0, -1)
        elif i == 0:
            result = (best(k - 1, 0), -1)
        else:
            value, how = best(k - 1, i), -1
            if not mandatory[i - 1]:
                skip = best(k, i - 1)
                if skip > value:
                    value, how = skip, -2
            lo = windows[k - 1][i - 1]
            if lo <= i - 1:
                key_max, s = window_max(k, lo, i - 1)
                if key_max > NEG:
                    route = values[k - 1][i] + key_max
                    if route > value:
                        value, how = route, s
            result = (value, how)
        P[key] = result
        return result[0]

    def table(k: int, j: int, s: int) -> tuple[float, int]:
        """max of P(k-1, x) - V_q[x] for x in [s, s + 2^j), memoized."""
        key = (k, j, s)
        stored = ST.get(key)
        if stored is not None:
            counters[3] += 1
            return stored
        counters[2] += 1
        if j == 0:
            p = best(k - 1, s)
            result = (p - values[k - 1][s] if p > NEG else NEG, s)
        else:
            half = 1 << (j - 1)
            left, right = table(k, j - 1, s), table(k, j - 1, s + half)
            result = right if right[0] >= left[0] else left
        ST[key] = result
        return result

    def window_max(k: int, lo: int, hi: int) -> tuple[float, int]:
        j = (hi - lo + 1).bit_length() - 1
        left, right = table(k, j, lo), table(k, j, hi - (1 << j) + 1)
        return right if right[0] >= left[0] else left

    # Fill the memo in a cheap order first (keeps recursion shallow), then ask
    # for the answer; every state is still computed at most once.
    for k in range(K + 1):
        for i in range(0, n + 1, 64):
            best(k, i)
    total = best(K, n)

    stats.split_states += counters[0]
    stats.split_hits += counters[1]
    stats.rmq_states += counters[2]
    stats.rmq_hits += counters[3]
    stats.table_states += (n + 1) * (K + 1)
    if total == NEG:
        return NEG, []
    segments: list[Segment] = []
    i, k = n, K
    while i > 0 and k > 0:
        how = P[(k, i)][1]
        if how == -1:
            k -= 1
        elif how == -2:
            i -= 1
        else:
            segments.append(Segment(capacities[k - 1], how, i - 1))
            i, k = how, k - 1
    segments.reverse()
    return total, segments


def _with_deep_stack(function, *args):
    """Run a deeply recursive function in a thread with a large stack."""
    result: list = []
    error: list = []

    def target():
        try:
            result.append(function(*args))
        except BaseException as exc:  # re-raised in the caller
            error.append(exc)

    old_limit = sys.getrecursionlimit()
    old_size = threading.stack_size()
    sys.setrecursionlimit(max(old_limit, 1_000_000))
    for megabytes in (256, 128, 64):
        try:
            threading.stack_size(megabytes * 1024 * 1024)
            break
        except ValueError:
            continue
    try:
        worker = threading.Thread(target=target)
        worker.start()
        worker.join()
    finally:
        threading.stack_size(old_size)
        sys.setrecursionlimit(old_limit)
    if error:
        raise error[0]
    return result[0]


@dataclass
class MemoResult:
    routes: list[Route]
    evaluation: Evaluation
    log: list[str]
    seconds: float
    memos: list[Memo]
    stats: Stats


class MemoSolver:
    def __init__(self, problem: Problem) -> None:
        self.problem = memo_problem(problem)
        self.oracle = Oracle(problem)
        self.dense = problem.num_junctions <= DENSE_LIMIT
        self.stats = Stats()
        self.tours = Memo("giant tours")
        self.splits = Memo("Split results")
        self.plans = Memo("finished plans")
        self.refinements = Memo("route-DP refined plans")
        self.route_dp = RouteDP(self.problem, self.oracle, window=6)
        self.refine_top = 10
        self.insert_rounds = 6

    # -- memoized building blocks ------------------------------------------
    def tour(self, rule: str, streets: list[int], param: int = 0) -> Tour:
        problem, oracle = self.problem, self.oracle

        def build() -> Tour:
            if rule == "nn":
                return build_tour(problem, oracle, streets, self.dense)
            if rule == "nn-second":
                return make_tour(problem, oracle,
                                 nearest_neighbor(problem, oracle, streets, second_every=param))
            raise ValueError(rule)
        return self.tours.get((rule, param, tuple(streets)), build)

    def groups(self, streets: list[int]) -> dict[int, list[int]]:
        groups: dict[int, list[int]] = {}
        for j in streets:
            groups.setdefault(class_of(self.problem, j), []).append(j)
        return groups

    def class_tour(self, selection: Selection, descending: bool, param: int = 0,
                   order: tuple[int, ...] | None = None) -> Tour:
        groups = self.groups(selection.mandatory + selection.optional)
        rule = "nn-second" if param else "nn"
        if order is None:
            order = tuple(sorted(groups, reverse=descending))
        parts = [self.tour(rule, groups[q], param) for q in order if q in groups]
        return concatenate(self.problem, self.oracle, parts)

    def split(self, tour: Tour, capacities: list[int]):
        def compute():
            data = SplitData(self.problem, self.oracle, tour)
            value, segments = split_memo(data, capacities, self.stats)
            return value, data, segments
        return self.splits.get((tuple(tour.tasks), tuple(capacities)), compute)

    @staticmethod
    def signature(data: SplitData, segments: list[Segment]) -> tuple:
        return tuple(sorted((seg.capacity, tuple(data.tour.tasks[seg.first:seg.last + 1]))
                            for seg in segments))

    def plan(self, data: SplitData, segments: list[Segment]):
        """Routes + knapsack DP + evaluation, memoized on what each vehicle serves."""
        def compute():
            self.stats.plans += 1
            routes, _ = routes_from_segments(self.problem, self.oracle, [(data, segments)])
            evaluation = finish(self.problem, self.oracle, routes, self.dense, [])
            return routes, evaluation
        return self.plans.get(self.signature(data, segments), compute)

    # -- search -----------------------------------------------------------
    def candidate_tours(self, selection: Selection):
        problem = self.problem
        mandatory_only = Selection(selection.mandatory, [], [])
        everything = selection.mandatory + selection.optional
        yield "class-ordered (M+O)", self.class_tour(selection, True)
        yield "nearest-neighbour (M+O)", self.tour("nn", everything)
        yield "class-ordered (M only)", self.class_tour(mandatory_only, True)
        yield "nearest-neighbour (M only)", self.tour("nn", selection.mandatory)
        yield "class-ascending (M+O)", self.class_tour(selection, False)
        yield "class-ascending (M only)", self.class_tour(mandatory_only, False)
        mandatory_first = concatenate(problem, self.oracle, [
            self.tour("nn", selection.mandatory), self.tour("nn", selection.optional)])
        yield "mandatory-first (M, then O)", mandatory_first
        # Every order of the vehicle classes x several nearest-neighbour variants.
        # The per-class tours are memoized, so each permutation only concatenates
        # tours that were already built.
        classes = sorted(self.groups(selection.mandatory))
        for k in (0, 2, 3, 4, 5, 7):
            for order in permutations(classes):
                names = ",".join(str(q) for q in order)
                yield f"classes {names} nn-{k} (M only)", self.class_tour(mandatory_only, True, k, order)
                yield f"classes {names} nn-{k} (M+O)", self.class_tour(selection, True, k, order)

    def fleet_orders(self) -> list[tuple[str, list[int]]]:
        caps = self.problem.capacities
        orders = [("L,M,S", sorted(caps, reverse=True)), ("S,M,L", sorted(caps)), ("as given", list(caps))]
        for order in permutations(sorted(set(caps))):
            rank = {q: r for r, q in enumerate(order)}
            orders.append((",".join(map(str, order)), sorted(caps, key=lambda q: rank[q])))
        unique, seen = [], set()
        for label, order in orders:
            if tuple(order) not in seen:
                seen.add(tuple(order))
                unique.append((label, order))
        return unique

    def solve(self) -> MemoResult:
        started = perf_counter()
        problem, oracle, log = self.problem, self.oracle, self.stats.log
        selection = select_streets(problem, oracle)
        largest = max(problem.capacities)
        too_heavy = [j for j in selection.mandatory if problem.requirement[j] > largest]
        if too_heavy:
            raise ValueError(f"no vehicle in the fleet can clean mandatory streets {too_heavy[:10]}")
        if selection.unreachable_mandatory:
            raise ValueError(f"mandatory streets unreachable within T: {selection.unreachable_mandatory[:10]}")
        n_tasks = len(selection.mandatory) + len(selection.optional)
        log.append(f"tasks: {len(selection.mandatory)} mandatory + {len(selection.optional)} optional")

        if self.dense and n_tasks * problem.num_vehicles <= ORDERED_CELLS:
            best = None
            pool: dict[tuple, tuple] = {}   # distinct DP plans -> (score, data, segments, label)
            for label, tour in self.candidate_tours(selection):
                for fleet_label, capacities in self.fleet_orders():
                    value, data, segments = self.split(tour, capacities)
                    if value == NEG:
                        continue
                    routes, evaluation = self.plan(data, segments)
                    if not evaluation.valid:
                        continue
                    pool.setdefault(self.signature(data, segments),
                                    (evaluation.score, data, segments, f"{label}, fleet {fleet_label}"))
                    if best is None or evaluation.score > best[1].score + 1e-12:
                        best = (routes, evaluation)
                        log.append(f"new best {evaluation.score:.6f}: {label}, fleet {fleet_label}")
            if best is None:
                raise ValueError("no feasible split for any tour")
            log.append(f"DP phase best {best[1].score:.6f} from {len(pool)} distinct plans")
            routes, evaluation = self.after_dp(pool, best)
        else:
            # Large networks: Solution A's class mode (already optimal score on the
            # repository's city instances), run with the memoized delta / oracle.
            tours = _class_tours(problem, oracle, selection, self.dense)
            _, parts = plan_by_class(problem, oracle, tours, log, selection, self.dense)
            routes, _ = routes_from_segments(problem, oracle, parts)
            evaluation = finish(problem, oracle, routes, self.dense, log)
        memos = [problem._delta_memo, *self.memos()]
        return MemoResult(routes, evaluation, log, perf_counter() - started, memos, self.stats)

    def after_dp(self, pool: dict[tuple, tuple], best: tuple) -> tuple:
        """Refine the best DP plans with the route-level DPs of route_dp.py
        (windowed Held-Karp + multiple-choice knapsack insertion), memoized."""
        log = self.stats.log
        top = sorted(pool.values(), key=lambda x: -x[0])[:self.refine_top]
        for score, data, segments, label in top:
            if best[1].score >= 1.0 - 1e-12:
                break
            routes, evaluation = self.refined(data, segments)
            if evaluation.valid and evaluation.score > best[1].score + 1e-12:
                best = (routes, evaluation)
                log.append(f"new best {evaluation.score:.6f}: route DP on {label} (Split {score:.6f})")
        return best

    def refined(self, data: SplitData, segments: list[Segment]):
        problem, oracle, rdp = self.problem, self.oracle, self.route_dp

        def compute():
            seqs: list[list[int]] = [[] for _ in range(problem.num_vehicles)]
            for vehicle, seg in vehicles_for(problem, segments):
                seqs[vehicle] = list(data.tour.tasks[seg.first:seg.last + 1])
            seqs = [rdp.reorder(s) for s in seqs]
            order = sorted(range(problem.num_vehicles), key=lambda v: (problem.capacities[v], v))
            for _ in range(self.insert_rounds):
                routes = [route_from_tasks(problem, oracle, v, s) for v, s in enumerate(seqs)]
                traversed = {j for r in routes for j in r.streets}
                candidates = {j for j in range(problem.num_streets)
                              if problem.category[j] != "C" and j not in traversed}
                before = sum(len(s) for s in seqs)
                for v in order:
                    seqs[v] = rdp.reorder(rdp.insert(seqs[v], problem.capacities[v], candidates))
                if sum(len(s) for s in seqs) == before:
                    break
            routes = [route_from_tasks(problem, oracle, v, s) for v, s in enumerate(seqs)]
            return routes, finish(problem, oracle, routes, self.dense, [])
        return self.refinements.get(self.signature(data, segments), compute)

    def memos(self) -> list[Memo]:
        hk = Memo("Held-Karp windows", self.route_dp.memo, self.route_dp.hits, self.route_dp.misses)
        return [self.tours, self.splits, self.plans, self.refinements, hk]


def solve_memo(problem: Problem, solver_class: type = MemoSolver) -> MemoResult:
    return _with_deep_stack(lambda: solver_class(problem).solve())


# ============================================================================
# dp/memo_ls.py
#
# Extension of Solution B: memoized DP (memo.py) + local search (improve.py).
#
# NOT part of task 13 itself; it is kept separate so that the effect of
# memoization (`dp-memo`) and the effect of local search (`dp-memo-ls`) can be
# compared. Every distinct plan found by the memoized DP is post-optimised:
#
#   * Or-opt / 2-opt / orientation flips remove deadheading inside each route;
#   * cheapest insertion spends the freed time on further optional streets;
#   * relocation moves tasks between vehicles when it saves total time.
#
# The improved result of each plan is stored in a memo like everything else.
# ============================================================================

class MemoLocalSearchSolver(MemoSolver):
    def __init__(self, problem) -> None:
        super().__init__(problem)
        self.improvements = Memo("improved plans")
        self.sequencer = Sequencer(self.problem, self.oracle)
        self.improve_top: int | None = None   # None = improve every distinct DP plan
        self.relocate_rounds = 5

    def memos(self) -> list[Memo]:
        return super().memos() + [self.improvements]

    def after_dp(self, pool: dict[tuple, tuple], best: tuple) -> tuple:
        # Start from dp-memo's own result (route-level DPs), so the extension
        # can never return a worse plan than dp-memo itself.
        best = super().after_dp(pool, best)
        log = self.stats.log
        top = sorted(pool.values(), key=lambda x: -x[0])[:self.improve_top]
        for score, data, segments, label in top:
            if best[1].score >= 1.0 - 1e-12:
                break  # already the maximum possible score
            routes, evaluation = self.improved(data, segments)
            if evaluation.valid and evaluation.score > best[1].score + 1e-12:
                best = (routes, evaluation)
                log.append(f"new best {evaluation.score:.6f}: improved {label} (DP {score:.6f})")
        return best

    def improved(self, data: SplitData, segments: list[Segment]):
        """Local search + cheapest insertion + relocation on one DP plan (memoized)."""
        problem, oracle, seqr = self.problem, self.oracle, self.sequencer

        def compute():
            seqs: list[list[int]] = [[] for _ in range(problem.num_vehicles)]
            for vehicle, seg in vehicles_for(problem, segments):
                seqs[vehicle] = list(data.tour.tasks[seg.first:seg.last + 1])
            seqs = [seqr.improve(s) for s in seqs]
            order = sorted(range(problem.num_vehicles), key=lambda v: (problem.capacities[v], v))

            def fill() -> None:
                for _ in range(2):
                    routes = [route_from_tasks(problem, oracle, v, s) for v, s in enumerate(seqs)]
                    traversed = {j for r in routes for j in r.streets}
                    candidates = {j for j in range(problem.num_streets)
                                  if problem.category[j] != "C" and j not in traversed}
                    for v in order:
                        seqs[v] = seqr.improve(seqr.insert(seqs[v], problem.capacities[v], candidates))

            def evaluate_now():
                routes = [route_from_tasks(problem, oracle, v, s) for v, s in enumerate(seqs)]
                return routes, finish(problem, oracle, routes, self.dense, [])

            fill()
            best = evaluate_now()
            # Moves between vehicles: relocate tasks where they cost least, then
            # spend the freed time on new streets; keep the best evaluated state.
            for _ in range(self.relocate_rounds):
                if not seqr.relocate(seqs, problem.capacities):
                    break
                seqs[:] = [seqr.improve(s) for s in seqs]
                fill()
                current = evaluate_now()
                if current[1].valid and current[1].score > best[1].score + 1e-12:
                    best = current
            return best
        return self.improvements.get(self.signature(data, segments), compute)


# ============================================================================
# universal.py
#
# Deterministic CLIPP solver with exact score bounds and exhaustive search.
#
# No random choices or wall-clock limits are used. Construction and local search
# provide incumbents. An integer upper bound certifies an incumbent when possible.
# Otherwise a branch-and-bound search seeded with the incumbent runs under a
# deterministic node budget, so the solver always terminates and the result does
# not depend on machine speed.
#
# Run `python street_cleaning.py INSTANCE`.
# The report indicates whether a bound or exhaustive search proved optimality.
#
# For n useful streets and C vehicles, the worst case includes all assignments,
# orders and orientations, with time exponential or worse in n. The dominance
# cache is bounded and may evict states. Eviction can repeat work but cannot
# change the result. Travel times must be nonnegative and alpha must be in [0, 1].
#
# The solver first checks reachability and computes an integer upper bound using
# service time and fractional knapsack. Small instances use exhaustive search,
# undirected trees use subtree knapsack, independent depot branches use subset
# tours and Pareto knapsack, and moderate instances use Held-Karp tours and a
# fleet partition DP. The remaining instances
# use deterministic constructions and local improvements to seed the bounded
# search. These stages include tour splitting, insertion, route improvement,
# capacity exchanges, 2-opt*, block removal and reinsertion, and exact
# optimisation of small windows.
#
# Only an attained upper bound, an exact DP, or a completed search certifies
# optimality. Impossible mandatory streets are reported explicitly.
# ============================================================================

EPS = 1e-12


SMALL_EXACT_TASKS = 10


DOMINANCE_CACHE = 120_000  # eviction only repeats work and never removes a solution


POLISH_ROUNDS = 8            # work cap (not a time cap) for the polish loop


SWAP_TASK_LIMIT = 1500       # pairwise exchange is quadratic


POLISH_JUNCTIONS = 5000      # Sequencer keeps distance rows: memory ~ junctions^2


LAZY_CHILDREN_TASKS = 256    # avoid retaining sorted child lists on deep searches


POLISH_STARTS = 2            # constructive placements that are polished


REFILL_POOL = 800            # best-ratio optional streets considered per vehicle refill


LS_WORK = 40_000_000         # work cap of one local-search call (moves x length^2)


MEMO_CELLS = 8_000           # tasks * vehicles cap for the (expensive) memoised DP


BRANCH_SIZE = 10             # maximum useful streets in an independent depot branch


BRANCH_WORK = 4_000_000     # abort this method and fall back if its work is excessive


BRANCH_TASKS = 512


BRANCH_LABELS = 50_000      # maximum two-vehicle labels before dominance pruning


BRANCH_HISTORY = 200_000    # maximum retained labels for reconstruction


TREE_NODES = 20_000         # limit on the rooted tree representation


TREE_WORK = 4_000_000       # maximum tree knapsack combinations


TREE_HISTORY = 200_000     # maximum retained tree knapsack labels


SUBSET_TASKS = 15           # dense Held-Karp table size grows exponentially


SUBSET_WORK = 4_000_000     # maximum estimated fleet partition transitions


TRAVEL_BOUND_TASKS = 12      # minimum tasks before building travel bounds


TRAVEL_BOUND_TASK_LIMIT = 5_000


TRAVEL_BOUND_NODES = 200_000


KNAPSACK_WORK = 2_000_000   # total dense relaxation updates


KNAPSACK_CAPACITY = 50_000


WINDOW_LENGTH = 5          # existing services re-optimised together


WINDOW_EXTRA = 4           # unassigned optional streets in each exact window


WINDOW_RUNS = 16           # deterministic limit on windows examined


LNS_TASK_LIMIT = 1500      # block LNS re-inserts over the whole fleet
FEAS_PASSES = 400          # overtime-search passes for tight instances (work cap)
OVERTIME_BLOCKS = (1, 2, 3, 4, 6, 8, 12)  # block sizes moved between vehicles
RUIN_SIZES = (4, 8, 12, 20, 30)# tasks removed around each seed by ruin and recreate


SEARCH_WORK = 8_000_000    # final branch and bound: nodes x tasks (work cap, not time)


SEARCH_NODES = 400_000


@dataclass
class Candidate:
    name: str
    routes: list[Route]
    evaluation: Evaluation
    value: int | None


@dataclass
class Report:
    upper_bound: float = 0.0
    best_name: str = ""
    best_score: float = 0.0
    valid: bool = False
    optimal: bool = False
    notes: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        gap = max(0.0, self.upper_bound - self.best_score)
        out = list(self.notes)
        out.append(f"universal: best={self.best_name} score={self.best_score:.6f} "
                   f"upper bound={self.upper_bound:.6f} gap={gap:.6f}"
                   + (" (provably optimal)" if self.optimal else ""))
        return out


last_report: Report | None = None


class ExactObjective:
    """The repository score as integer units, using the decimal input alpha.

    Every feasible plan cleans each street at most once. Its score is the
    constant `base` plus the sum of per-street gains, divided by `scale`.
    Keeping the units integral makes bound comparisons and proofs exact.
    """

    def __init__(self, problem: Problem) -> None:
        alpha = Fraction(str(problem.alpha))
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        if any(t < 0 for t in problem.time) or any(l < 0 for l in problem.length):
            raise ValueError("street times and lengths must be nonnegative")
        eligible = [j for j, c in enumerate(problem.category) if c in ("M", "O")]
        length = sum(problem.length[j] for j in eligible)
        waste = sum((30 - problem.requirement[j]) * problem.length[j] for j in eligible)
        # The /1000 in both the waste and its normalizer cancels.
        l_factor, w_factor = length or 1, waste if waste > 0 else 1
        self.scale = alpha.denominator * l_factor * w_factor
        self.base = (alpha.denominator - alpha.numerator) * l_factor * w_factor
        coverage = alpha.numerator * w_factor if length else 0
        penalty = (alpha.denominator - alpha.numerator) * l_factor if waste > 0 else 0
        self.values: dict[int, list[int | None]] = {}
        for q in sorted(set(problem.capacities)):
            self.values[q] = [
                problem.length[j] * (coverage - penalty * (q - problem.requirement[j]))
                if problem.category[j] in ("M", "O") and q >= problem.requirement[j]
                else None for j in range(problem.num_streets)
            ]
        self.best = []
        for j in range(problem.num_streets):
            possible = [row[j] for row in self.values.values() if row[j] is not None]
            self.best.append(max(possible) if possible else None)

    def score(self, value: int) -> float:
        return (self.base + value) / self.scale

    def route_value(self, routes: list[Route]) -> int:
        seen: set[int] = set()
        total = 0
        for route in routes:
            for j in route.cleaned:
                if j in seen or self.values[route.capacity][j] is None:
                    raise ValueError("a street was cleaned twice or by an incompatible vehicle")
                seen.add(j)
                total += self.values[route.capacity][j]
        return total

    def assign(self, problem: Problem, routes: list[Route]) -> None:
        """Choose the best compatible vehicle for each traversed street exactly."""
        owners: dict[int, tuple[int, int, int]] = {}
        for v, route in enumerate(routes):
            gains = self.values[route.capacity]
            for j in set(route.streets):
                gain = gains[j]
                if gain is None:
                    continue
                key = (gain, -route.capacity, -v)
                if j not in owners or key > owners[j]:
                    owners[j] = key
        for route in routes:
            route.cleaned = []
        for j, (gain, _, neg_v) in sorted(owners.items()):
            if problem.category[j] == "M" or gain > 0:
                routes[-neg_v].cleaned.append(j)

    def bound(self, problem: Problem, oracle: Oracle) -> int:
        """Admissible integer bound from service time and fractional knapsack.

        Deadheading and the individual vehicle time limits are relaxed. Streets
        unreachable on any single depot round trip cannot be serviced.
        """
        time_left = problem.num_vehicles * problem.time_limit
        value = 0
        optional = []
        for j, category in enumerate(problem.category):
            gain = self.best[j]
            if (category not in ("M", "O") or gain is None
                    or not any(servable(problem, oracle, o) for o in orientations(problem, j))):
                continue
            if category == "M":
                value += gain
                time_left -= problem.time[j]
            elif gain > 0:
                optional.append((gain, problem.time[j], j))
        time_left = max(0, time_left)
        if sum(t for _, t, _ in optional) <= time_left:
            return value + sum(g for g, _, _ in optional)
        # Fractional knapsack gives an upper bound. Flooring is safe because
        # all attainable objective values are integers in the same units.
        optional.sort(key=lambda item: (Fraction(item[0], item[1]) if item[1] else 0),
                      reverse=True)
        value += sum(g for g, t, _ in optional if t == 0)
        for gain, time, _ in optional:
            if not time:
                continue
            take = min(time, time_left)
            value += gain * take // time
            time_left -= take
            if time_left == 0:
                break
        return value


@dataclass
class SearchResult:
    sequences: list[list[int]] | None
    value: int | None
    proved: bool
    nodes: int


def _exact_tasks(problem: Problem, oracle: Oracle, objective: ExactObjective) -> list[int]:
    return [j for j, category in enumerate(problem.category)
            if category in ("M", "O") and objective.best[j] is not None
            and (category == "M" or objective.best[j] > 0)
            and any(servable(problem, oracle, o) for o in orientations(problem, j))]


def _mandatory_capacity_failure(problem: Problem) -> str | None:
    """Prove infeasibility when mandatory service alone exceeds fleet time."""
    mandatory = [j for j, c in enumerate(problem.category) if c == "M"]
    levels = [None, *sorted(set(problem.capacities))]
    for level in levels:
        streets = [j for j in mandatory if level is None or problem.requirement[j] > level]
        vehicles = sum(level is None or q > level for q in problem.capacities)
        if sum(problem.time[j] for j in streets) > vehicles * problem.time_limit:
            return (f"mandatory service time exceeds the capacity of {vehicles} eligible "
                    f"vehicle{'s' if vehicles != 1 else ''} for {len(streets)} streets")
    return None


def _infeasible_partial(problem: Problem, oracle: Oracle, excluded: set[int]) -> list[Route]:
    """Build a small diagnostic plan after infeasibility has been proved.

    Each assigned street uses its own depot round trip. Large infeasible inputs
    return idle routes so diagnostics cannot consume excessive resources.
    """
    mandatory = [j for j, c in enumerate(problem.category) if c == "M" and j not in excluded]
    trips = [[] for _ in problem.capacities]
    used = [0] * problem.num_vehicles
    if len(mandatory) <= 500 and problem.num_vehicles <= 64 and problem.num_junctions <= 5000:
        def solo(o: int) -> int:
            return (oracle.from_depot[0][start(problem, o)] + problem.time[o >> 1]
                    + oracle.to_depot[0][end(problem, o)])

        for j in sorted(mandatory, key=lambda j: (-problem.requirement[j],
                                                    min(map(solo, orientations(problem, j))), j)):
            cost, o = min((solo(o), o) for o in orientations(problem, j))
            choices = [(problem.time_limit - used[v] - cost, q, v)
                       for v, q in enumerate(problem.capacities)
                       if q >= problem.requirement[j] and used[v] + cost <= problem.time_limit]
            if choices:
                _, _, v = min(choices)
                trips[v].append(o)
                used[v] += cost
    routes = []
    for v, sequence in enumerate(trips):
        nodes, streets = [problem.depot], []
        for o in sequence:
            outward, out_edges = oracle.path(problem.depot, start(problem, o))
            home, home_edges = oracle.path_to_depot(end(problem, o))
            nodes.extend(outward[1:])
            streets.extend(out_edges)
            nodes.append(end(problem, o))
            streets.append(o >> 1)
            nodes.extend(home[1:])
            streets.extend(home_edges)
        routes.append(Route(v, problem.capacities[v], nodes, streets, []))
    fill_idle_vehicles(problem, oracle, routes)
    return routes


@dataclass(slots=True)
class _ServiceLink:
    task: int
    previous: "_ServiceLink | None"


@dataclass
class TravelBounds:
    local: list[tuple[int, int]]
    linked: list[tuple[int, int]]
    discounts: list[tuple[int, int]]


def _travel_weights(problem: Problem, oracle: Oracle, tasks: list[int]) -> TravelBounds | None:
    """Lower bounds on service plus incoming/outgoing travel for each task.

    The two closest distinct task labels at each junction suffice to exclude
    the task itself. Local weights allow the depot for every task. Linked
    weights allow a depot discount for at most one first or last task per
    vehicle. Incoming and outgoing bounds are valid independently.
    """
    if (not TRAVEL_BOUND_TASKS <= len(tasks) <= TRAVEL_BOUND_TASK_LIMIT
            or problem.num_junctions > TRAVEL_BOUND_NODES
            or problem.num_streets > 500_000):
        return None

    def nearest(reverse: bool):
        graph = oracle.net.rev if reverse else oracle.net.out
        settled = [[] for _ in range(problem.num_junctions)]
        heap = []
        for j in tasks:
            for o in orientations(problem, j):
                node = start(problem, o) if reverse else end(problem, o)
                heappush(heap, (0, j, node))
        while heap:
            distance, label, u = heappop(heap)
            labels = settled[u]
            if len(labels) == 2 or any(source == label for source, _ in labels):
                continue
            labels.append((label, distance))
            for v, time, _ in graph[u]:
                if len(settled[v]) < 2:
                    heappush(heap, (distance + time, label, v))
        return settled

    incoming, outgoing = nearest(False), nearest(True)

    def other_distance(labels, node: int, street: int) -> int:
        return next((distance for source, distance in labels[node] if source != street), INF)

    local, linked, discounts = [], [], []
    for j in tasks:
        choices = orientations(problem, j)
        before = min(other_distance(incoming, start(problem, o), j) for o in choices)
        after = min(other_distance(outgoing, end(problem, o), j) for o in choices)
        from_home = min(oracle.from_depot[0][start(problem, o)] for o in choices)
        to_home = min(oracle.to_depot[0][end(problem, o)] for o in choices)
        # A finite cap also handles tasks with no reachable neighbour.
        before, after = min(before, from_home + to_home), min(after, from_home + to_home)
        local.append((problem.time[j] + min(before, from_home),
                      problem.time[j] + min(after, to_home)))
        linked.append((problem.time[j] + before, problem.time[j] + after))
        discounts.append((max(0, before - from_home), max(0, after - to_home)))
    return TravelBounds(local, linked, discounts)


def _travel_variants(problem: Problem, tasks: list[int], bounds: TravelBounds) -> list[tuple[list[int], list[int]]]:
    """Return weights and prefix sums of the largest possible depot discounts."""
    variants = []
    for direction in range(2):
        local = [w[direction] for w in bounds.local]
        if any(w > problem.time[j] for j, w in zip(tasks, local)):
            variants.append((local, [0]))
        linked = [w[direction] for w in bounds.linked]
        discounts = sorted((d[direction] for d in bounds.discounts), reverse=True)
        if linked != local and any(discounts):
            prefix = [0]
            for discount in discounts:
                prefix.append(prefix[-1] + discount)
            variants.append((linked, prefix))
    return variants


def _fractional_gain(options: Iterable[tuple[int, int]], capacity: int) -> int:
    """Integer upper bound for a fractionally packed, ratio-sorted list."""
    total = 0
    for gain, weight in options:
        if weight <= capacity:
            total += gain
            capacity -= weight
        else:
            total += gain * capacity // weight
            break
    return total


def _variant_upper(problem: Problem, objective: ExactObjective, tasks: list[int],
                   costs: list[int], discounts: list[int]) -> int:
    capacity = (problem.num_vehicles * problem.time_limit
                + discounts[min(problem.num_vehicles, len(discounts) - 1)])
    value, optional = 0, []
    for j, cost in zip(tasks, costs):
        gain = objective.best[j]
        if problem.category[j] == "M":
            value += gain
            capacity -= cost
        elif gain > 0:
            optional.append((gain, cost))
    optional.sort(key=lambda x: (x[1] == 0, Fraction(x[0], x[1]) if x[1] else 0), reverse=True)
    return value + _fractional_gain(optional, max(0, capacity))


def _useful_travel_variant(problem: Problem, objective: ExactObjective, tasks: list[int],
                           weights: TravelBounds) -> tuple[list[int], list[int]] | None:
    """Select the strongest root bound to keep per-state work small.

    Omitting a bound only affects search speed. The service-time bound remains
    available when no travel bound improves it.
    """
    base = ([problem.time[j] for j in tasks], [0])
    best = _variant_upper(problem, objective, tasks, *base)
    chosen = None
    for variant in _travel_variants(problem, tasks, weights):
        bound = _variant_upper(problem, objective, tasks, *variant)
        if bound < best:
            best, chosen = bound, variant
    return chosen


def _travel_upper(problem: Problem, objective: ExactObjective, tasks: list[int],
                  weights: TravelBounds) -> int:
    variant = _useful_travel_variant(problem, objective, tasks, weights)
    if variant is None:
        return _variant_upper(problem, objective, tasks, [problem.time[j] for j in tasks], [0])
    return _variant_upper(problem, objective, tasks, *variant)


def _integer_upper(problem: Problem, objective: ExactObjective, tasks: list[int],
                   weights: TravelBounds | None) -> int | None:
    """Tighten the root bound with an exact 0/1 knapsack relaxation.

    Each feasible fleet plan satisfies the resource bound for every variant.
    Ignoring route and vehicle assignment constraints therefore gives an upper
    bound. A work limit only skips this relaxation.
    """
    if len(tasks) > TRAVEL_BOUND_TASK_LIMIT:
        return None
    variants = [([problem.time[j] for j in tasks], [0])]
    if weights is not None:
        chosen = _useful_travel_variant(problem, objective, tasks, weights)
        if chosen is not None:
            variants.insert(0, chosen)
    best, work = None, 0
    for costs, discounts in variants:
        capacity = (problem.num_vehicles * problem.time_limit
                    + discounts[min(problem.num_vehicles, len(discounts) - 1)])
        base, free, items = 0, 0, []
        for j, cost in zip(tasks, costs):
            gain = objective.best[j]
            if problem.category[j] == "M":
                base += gain
                capacity -= cost
            elif gain > 0:
                if cost:
                    items.append((cost, gain))
                else:
                    free += gain
        if capacity < 0:
            continue
        items = [(cost, gain) for cost, gain in items if cost <= capacity]
        if not items or sum(cost for cost, _ in items) <= capacity:
            bound = base + free + sum(gain for _, gain in items)
            best = bound if best is None else min(best, bound)
            continue
        divisor = 0
        for cost, _ in items:
            divisor = gcd(divisor, cost)
        capacity //= divisor
        if capacity > KNAPSACK_CAPACITY or work + capacity * len(items) > KNAPSACK_WORK:
            continue
        work += capacity * len(items)
        dp = [0] * (capacity + 1)
        for cost, gain in items:
            cost //= divisor
            for t in range(capacity, cost - 1, -1):
                candidate = dp[t - cost] + gain
                if candidate > dp[t]:
                    dp[t] = candidate
        bound = base + free + dp[capacity]
        best = bound if best is None else min(best, bound)
    return best


def _branch_and_bound(problem: Problem, oracle: Oracle, objective: ExactObjective,
                      tasks: list[int], upper: int, incumbent: int | None = None,
                      node_limit: int | None = None,
                      weights: TravelBounds | None = None) -> SearchResult:
    """Enumerate all feasible service sequences with admissible pruning.

    A shortest path between consecutive services never increases route time.
    For the same vehicle, node and serviced set, an earlier state with at least
    as much value dominates. Identical unused vehicles are interchangeable.
    Cache eviction affects speed only. The search is iterative to avoid a
    recursion-depth limit on long routes.
    """
    vehicles = sorted(range(problem.num_vehicles), key=lambda v: (-problem.capacities[v], v))
    required = sum(1 << i for i, j in enumerate(tasks) if problem.category[j] == "M")
    full = (1 << len(tasks)) - 1
    if incumbent is not None and incumbent == upper:
        return SearchResult(None, incumbent, True, 0)
    if not vehicles:
        return SearchResult([] if not required else None, 0 if not required else None, True, 0)

    # At most three distinct suffix capacity sets occur for S/M/L vehicles.
    suffix_cache: dict[tuple[int, ...], list[int | None]] = {}
    ratio_cache: dict[tuple[int, ...], list[tuple[int, int, int]]] = {}
    travel_cache = {}
    chosen = None if weights is None else _useful_travel_variant(problem, objective, tasks, weights)
    variants = [] if chosen is None else [chosen]
    suffix_values: list[list[int | None]] = []
    suffix_ratios: list[list[tuple[int, int, int]]] = []
    suffix_travel = []
    capacities: set[int] = set()
    for vehicle in reversed(vehicles):
        capacities.add(problem.capacities[vehicle])
        key = tuple(sorted(capacities))
        if key not in suffix_cache:
            row = []
            for j in tasks:
                values = [objective.values[q][j] for q in key
                          if objective.values[q][j] is not None]
                row.append(max(values) if values else None)
            suffix_cache[key] = row
            ratios = [(i, gain, problem.time[j])
                      for i, (j, gain) in enumerate(zip(tasks, row))
                      if problem.category[j] == "O" and gain is not None and gain > 0]
            ratios.sort(key=lambda x: (x[2] == 0, Fraction(x[1], x[2]) if x[2] else 0),
                        reverse=True)
            ratio_cache[key] = ratios
            if variants:
                directions = []
                for costs, _ in variants:
                    items = [(i, gain, costs[i]) for i, (j, gain) in enumerate(zip(tasks, row))
                             if problem.category[j] == "O" and gain is not None and gain > 0]
                    items.sort(key=lambda x: (x[2] == 0, Fraction(x[1], x[2]) if x[2] else 0),
                               reverse=True)
                    directions.append(items)
                travel_cache[key] = directions
        suffix_values.append(suffix_cache[key])
        suffix_ratios.append(ratio_cache[key])
        if variants:
            suffix_travel.append(travel_cache[key])
    suffix_values.reverse()
    suffix_ratios.reverse()
    suffix_travel.reverse()

    lazy_order = None
    if len(tasks) > LAZY_CHILDREN_TASKS:
        def priority(i: int):
            j = tasks[i]
            solo = min(oracle.from_depot[0][start(problem, o)] + problem.time[j]
                       + oracle.to_depot[0][end(problem, o)] for o in orientations(problem, j))
            gain = objective.best[j]
            return (problem.category[j] != "M", -Fraction(gain, max(1, solo)), solo, j)
        lazy_order = sorted(range(len(tasks)), key=priority)

    def unwind(link: _ServiceLink | None) -> list[int]:
        sequence = []
        while link is not None:
            sequence.append(link.task)
            link = link.previous
        sequence.reverse()
        return sequence

    def children(v, elapsed, mask, value, closed, seq, row, next_v, source):
        q = problem.capacities[vehicles[v]]
        def options_for(i):
            bit, j = 1 << i, tasks[i]
            gain = objective.values[q][j]
            if gain is None or not (bit & required or gain > 0):
                return []
            options = []
            for o in orientations(problem, j):
                origin = start(problem, o)
                distance = row[origin] if row is not None else oracle.d(source, origin)
                t = elapsed + distance + problem.time[j]
                dest = end(problem, o)
                if t + to_depot[dest] <= problem.time_limit:
                    options.append((not bool(bit & required), t, -gain, j, o, i, dest))
            return options

        if lazy_order is None:
            options = []
            bits = full ^ mask
            while bits:
                bit = bits & -bits
                options.extend(options_for(bit.bit_length() - 1))
                bits ^= bit
            groups = (sorted(options),)
        else:
            # Each active depth retains only one task's orientations. Ordering
            # affects speed alone, so a fixed priority is safe for wide searches.
            groups = (sorted(options_for(i)) for i in lazy_order if not (mask >> i) & 1)
        for options in groups:
            for _, t, negative_gain, _, o, i, dest in options:
                yield v, dest, t, mask | (1 << i), value - negative_gain, closed, _ServiceLink(o, seq)
        if next_v < len(vehicles):
            new_closed = closed + ((vehicles[v], seq),) if seq else closed
            yield next_v, problem.depot, 0, mask, value, new_closed, None

    # Each state holds vehicle position, node, elapsed time, visited mask,
    # accumulated value, closed routes, and the current oriented task sequence.
    stack = [iter([(0, problem.depot, 0, 0, 0, (), None)])]
    seen: OrderedDict[tuple[int, int, int], list[tuple[int, int]]] = OrderedDict()
    cache_limit = min(DOMINANCE_CACHE, max(1000, 40_000_000 // max(1, (len(tasks) + 7) // 8)))
    best, best_sequences, nodes = incumbent, None, 0
    to_depot = oracle.to_depot[0]
    while stack:
        try:
            state = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        if node_limit is not None and nodes >= node_limit:
            return SearchResult(best_sequences, best, False, nodes)
        v, node, elapsed, mask, value, closed, seq = state
        nodes += 1
        if (mask & required) == required and (best is None or value > best):
            best = value
            best_sequences = [[] for _ in vehicles]
            for vehicle, sequence in closed:
                best_sequences[vehicle] = unwind(sequence)
            best_sequences[vehicles[v]] = unwind(seq)
            if best == upper:
                return SearchResult(best_sequences, best, True, nodes)

        key = (v, node, mask)
        frontier = seen.get(key)
        if frontier is not None:
            if any(t <= elapsed and g >= value for t, g in frontier):
                continue
            frontier[:] = [(t, g) for t, g in frontier if not (elapsed <= t and value >= g)]
            frontier.append((elapsed, value))
            seen.move_to_end(key)
        else:
            seen[key] = [(elapsed, value)]
            if len(seen) > cache_limit:
                seen.popitem(last=False)

        remaining = full ^ mask
        optimistic, required_time, required_value, optional_time = value, 0, 0, 0
        required_travel = [0] * len(variants)
        bits = remaining
        while bits:
            bit = bits & -bits
            i = bit.bit_length() - 1
            gain = suffix_values[v][i]
            if bit & required:
                if gain is None:
                    break
                optimistic += gain
                required_value += gain
                required_time += problem.time[tasks[i]]
                for direction, (costs, _) in enumerate(variants):
                    required_travel[direction] += costs[i]
            elif gain is not None and gain > 0:
                optimistic += gain
                optional_time += problem.time[tasks[i]]
            bits ^= bit
        available = (problem.num_vehicles - v) * problem.time_limit - elapsed
        if bits or required_time > available:
            continue
        travel_capacity = [available + discounts[min(len(vehicles) - v, len(discounts) - 1)]
                           for _, discounts in variants]
        if any(required_time > capacity for required_time, capacity
               in zip(required_travel, travel_capacity)):
            continue
        if best is not None and optimistic <= best:
            continue
        if best is not None and optional_time > available - required_time:
            # Fractional knapsack relaxes the remaining optional services into
            # one fleet-wide time budget. Deadheading is deliberately omitted.
            slack = available - required_time
            optimistic = value + required_value
            for i, gain, time in suffix_ratios[v]:
                if not (remaining >> i) & 1:
                    continue
                if time <= slack:
                    optimistic += gain
                    slack -= time
                else:
                    optimistic += gain * slack // time
                    break
            if optimistic <= best:
                continue

        if best is not None and variants:
            pruned = False
            for direction in range(len(variants)):
                options = ((gain, cost) for i, gain, cost in suffix_travel[v][direction]
                           if (remaining >> i) & 1)
                bound = (value + required_value
                         + _fractional_gain(options, travel_capacity[direction] - required_travel[direction]))
                if bound <= best:
                    pruned = True
                    break
            if pruned:
                continue

        row = oracle.from_depot[0] if node == problem.depot else oracle.dist_row(node)
        next_capacity = problem.capacities[vehicles[v + 1]] if v + 1 < len(vehicles) else -1
        must_do_now = remaining & required
        feasible = True
        current_required_time = 0
        while must_do_now:
            bit = must_do_now & -must_do_now
            j = tasks[bit.bit_length() - 1]
            if problem.requirement[j] > next_capacity:
                q = problem.capacities[vehicles[v]]
                current_required_time += problem.time[j]
                if (q < problem.requirement[j] or not any(
                        elapsed + row[start(problem, o)] + problem.time[j]
                        + to_depot[end(problem, o)] <= problem.time_limit
                        for o in orientations(problem, j))):
                    feasible = False
                    break
            must_do_now ^= bit
        current_time = problem.time_limit - elapsed
        if not feasible or current_required_time > current_time:
            continue

        if best is not None:
            # Streets above every remaining vehicle's capacity must fit the
            # current route. Bound their optional value separately, excluding
            # streets that cannot be reached and returned from this state.
            # All other optional streets are still granted their full value.
            now_slack = current_time - current_required_time
            capacity = problem.capacities[vehicles[v]]
            bound = value + required_value
            now_options = []
            for i, gain, time in suffix_ratios[v]:
                if not (remaining >> i) & 1:
                    continue
                j = tasks[i]
                if problem.requirement[j] <= next_capacity:
                    bound += gain
                elif capacity >= problem.requirement[j] and any(
                        elapsed + row[start(problem, o)] + time
                        + to_depot[end(problem, o)] <= problem.time_limit
                        for o in orientations(problem, j)):
                    now_options.append((gain, time))
            for gain, time in now_options:
                if time <= now_slack:
                    bound += gain
                    now_slack -= time
                else:
                    bound += gain * now_slack // time
                    break
            if bound <= best:
                continue

        next_v = v + 1
        if not seq:
            while (next_v < len(vehicles)
                   and problem.capacities[vehicles[next_v]] == problem.capacities[vehicles[v]]):
                next_v += 1
        # Deep generators must not retain a full distance row at every depth.
        stack.append(children(v, elapsed, mask, value, closed, seq,
                              row if lazy_order is None else None, next_v, node))
    return SearchResult(best_sequences, best, True, nodes)


def _routes_for_sequences(problem: Problem, oracle: Oracle,
                          sequences: list[list[int]]) -> list[Route]:
    routes = [route_from_tasks(problem, oracle, v, seq) for v, seq in enumerate(sequences)]
    assign_cleaning(problem, routes)
    fill_idle_vehicles(problem, oracle, routes)
    return routes


@dataclass
class BranchResult:
    routes: list[Route] | None
    work: int


def _tree_exact(problem: Problem, oracle: Oracle, objective: ExactObjective) -> BranchResult | None:
    """Solve an undirected tree exactly for one vehicle by subtree knapsack.

    A closed walk on a tree traverses each selected edge at least twice.
    Visiting each selected subtree depth first attains that lower bound.
    """
    if (problem.num_vehicles != 1 or problem.num_junctions > TREE_NODES
            or any(d != 2 for d in problem.direction)):
        return None
    n, depot = problem.num_junctions, problem.depot
    parent, edge = [-2] * n, [-1] * n
    children = [[] for _ in range(n)]
    parent[depot] = -1
    order = [depot]
    for u in order:
        for v, _, j in oracle.net.out[u]:
            if j == edge[u]:
                continue
            if parent[v] != -2:
                return None
            parent[v], edge[v] = u, j
            children[u].append((v, j))
            order.append(v)
    if any(c == "M" and parent[problem.a[j]] == -2 for j, c in enumerate(problem.category)):
        return BranchResult(None, 0)

    q = problem.capacities[0]
    final, history, needed = {}, {}, {}
    work, labels_stored = 0, 0
    for u in reversed(order):
        layer = {0: (0, -1, -1)}
        layers = []
        needed[u] = any(problem.category[j] == "M" or needed[v] for v, j in children[u])
        for v, j in children[u]:
            mandatory = problem.category[j] == "M"
            gain = objective.values[q][j]
            if mandatory and gain is None:
                return BranchResult(None, work)
            gain = gain if mandatory else max(0, gain or 0)
            options = [] if mandatory or needed[v] else [(0, 0, -1)]
            options.extend((t + 2 * problem.time[j], value + gain, t)
                           for t, (value, _, _) in final[v].items()
                           if t + 2 * problem.time[j] <= problem.time_limit)
            nxt = {}
            for spent, (value, _, _) in layer.items():
                for cost, extra, child_time in options:
                    work += 1
                    if work > TREE_WORK:
                        return None
                    t = spent + cost
                    if t > problem.time_limit:
                        continue
                    old = nxt.get(t)
                    if old is None or value + extra > old[0]:
                        nxt[t] = (value + extra, spent, child_time)
                        if len(nxt) > TREE_HISTORY:
                            return None
            layer, best = {}, None
            for t, label in sorted(nxt.items()):
                if best is None or label[0] > best:
                    layer[t], best = label, label[0]
            layers.append(layer)
            labels_stored += len(layer)
            if labels_stored > TREE_HISTORY:
                return None
        final[u], history[u] = layer, layers
    if not final[depot]:
        return BranchResult(None, work)

    time = max(final[depot], key=lambda t: (final[depot][t][0], -t))
    selected, pending = {}, [(depot, time)]
    while pending:
        u, time = pending.pop()
        chosen = []
        for (v, j), layer in zip(reversed(children[u]), reversed(history[u])):
            _, time, child_time = layer[time]
            if child_time >= 0:
                chosen.append((v, j))
                pending.append((v, child_time))
        selected[u] = list(reversed(chosen))

    nodes, streets, stack = [depot], [], [(depot, 0)]
    while stack:
        u, i = stack[-1]
        if i == len(selected[u]):
            stack.pop()
            if stack:
                nodes.append(parent[u])
                streets.append(edge[u])
        else:
            v, j = selected[u][i]
            stack[-1] = (u, i + 1)
            nodes.append(v)
            streets.append(j)
            stack.append((v, 0))
    routes = [Route(0, q, nodes, streets, [])]
    fill_idle_vehicles(problem, oracle, routes)
    return BranchResult(routes, work)


def _branch_tree(oracle: Oracle, exits: dict[int, list], branch: int,
                 source: int, targets: set[int]):
    """Dijkstra restricted to one component and the depot."""
    pending = targets - {source}
    dist, parent = {source: 0}, {}
    heap = [(0, source)]
    while heap and pending:
        d, u = heappop(heap)
        if d != dist[u]:
            continue
        pending.discard(u)
        if not pending:
            break
        edges = exits.get(branch, ()) if u == oracle.depot else oracle.net.out[u]
        for v, time, street in edges:
            # Non-depot edges cannot leave their component by construction.
            candidate = d + time
            if candidate < dist.get(v, INF):
                dist[v] = candidate
                parent[v] = (u, street)
                heappush(heap, (candidate, v))
    return dist, parent


def _branch_tours(problem: Problem, oracle: Oracle, exits: dict[int, list], branch: int,
                  tasks: list[int]) -> list[tuple[int, tuple[int, ...]] | None]:
    """Shortest depot tour for every feasible subset of one branch.

    Held-Karp keeps the earliest arrival for each serviced subset and final
    orientation. Vehicle capacity does not affect travel time.
    """
    depot, k = problem.depot, len(tasks)
    options = [orientations(problem, j) for j in tasks]
    starts = {start(problem, o) for choices in options for o in choices} - {depot}
    sources = {end(problem, o) for choices in options for o in choices} - {depot}
    rows = {}
    if k > 1:
        for u in sorted(sources):
            rows[u] = _branch_tree(oracle, exits, branch, u, starts)[0]

    def distance(u: int, v: int) -> int:
        if u == v:
            return 0
        if u == depot:
            return oracle.from_depot[0][v]
        if v == depot:
            return oracle.to_depot[0][u]
        return rows[u].get(v, INF)

    states: list[dict[int, tuple[int, int]]] = [{} for _ in range(1 << k)]
    index = {j: i for i, j in enumerate(tasks)}
    for i, choices in enumerate(options):
        for o in choices:
            cost = distance(depot, start(problem, o)) + problem.time[o >> 1]
            if cost + distance(end(problem, o), depot) <= problem.time_limit:
                states[1 << i][o] = (cost, -1)
    for mask in range(1, 1 << k):
        for o, (cost, _) in states[mask].items():
            for i, choices in enumerate(options):
                bit = 1 << i
                if mask & bit:
                    continue
                for nxt in choices:
                    t = cost + distance(end(problem, o), start(problem, nxt)) + problem.time[nxt >> 1]
                    if t + distance(end(problem, nxt), depot) > problem.time_limit:
                        continue
                    dest = states[mask | bit]
                    old = dest.get(nxt)
                    if old is None or (t, o) < old:
                        dest[nxt] = (t, o)

    tours: list[tuple[int, tuple[int, ...]] | None] = [None] * (1 << k)
    tours[0] = (0, ())
    for mask in range(1, 1 << k):
        if not states[mask]:
            continue
        cost, last = min((cost + distance(end(problem, o), depot), o)
                         for o, (cost, _) in states[mask].items())
        sequence, remaining = [], mask
        while last != -1:
            sequence.append(last)
            _, previous = states[remaining][last]
            remaining ^= 1 << index[last >> 1]
            last = previous
        tours[mask] = (cost, tuple(reversed(sequence)))
    return tours


def _branch_profiles(problem: Problem, oracle: Oracle, objective: ExactObjective,
                     exits: dict[int, list], branch: int,
                     tasks: list[int]) -> list[tuple[int, int, tuple[int, ...]]]:
    """Return nondominated (duration, value, sequence) tours for one vehicle."""
    tours = _branch_tours(problem, oracle, exits, branch, tasks)
    q = problem.capacities[0]
    required = sum(1 << i for i, j in enumerate(tasks) if problem.category[j] == "M")
    values = [objective.values[q][j] for j in tasks]
    totals = [0] * len(tours)
    candidates = []
    for mask, tour in enumerate(tours):
        if mask:
            bit = mask & -mask
            totals[mask] = totals[mask ^ bit] + values[bit.bit_length() - 1]
        if tour is not None and mask & required == required:
            cost, sequence = tour
            candidates.append((cost, -totals[mask], mask, sequence))
    # Keep the best value attainable at each strictly increasing duration.
    profiles = []
    best_value = None
    for cost, neg_value, _, sequence in sorted(candidates):
        value = -neg_value
        if best_value is not None and value <= best_value:
            continue
        best_value = value
        profiles.append((cost, value, sequence))
    return profiles


def _pareto_two(labels: dict) -> dict:
    """Keep labels undominated in two times and one maximised value."""
    coordinates = sorted({t[1] for t in labels})
    ranks = {t: i + 1 for i, t in enumerate(coordinates)}
    tree = [None] * (len(coordinates) + 1)
    result = {}
    for times, label in sorted(labels.items()):
        i, best = ranks[times[1]], None
        while i:
            if tree[i] is not None and (best is None or tree[i] > best):
                best = tree[i]
            i -= i & -i
        if best is not None and best >= label[0]:
            continue
        result[times] = label
        i = ranks[times[1]]
        while i < len(tree):
            if tree[i] is None or label[0] > tree[i]:
                tree[i] = label[0]
            i += i & -i
    return result


def _branch_route(problem: Problem, oracle: Oracle, exits: dict[int, list], vehicle: int,
                  trips: list[tuple[int, tuple[int, ...]]]) -> Route:
    """Materialise consecutive branch tours without global distance trees."""
    depot = problem.depot
    nodes, streets = [depot], []

    def append_path(branch: int, u: int, v: int) -> None:
        if u == v:
            return
        if u == depot:
            path_nodes, path_streets = oracle.path(depot, v)
        elif v == depot:
            path_nodes, path_streets = oracle.path_to_depot(u)
        else:
            _, previous = _branch_tree(oracle, exits, branch, u, {v})
            if v not in previous:
                raise ValueError("unreachable junction within a depot branch")
            path_nodes, path_streets = [v], []
            while v != u:
                v, j = previous[v]
                path_nodes.append(v)
                path_streets.append(j)
            path_nodes.reverse()
            path_streets.reverse()
        nodes.extend(path_nodes[1:])
        streets.extend(path_streets)

    for branch, sequence in trips:
        for o in sequence:
            append_path(branch, nodes[-1], start(problem, o))
            nodes.append(end(problem, o))
            streets.append(o >> 1)
        append_path(branch, nodes[-1], depot)
    return Route(vehicle, problem.capacities[vehicle], nodes, streets, [])


def _two_vehicle_branches(problem: Problem, oracle: Oracle, objective: ExactObjective,
                          exits: dict[int, list], groups: dict[int, list[int]]) -> BranchResult | None:
    """Combine branch assignments with separate time limits for two vehicles."""
    branches = sorted(groups)
    if sum(3 ** len(groups[b]) for b in branches) > BRANCH_WORK:
        return None
    profiles = []
    work = 0
    for branch in branches:
        tasks = groups[branch]
        tours = _branch_tours(problem, oracle, exits, branch, tasks)
        choices = []
        for j in tasks:
            possible = [-1] if problem.category[j] == "O" else []
            for v, q in enumerate(problem.capacities):
                gain = objective.values[q][j]
                if gain is not None and (problem.category[j] == "M" or gain > 0):
                    possible.append(v)
            choices.append(possible)
        labels = {}
        for assignment in product(*choices):
            work += 1
            if work > BRANCH_WORK:
                return None
            masks, value = [0, 0], 0
            for i, v in enumerate(assignment):
                if v >= 0:
                    masks[v] |= 1 << i
                    value += objective.values[problem.capacities[v]][tasks[i]]
            first, second = tours[masks[0]], tours[masks[1]]
            if first is None or second is None:
                continue
            times = (first[0], second[0])
            if times not in labels or value > labels[times][0]:
                labels[times] = (value, masks[0], masks[1])
            if len(labels) > BRANCH_LABELS:
                return None
        if not labels:
            return BranchResult(None, work)
        labels = _pareto_two(labels)
        profiles.append([(t, g, tours[m0][1], tours[m1][1])
                         for t, (g, m0, m1) in labels.items()])

    layer = {(0, 0): (0, (-1, -1), -1)}
    layers, history = [], 0
    for choices in profiles:
        nxt = {}
        for (t0, t1), (value, _, _) in layer.items():
            for i, ((c0, c1), gain, _, _) in enumerate(choices):
                work += 1
                if work > BRANCH_WORK:
                    return None
                times = (t0 + c0, t1 + c1)
                if max(times) > problem.time_limit:
                    continue
                old = nxt.get(times)
                if old is None or value + gain > old[0]:
                    nxt[times] = (value + gain, (t0, t1), i)
                if len(nxt) > BRANCH_LABELS:
                    return None
        layer = _pareto_two(nxt)
        if not layer:
            return BranchResult(None, work)
        history += len(layer)
        if history > BRANCH_HISTORY:
            return None
        layers.append(layer)
    times = max(layer, key=lambda t: (layer[t][0], -sum(t), -t[0]))
    trips = [[], []]
    for branch, layer, choices in zip(reversed(branches), reversed(layers), reversed(profiles)):
        _, times, i = layer[times]
        _, _, first, second = choices[i]
        trips[0].append((branch, first))
        trips[1].append((branch, second))
    routes = [_branch_route(problem, oracle, exits, v, list(reversed(trips[v]))) for v in range(2)]
    fill_idle_vehicles(problem, oracle, routes)
    return BranchResult(routes, work)


def _independent_branches(problem: Problem, oracle: Oracle, objective: ExactObjective,
                          tasks: list[int]) -> BranchResult | None:
    """Solve one or two vehicles when depot removal separates small branches.

    Each excursion lies in one weak component after removing the depot. An
    optimal tour can concatenate one shortest tour per component per vehicle.
    A Pareto knapsack allocates the separate time budgets across components.
    Returning None leaves the general solver responsible for the instance.
    """
    if (problem.num_vehicles not in (1, 2) or not 0 < len(tasks) <= BRANCH_TASKS
            or problem.num_junctions > 20_000):
        return None
    depot = problem.depot
    parent = list(range(problem.num_junctions))

    def root(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for a, b in zip(problem.a, problem.b):
        if a != depot and b != depot:
            x, y = root(a), root(b)
            if x != y:
                parent[max(x, y)] = min(x, y)
    roots = [root(u) if u != depot else -1 for u in range(problem.num_junctions)]
    groups: dict[int, list[int]] = {}
    for j in tasks:
        a, b = problem.a[j], problem.b[j]
        branch = roots[a] if a != depot else roots[b] if b != depot else -j - 2
        group = groups.setdefault(branch, [])
        group.append(j)
        if len(group) > BRANCH_SIZE:
            return None
    if len(groups) < 2 or sum(4 * (1 << len(g)) * len(g) ** 2 for g in groups.values()) > BRANCH_WORK:
        return None

    exits: dict[int, list] = {}
    for edge in oracle.net.out[depot]:
        if edge[0] != depot:
            exits.setdefault(roots[edge[0]], []).append(edge)
    if problem.num_vehicles == 2:
        return _two_vehicle_branches(problem, oracle, objective, exits, groups)
    branches = sorted(groups)
    profiles = [_branch_profiles(problem, oracle, objective, exits, b, groups[b])
                for b in branches]
    if any(not p for p in profiles):
        return BranchResult(None, 0)

    # Each layer maps total time to (value, previous time, chosen profile).
    # Dominated labels are discarded only when both time and value are worse.
    layer = {0: (0, -1, -1)}
    layers = []
    work = 0
    for choices in profiles:
        next_layer = {}
        for time, (value, _, _) in layer.items():
            for i, (cost, gain, _) in enumerate(choices):
                work += 1
                if work > BRANCH_WORK:
                    return None
                t, g = time + cost, value + gain
                if t > problem.time_limit:
                    continue
                old = next_layer.get(t)
                if old is None or g > old[0]:
                    next_layer[t] = (g, time, i)
        layer = {}
        best = None
        for t, label in sorted(next_layer.items()):
            if best is None or label[0] > best:
                layer[t] = label
                best = label[0]
        if not layer:
            return BranchResult(None, work)
        layers.append(layer)

    time = max(layer, key=lambda t: (layer[t][0], -t))
    chosen = []
    for layer, choices in zip(reversed(layers), reversed(profiles)):
        _, previous, i = layer[time]
        chosen.append(choices[i][2])
        time = previous
    trips = list(zip(branches, reversed(chosen)))
    routes = [_branch_route(problem, oracle, exits, 0, trips)]
    fill_idle_vehicles(problem, oracle, routes)
    return BranchResult(routes, work)


def _subset_exact(problem: Problem, oracle: Oracle, objective: ExactObjective,
                  tasks: list[int]) -> SearchResult | None:
    """Solve moderate instances by shortest tours and fleet subset partitioning.

    The shortest tour for a subset is independent of vehicle capacity. A
    Held-Karp table computes it once, and a second DP assigns disjoint subsets
    to vehicles. A work estimate selects this method without affecting proofs.
    """
    n = len(tasks)
    if not 0 < n <= SUBSET_TASKS or problem.num_junctions > 20_000:
        return None
    # At most n vehicles of any one capacity can have a nonempty assignment.
    counts, vehicles = {}, []
    for v in sorted(range(problem.num_vehicles), key=lambda v: (-problem.capacities[v], v)):
        q = problem.capacities[v]
        if counts.get(q, 0) < n:
            counts[q] = counts.get(q, 0) + 1
            vehicles.append(v)
    if not vehicles or (len(vehicles) > 1 and len(vehicles) * 3 ** n > SUBSET_WORK):
        return None

    options = [orientations(problem, j) for j in tasks]
    oriented = [o for choices in options for o in choices]
    m, full = len(oriented), (1 << n) - 1
    by_task, bits = [], []
    offset = 0
    for i, choices in enumerate(options):
        by_task.append(tuple(range(offset, offset + len(choices))))
        bits.extend([1 << i] * len(choices))
        offset += len(choices)
    starts = [start(problem, o) for o in oriented]
    ends = [end(problem, o) for o in oriented]
    service = [problem.time[o >> 1] for o in oriented]
    depart = [oracle.d(problem.depot, s) + t for s, t in zip(starts, service)]
    back = [oracle.d(e, problem.depot) for e in ends]
    move = [[oracle.d(e, s) + t for s, t in zip(starts, service)] for e in ends]

    # The signed arrays keep the table compact. INF and -1 mean unreachable
    # and no predecessor, respectively. All stored durations are <= T.
    arrival = array("q", [INF]) * ((full + 1) * m)
    previous = array("b", [-1]) * ((full + 1) * m)
    closed = array("q", [INF]) * (full + 1)
    last = array("b", [-1]) * (full + 1)
    closed[0] = 0
    for i in range(m):
        if depart[i] + back[i] <= problem.time_limit:
            arrival[bits[i] * m + i] = depart[i]
    work = 0
    for mask in range(1, full + 1):
        base = mask * m
        for i in range(m):
            elapsed = arrival[base + i]
            if elapsed == INF:
                continue
            total = elapsed + back[i]
            if total < closed[mask]:
                closed[mask], last[mask] = total, i
            remaining = full ^ mask
            while remaining:
                bit = remaining & -remaining
                for j in by_task[bit.bit_length() - 1]:
                    work += 1
                    t = elapsed + move[i][j]
                    if t + back[j] > problem.time_limit:
                        continue
                    pos = (mask | bit) * m + j
                    if t < arrival[pos]:
                        arrival[pos], previous[pos] = t, i
                remaining ^= bit

    required = sum(1 << i for i, j in enumerate(tasks) if problem.category[j] == "M")
    values = {}
    for q in sorted(counts):
        row = [None] * (full + 1)
        row[0] = 0
        for mask in range(1, full + 1):
            bit = mask & -mask
            i = bit.bit_length() - 1
            j = tasks[i]
            gain = objective.values[q][j]
            prior = row[mask ^ bit]
            if (prior is not None and gain is not None and closed[mask] != INF
                    and (problem.category[j] == "M" or gain > 0)):
                row[mask] = prior + gain
        values[q] = row

    layers = []
    layer = {0: (0, -1, 0)}
    for v in vehicles:
        row = values[problem.capacities[v]]
        nxt = {}
        for mask, (value, _, _) in layer.items():
            remaining = full ^ mask
            subset = remaining
            while True:
                work += 1
                gain = row[subset]
                if gain is not None:
                    union = mask | subset
                    old = nxt.get(union)
                    if old is None or value + gain > old[0]:
                        nxt[union] = (value + gain, mask, subset)
                if not subset:
                    break
                subset = (subset - 1) & remaining
        layer = nxt
        layers.append(layer)
    feasible = [mask for mask in layer if mask & required == required]
    if not feasible:
        return SearchResult(None, None, True, work)
    mask = max(feasible, key=lambda x: (layer[x][0], -x))
    best = layer[mask][0]
    sequences = [[] for _ in range(problem.num_vehicles)]
    for v, layer in zip(reversed(vehicles), reversed(layers)):
        _, prior, subset = layer[mask]
        mask = prior
        if not subset:
            continue
        i, seq = last[subset], []
        while subset:
            seq.append(oriented[i])
            parent = previous[subset * m + i]
            subset ^= bits[i]
            i = parent
        sequences[v] = list(reversed(seq))
    return SearchResult(sequences, best, True, work)


def _uniform_construction(problem: Problem, oracle: Oracle, tasks: list[int]) -> list[Route] | None:
    """Try a single tour and its optimal split for a uniform fleet.

    Covering every useful street with the best available capacity attains the
    unconstrained score bound. The split is exact for this particular tour.
    """
    if not problem.capacities or len(set(problem.capacities)) != 1:
        return None
    q = problem.capacities[0]
    tour = build_tour(problem, oracle, tasks, problem.num_junctions <= DENSE_LIMIT)
    data = SplitData(problem, oracle, tour)
    segments = split_min_routes(data, q)
    if segments is None or len(segments) > problem.num_vehicles:
        return None
    routes, _ = routes_from_segments(problem, oracle, [(data, segments)])
    assign_cleaning(problem, routes)
    fill_idle_vehicles(problem, oracle, routes)
    return routes


def _tasks_of(problem: Problem, route: Route) -> list[int]:
    """Cleaned streets of a route as oriented tasks, in order of first traversal."""
    cleaned = set(route.cleaned)
    seen: set[int] = set()
    tasks: list[int] = []
    for k, j in enumerate(route.streets):
        if j in cleaned and j not in seen:
            seen.add(j)
            forward = (route.nodes[k] == problem.a[j] and route.nodes[k + 1] == problem.b[j])
            tasks.append(2 * j if forward or problem.direction[j] != 2 else 2 * j + 1)
    return tasks


def _improve(seqr: Sequencer, seq: list[int]) -> list[int]:
    """Sequencer.improve with a work cap: each pass is quadratic in the route length,
    so the number of applied moves is bounded by ~LS_WORK / length^2 (deterministic)."""
    seq = list(seq)
    cap = max(20, min(5000, LS_WORK // max(1, len(seq) ** 2)))
    for _ in range(cap):
        if not (seqr._flip(seq) or seqr._or_opt(seq) or seqr._two_opt(seq, 40)):
            break
    return seq


def _value(problem: Problem, capacity: int, seq: list[int]) -> float:
    return sum(problem.delta(o >> 1, capacity) or 0.0 for o in seq)


def _materialise(problem: Problem, oracle: Oracle, seqs: list[list[int]], dense: bool):
    routes = [route_from_tasks(problem, oracle, v, s) for v, s in enumerate(seqs)]
    return routes, finish(problem, oracle, routes, dense, [])


def _insert_streets(problem: Problem, oracle: Oracle, seqr: Sequencer, order: list[int],
                    seqs: list[list[int]] | None = None, balance: bool = False,
                    vehicles: list[int] | None = None):
    """Insert streets in the given order, each at the cheapest (vehicle, position,
    orientation) that keeps T. `balance` ranks by the vehicle's resulting duration
    (spreads load) instead of by the added time. Returns (seqs, unplaced)."""
    depot, T = problem.depot, problem.time_limit
    seqs = [list(s) for s in seqs] if seqs else [[] for _ in range(problem.num_vehicles)]
    durations = [seqr.duration(s) for s in seqs]
    unplaced: list[int] = []
    for j in order:
        best = None
        for v in (range(problem.num_vehicles) if vehicles is None else vehicles):
            if problem.capacities[v] < problem.requirement[j]:
                continue
            seq = seqs[v]
            E = [depot] + [end(problem, o) for o in seq]
            S = [start(problem, o) for o in seq] + [depot]
            for o in orientations(problem, j):
                so, eo = start(problem, o), end(problem, o)
                row_e = seqr.row(eo)
                for h in range(len(seq) + 1):
                    ra = seqr.row(E[h])
                    if ra[so] >= INF or row_e[S[h]] >= INF:
                        continue
                    added = ra[so] + problem.time[j] + row_e[S[h]] - ra[S[h]]
                    if durations[v] + added > T:
                        continue
                    key = ((durations[v] + added, added) if balance else (added, 0), v, h, o)
                    if best is None or key < best:
                        best = key
        if best is None:
            unplaced.append(j)
            continue
        v, h, o = best[1:]
        added = (best[0][0] - durations[v]) if balance else best[0][0]
        seqs[v].insert(h, o)
        durations[v] += added
    return seqs, unplaced


def _orders(problem: Problem, oracle: Oracle, mandatory: list[int]) -> list[list[int]]:
    """Deterministic street orderings for the constructive stage."""
    fd, td = oracle.from_depot[0], oracle.to_depot[0]

    def reach(j: int) -> int:
        return min(fd[start(problem, o)] + td[end(problem, o)] for o in orientations(problem, j))

    def angle_key(j: int) -> tuple:
        o = orientations(problem, j)[0]
        return (fd[start(problem, o)], j)

    return [
        sorted(mandatory, key=lambda j: (-reach(j), j)),
        sorted(mandatory, key=lambda j: (-(reach(j) + problem.time[j]), j)),
        sorted(mandatory, key=lambda j: (-problem.time[j], -reach(j), j)),
        sorted(mandatory, key=lambda j: (reach(j), j)),
        sorted(mandatory, key=angle_key),
    ]


def _repair(problem: Problem, oracle: Oracle, seqr: Sequencer, seqs, unplaced):
    """Shorten routes (local search + relocation) and retry the unplaced streets."""
    for _ in range(4):
        if not unplaced:
            break
        seqs = [_improve(seqr, x) for x in seqs]
        seqr.relocate(seqs, problem.capacities)
        seqs = [_improve(seqr, x) for x in seqs]
        seqs, unplaced = _insert_streets(problem, oracle, seqr, unplaced, seqs, False)
    return seqs, unplaced


def _cluster_first(problem: Problem, oracle: Oracle, seqr: Sequencer, mandatory: list[int]):
    """Cluster-first construction: farthest-first seeds (one per vehicle), every
    street goes to its nearest seed, each cluster is built outwards from the depot
    inside its own vehicle only; leftovers are inserted globally."""
    if not mandatory:
        return [[] for _ in range(problem.num_vehicles)], []
    fd, td = oracle.from_depot[0], oracle.to_depot[0]

    def node(j: int) -> int:
        return start(problem, orientations(problem, j)[0])

    def reach(j: int) -> int:
        return min(fd[start(problem, o)] + td[end(problem, o)] for o in orientations(problem, j))

    def dist(i: int, j: int) -> int:
        row = seqr.row(node(i))
        return min(row[node(j)], seqr.row(node(j))[node(i)])

    count = min(problem.num_vehicles, len(mandatory))
    seeds = [min(mandatory, key=lambda j: (-reach(j), j))]
    while len(seeds) < count:
        seeds.append(min((j for j in mandatory if j not in seeds),
                         key=lambda j: (-min(dist(s, j) for s in seeds), j)))
    # strongest vehicles take the seeds that need the highest capacity
    vehicles = sorted(range(problem.num_vehicles), key=lambda v: (-problem.capacities[v], v))
    clusters: dict[int, list[int]] = {v: [] for v in range(problem.num_vehicles)}
    for j in mandatory:
        k = min(range(count), key=lambda i: (dist(seeds[i], j), i))
        clusters[vehicles[k]].append(j)
    seqs: list[list[int]] = [[] for _ in range(problem.num_vehicles)]
    leftover: list[int] = []
    for v, streets in clusters.items():
        order = sorted(streets, key=lambda j: (reach(j), j))
        seqs, unplaced = _insert_streets(problem, oracle, seqr, order, seqs, False, [v])
        leftover.extend(unplaced)
    seqs, unplaced = _insert_streets(problem, oracle, seqr, leftover, seqs, False)
    return seqs, unplaced


def _parallel_insertion(problem: Problem, oracle: Oracle, seqr: Sequencer,
                        mandatory: list[int], partial: bool = False):
    """Own constructive heuristic. Tries the cluster-first construction and every
    street ordering x {min-added-time, balanced} insertion, repairs incomplete
    placements, and returns the complete placement with the smallest total time.
    Returns the complete placements (smallest total time first), or None (or the best
    partial one with `partial`)."""
    complete, least = [], None
    attempts = [lambda: _cluster_first(problem, oracle, seqr, mandatory)]
    for order in _orders(problem, oracle, mandatory):
        for balance in (False, True):
            attempts.append(lambda order=order, balance=balance: _insert_streets(
                problem, oracle, seqr, order, None, balance))
    for attempt in attempts:
        seqs, unplaced = _repair(problem, oracle, seqr, *attempt())
        if not unplaced:
            complete.append((sum(seqr.duration(x) for x in seqs), len(complete), seqs))
        elif least is None or len(unplaced) < least[0]:
            least = (len(unplaced), seqs)
    if complete:
        return [seqs for _, _, seqs in sorted(complete)]
    return [least[1]] if (partial and least is not None) else None


def _swap(problem: Problem, seqr: Sequencer, seqs: list[list[int]]) -> bool:
    """Exchange two tasks between two routes when total time strictly drops and both
    routes stay within T (and neither street loses score)."""
    p, T = problem, problem.time_limit
    caps = p.capacities
    durations = [seqr.duration(s) for s in seqs]
    changed = False
    for a in range(len(seqs)):
        for b in range(a + 1, len(seqs)):
            ha = 0
            while ha < len(seqs[a]):
                hb = 0
                while hb < len(seqs[b]):
                    xa, xb = seqs[a][ha], seqs[b][hb]
                    ja, jb = xa >> 1, xb >> 1
                    if (caps[a] < p.requirement[jb] or caps[b] < p.requirement[ja]
                            or (caps[a] != caps[b] and not _swap_ok(p, ja, jb, caps[a], caps[b]))):
                        hb += 1
                        continue
                    best = None
                    for oa in orientations(p, jb):      # jb goes into route a
                        new_a = _replace_cost(p, seqr, seqs[a], ha, oa)
                        for ob in orientations(p, ja):  # ja goes into route b
                            new_b = _replace_cost(p, seqr, seqs[b], hb, ob)
                            da = durations[a] + new_a
                            db = durations[b] + new_b
                            if da <= T and db <= T and new_a + new_b < 0:
                                if best is None or new_a + new_b < best[0]:
                                    best = (new_a + new_b, oa, ob, new_a, new_b)
                    if best is not None:
                        _, oa, ob, new_a, new_b = best
                        seqs[a][ha], seqs[b][hb] = oa, ob
                        durations[a] += new_a
                        durations[b] += new_b
                        changed = True
                        break
                    hb += 1
                ha += 1
    return changed


def _block_lns(problem: Problem, seqr: Sequencer, seqs: list[list[int]]) -> bool:
    """Deterministic large-neighbourhood search: remove a block of consecutive tasks
    from a route, re-insert each removed task at its cheapest (vehicle, position,
    orientation) over the whole fleet, keep the result only if the fleet's total time
    strictly drops. Sizes 2, 3, 5, 8, sliding windows in fixed order."""
    p, T, depot = problem, problem.time_limit, problem.depot
    caps = p.capacities
    if sum(len(x) for x in seqs) > LNS_TASK_LIMIT:
        return False
    durations = [seqr.duration(x) for x in seqs]
    changed = False
    for size in (2, 3, 5, 8):
        for a in range(len(seqs)):
            i = 0
            while i < len(seqs[a]):
                block = seqs[a][i:i + size]
                if len(block) < 2:
                    break
                trial = [list(x) for x in seqs]
                trial[a] = seqs[a][:i] + seqs[a][i + size:]
                trial_dur = list(durations)
                trial_dur[a] = seqr.duration(trial[a])
                before = sum(durations)
                ok = True
                for x in block:
                    j = x >> 1
                    d_old = p.delta(j, caps[a])
                    best = None
                    for w in range(len(trial)):
                        d_new = p.delta(j, caps[w])
                        if d_new is None or (d_old is not None and d_new < d_old - EPS):
                            continue
                        seq = trial[w]
                        E = [depot] + [end(p, o) for o in seq]
                        S = [start(p, o) for o in seq] + [depot]
                        for o in orientations(p, j):
                            so, eo = start(p, o), end(p, o)
                            row_e = seqr.row(eo)
                            for h in range(len(seq) + 1):
                                ra = seqr.row(E[h])
                                if ra[so] >= INF or row_e[S[h]] >= INF:
                                    continue
                                added = ra[so] + p.time[j] + row_e[S[h]] - ra[S[h]]
                                if trial_dur[w] + added > T:
                                    continue
                                key = (added, w, h, o)
                                if best is None or key < best:
                                    best = key
                    if best is None:
                        ok = False
                        break
                    added, w, h, o = best
                    trial[w].insert(h, o)
                    trial_dur[w] += added
                if ok and sum(trial_dur) < before:
                    seqs[:] = trial
                    durations[:] = trial_dur
                    changed = True
                else:
                    i += 1
    return changed


def _two_opt_star(problem: Problem, seqr: Sequencer, seqs: list[list[int]]) -> bool:
    """2-opt*: exchange the tails of two routes of equal capacity,
    a[:i] + b[k:] and b[:k] + a[i:]. Prefix/suffix times make each (i, k) pair O(1).
    Applied when both new routes stay within T and the total time strictly drops."""
    p, T, depot = problem, problem.time_limit, problem.depot
    row = seqr.row

    def profile(seq: list[int]):
        """pre[i]: time to finish task i-1 from the depot; suf[k]: time from the start
        of task k through the return to the depot (suf[len] = 0)."""
        n = len(seq)
        ends = [depot] + [end(p, o) for o in seq]
        starts = [start(p, o) for o in seq] + [depot]
        pre = [0] * (n + 1)
        for i, o in enumerate(seq):
            pre[i + 1] = pre[i] + row(ends[i])[starts[i]] + p.time[o >> 1]
        suf = [0] * (n + 1)
        for k in range(n - 1, -1, -1):
            nxt = starts[k + 1]
            suf[k] = p.time[seq[k] >> 1] + row(end(p, seq[k]))[nxt] + suf[k + 1]
        return pre, suf, ends, starts

    changed = False
    for _ in range(3):
        moved = False
        for a in range(len(seqs)):
            for b in range(a + 1, len(seqs)):
                if p.capacities[a] != p.capacities[b] or not seqs[a] or not seqs[b]:
                    continue
                pa, sa, ea, st_a = profile(seqs[a])
                pb, sb, eb, st_b = profile(seqs[b])
                da, db = pa[-1] + row(ea[-1])[depot], pb[-1] + row(eb[-1])[depot]
                best = None
                for i in range(len(seqs[a]) + 1):
                    ra = row(ea[i])
                    for k in range(len(seqs[b]) + 1):
                        new_a = pa[i] + ra[st_b[k]] + sb[k]
                        if new_a > T:
                            continue
                        new_b = pb[k] + row(eb[k])[st_a[i]] + sa[i]
                        if new_b > T:
                            continue
                        gain = da + db - new_a - new_b
                        if gain > 0 and (best is None or (gain, -i, -k) > best[0]):
                            best = ((gain, -i, -k), i, k)
                if best is not None:
                    _, i, k = best
                    seqs[a], seqs[b] = seqs[a][:i] + seqs[b][k:], seqs[b][:k] + seqs[a][i:]
                    changed = moved = True
        if not moved:
            break
    return changed


def _swap_ok(p: Problem, ja: int, jb: int, qa: int, qb: int) -> bool:
    """Neither street may be cleaned worse after exchanging vehicles."""
    for j, old, new in ((ja, qa, qb), (jb, qb, qa)):
        d_old, d_new = p.delta(j, old), p.delta(j, new)
        if d_new is None or (d_old is not None and d_new < d_old - EPS):
            return False
    return True


def _replace_cost(p: Problem, seqr: Sequencer, seq: list[int], h: int, new: int) -> int:
    """Duration change of replacing the task at position h by `new`."""
    depot = p.depot
    old = seq[h]
    prev_end = depot if h == 0 else end(p, seq[h - 1])
    next_start = depot if h == len(seq) - 1 else start(p, seq[h + 1])
    row = seqr.row
    old_cost = (row(prev_end)[start(p, old)] + p.time[old >> 1]
                + row(end(p, old))[next_start])
    new_cost = (row(prev_end)[start(p, new)] + p.time[new >> 1]
                + row(end(p, new))[next_start])
    if new_cost >= INF:
        return INF
    return new_cost - old_cost


def _score_moves(problem: Problem, seqr: Sequencer, seqs: list[list[int]]) -> None:
    """Improve capacity assignments while keeping each route within its limit.

    The move and exchange costs are exact shortest-path costs. Only strictly
    positive changes in integer score are accepted. The scan order is fixed.
    """
    objective = ExactObjective(problem)
    p, limit, depot = problem, problem.time_limit, problem.depot
    caps = p.capacities
    durations = [seqr.duration(seq) for seq in seqs]
    for a, seq in enumerate(seqs):
        h = 0
        while h < len(seq):
            o, j = seq[h], seq[h] >> 1
            old = objective.values[caps[a]][j]
            before = depot if h == 0 else end(p, seq[h - 1])
            after = depot if h + 1 == len(seq) else start(p, seq[h + 1])
            saved = (seqr.row(before)[start(p, o)] + p.time[j]
                     + seqr.row(end(p, o))[after] - seqr.row(before)[after])
            best = None
            for b, other in enumerate(seqs):
                gain = objective.values[caps[b]][j]
                if b == a or gain is None or old is None or gain <= old:
                    continue
                E, S = seqr._ends(other)
                for oo in orientations(p, j):
                    row_end = seqr.row(end(p, oo))
                    for k, u in enumerate(E):
                        row = seqr.row(u)
                        if row[start(p, oo)] >= INF or row_end[S[k]] >= INF:
                            continue
                        added = row[start(p, oo)] + p.time[j] + row_end[S[k]] - row[S[k]]
                        if durations[b] + added <= limit:
                            key = (old - gain, added, b, k, oo)
                            if best is None or key < best:
                                best = key
            if best is None:
                h += 1
            else:
                _, added, b, k, oo = best
                del seq[h]
                seqs[b].insert(k, oo)
                durations[a] -= saved
                durations[b] += added

    # A swap can improve the score even when neither route has room for a
    # relocation. Limit this quadratic scan to modest plans.
    if sum(map(len, seqs)) > 1200:
        return
    swaps = 0
    active = [v for v, seq in enumerate(seqs) if seq]
    for index, a in enumerate(active):
        for b in active[index + 1:]:
            if caps[a] == caps[b]:
                continue
            for i in range(len(seqs[a])):
                ja = seqs[a][i] >> 1
                for k in range(len(seqs[b])):
                    jb = seqs[b][k] >> 1
                    aa, ab = objective.values[caps[a]][ja], objective.values[caps[a]][jb]
                    ba, bb = objective.values[caps[b]][ja], objective.values[caps[b]][jb]
                    if None in (aa, ab, ba, bb) or ab + ba <= aa + bb:
                        continue
                    best = None
                    for oa in orientations(p, jb):
                        da = _replace_cost(p, seqr, seqs[a], i, oa)
                        for ob in orientations(p, ja):
                            db = _replace_cost(p, seqr, seqs[b], k, ob)
                            if (da < INF and db < INF and durations[a] + da <= limit
                                    and durations[b] + db <= limit):
                                key = (da + db, oa, ob, da, db)
                                if best is None or key < best:
                                    best = key
                    if best is not None:
                        _, oa, ob, da, db = best
                        seqs[a][i], seqs[b][k] = oa, ob
                        durations[a] += da
                        durations[b] += db
                        swaps += 1
                        if swaps >= 100:
                            return
                        break


def _insert_cached(problem: Problem, seqr: Sequencer, seq: list[int], capacity: int,
                   candidates: set[int]) -> list[int]:
    """Cheapest-ratio insertion of profitable optional streets within T.

    Same rule as `Sequencer.insert` (best value / added time first) but each
    candidate's best position is cached and only the two gaps created by an insertion
    are re-evaluated, so a step costs O(candidates) instead of O(candidates x length)."""
    p, T, depot = problem, problem.time_limit, problem.depot
    seq = list(seq)
    duration = seqr.duration(seq)
    options = {}
    for j in sorted(candidates):
        d = p.delta(j, capacity)
        # A service may replace travel already present in the route, so its
        # incremental time can be smaller than the street's own time.
        if d is not None and d > 0:
            options[j] = d

    def gap_cost(j: int, o: int, a: int, b: int) -> int | None:
        ra = seqr.row(a)
        so = start(p, o)
        if ra[so] >= INF:
            return None
        rb = seqr.row(end(p, o))[b]
        if rb >= INF:
            return None
        return ra[so] + p.time[j] + rb - ra[b]

    def scan(j: int, E: list[int], S: list[int]):
        best = None
        for o in orientations(p, j):
            for h in range(len(seq) + 1):
                added = gap_cost(j, o, E[h], S[h])
                if added is not None and (best is None or (added, h, o) < best):
                    best = (added, h, o)
        return best

    E = [depot] + [end(p, o) for o in seq]
    S = [start(p, o) for o in seq] + [depot]
    best_pos = {j: scan(j, E, S) for j in options}
    while options:
        slack = T - duration
        pick = None
        for j, value in options.items():
            bp = best_pos[j]
            if bp is None or bp[0] > slack:
                continue
            ratio = value / max(1, bp[0])
            if pick is None or ratio > pick[0]:
                pick = (ratio, j)
        if pick is None:
            break
        _, j = pick
        added, h, o = best_pos[j]
        seq.insert(h, o)
        duration += added
        del options[j], best_pos[j]
        E = [depot] + [end(p, x) for x in seq]
        S = [start(p, x) for x in seq] + [depot]
        for k in list(options):
            bp = best_pos[k]
            if bp is not None and bp[1] == h:
                best_pos[k] = scan(k, E, S)      # its best gap was split: rescan
                continue
            if bp is not None and bp[1] > h:
                bp = (bp[0], bp[1] + 1, bp[2])
            for o2 in orientations(p, k):
                for g in (h, h + 1):             # the two new gaps
                    added2 = gap_cost(k, o2, E[g], S[g])
                    if added2 is not None and (bp is None or (added2, g, o2) < bp):
                        bp = (added2, g, o2)
            best_pos[k] = bp
    return seq


def _refill(problem: Problem, seqr: Sequencer, seqs: list[list[int]]) -> bool:
    """Per vehicle: drop its optional streets, re-optimise the mandatory order, then
    spend all freed time again on the best optional streets (ratio rule). Accepted
    only when the vehicle's additive value strictly increases."""
    p = problem
    order = sorted(range(len(seqs)), key=lambda v: (p.capacities[v], v))
    improved = False
    for v in order:
        cap = p.capacities[v]
        old = seqs[v]
        keep = [o for o in old if p.category[o >> 1] == "M"]
        served_elsewhere = {o >> 1 for w, s in enumerate(seqs) if w != v for o in s}
        mine = {o >> 1 for o in keep}
        pool = {j for j in range(p.num_streets)
                if p.category[j] != "C" and j not in served_elsewhere and j not in mine}
        pool = set(sorted(pool, key=lambda j: (-(p.delta(j, cap) or 0.0) / max(1, p.time[j]), j))[:REFILL_POOL])
        new = _improve(seqr, _insert_cached(p, seqr, _improve(seqr, keep), cap, pool))
        if (_value(p, cap, new) > _value(p, cap, old) + EPS
                and seqr.duration(new) <= p.time_limit):
            seqs[v] = new
            improved = True
    return improved


def _segment_cost(problem: Problem, seqr: Sequencer, a: int, b: int, seq: list[int]) -> int:
    cost, node = 0, a
    for o in seq:
        cost += seqr.row(node)[start(problem, o)] + problem.time[o >> 1]
        node = end(problem, o)
    return cost + seqr.row(node)[b]


def _window_best(problem: Problem, seqr: Sequencer, objective: ExactObjective, capacity: int,
                 a: int, b: int, budget: int, current: list[int], extra: list[int]) -> list[int]:
    """Exactly optimise the order and optional selection between fixed endpoints.

    Every mandatory service in the window is retained. The earliest arrival
    dominates later arrivals for the same subset and final orientation.
    """
    tasks = [o >> 1 for o in current] + extra
    if not tasks:
        return []
    options = [orientations(problem, j) for j in tasks]
    required = sum(1 << i for i, j in enumerate(tasks) if problem.category[j] == "M")
    values = [objective.values[capacity][j] for j in tasks]
    k = len(tasks)
    states: list[dict[int, tuple[int, int]]] = [{} for _ in range(1 << k)]
    for i, choices in enumerate(options):
        for o in choices:
            cost = seqr.row(a)[start(problem, o)] + problem.time[o >> 1]
            if cost + seqr.row(end(problem, o))[b] <= budget:
                states[1 << i][o] = (cost, -1)
    for mask in range(1, 1 << k):
        for o, (cost, _) in states[mask].items():
            row = seqr.row(end(problem, o))
            for i, choices in enumerate(options):
                bit = 1 << i
                if mask & bit:
                    continue
                for nxt in choices:
                    t = cost + row[start(problem, nxt)] + problem.time[nxt >> 1]
                    if t + seqr.row(end(problem, nxt))[b] > budget:
                        continue
                    dest = states[mask | bit]
                    old = dest.get(nxt)
                    if old is None or (t, o) < old:
                        dest[nxt] = (t, o)
    totals = [0] * (1 << k)
    best = (0, -seqr.row(a)[b], 0, -1) if not required else None
    for mask in range(1, 1 << k):
        bit = mask & -mask
        totals[mask] = totals[mask ^ bit] + values[bit.bit_length() - 1]
        if mask & required != required:
            continue
        for o, (cost, _) in states[mask].items():
            key = (totals[mask], -(cost + seqr.row(end(problem, o))[b]), -mask, -o)
            if best is None or key > best:
                best = key
    if best is None:
        return current
    mask, o = -best[2], -best[3]
    index = {j: i for i, j in enumerate(tasks)}
    result = []
    while o != -1:
        result.append(o)
        _, previous = states[mask][o]
        mask ^= 1 << index[o >> 1]
        o = previous
    return list(reversed(result))


def _window_improve(problem: Problem, oracle: Oracle, seqr: Sequencer, objective: ExactObjective,
                    sequences: list[list[int]], tasks: list[int]) -> bool:
    """Improve a feasible plan with bounded, exact windows of services.

    Window selection and the optional shortlist are deterministic. The DP
    searches every order and subset within each selected window. It never
    changes a different vehicle's assigned streets.
    """
    p = problem
    if (p.num_junctions > 1500 or p.num_streets > 1500
            or sum(map(len, sequences)) > 500):
        return False
    assigned = {o >> 1 for seq in sequences for o in seq}
    durations = [seqr.duration(seq) for seq in sequences]
    order = sorted(range(len(sequences)), key=lambda v: (p.time_limit - durations[v], v))
    windows = []
    for part in range(4):
        for v in order:
            width = min(WINDOW_LENGTH, len(sequences[v]))
            span = len(sequences[v]) - width
            h = (span * part) // 3
            if (v, h) not in windows:
                windows.append((v, h))
            if len(windows) >= WINDOW_RUNS:
                break
        if len(windows) >= WINDOW_RUNS:
            break
    reverse_rows = {p.depot: oracle.to_depot[0]}

    def reverse_row(node: int):
        if node not in reverse_rows:
            reverse_rows[node] = oracle.net.tree(node, reverse=True)[0]
        return reverse_rows[node]

    changed = False
    for v, proposed in windows:
        seq = sequences[v]
        width = min(WINDOW_LENGTH, len(seq))
        h = min(proposed, len(seq) - width)
        current = seq[h:h + width]
        a = p.depot if h == 0 else end(p, seq[h - 1])
        b = p.depot if h + width == len(seq) else start(p, seq[h + width])
        old_cost = _segment_cost(p, seqr, a, b, current)
        budget = old_cost + p.time_limit - durations[v]
        left = [a] + [end(p, o) for o in current]
        right = [start(p, o) for o in current] + [b]
        forward = [seqr.row(u) for u in left]
        reverse = [reverse_row(u) for u in right]
        direct = [row[u] for row, u in zip(forward, right)]
        ranked = []
        gains = objective.values[p.capacities[v]]
        for j in tasks:
            gain = gains[j]
            if j in assigned or p.category[j] != "O" or gain is None or gain <= 0:
                continue
            added = INF
            for o in orientations(p, j):
                s, e = start(p, o), end(p, o)
                for f, r, d in zip(forward, reverse, direct):
                    if f[s] < INF and r[e] < INF and d < INF:
                        added = min(added, f[s] + p.time[j] + r[e] - d)
            if added < INF:
                ranked.append((Fraction(gain, max(1, added)), gain, -added, -j))
        extra = [-item[3] for item in sorted(ranked, reverse=True)[:WINDOW_EXTRA]]
        new = _window_best(p, seqr, objective, p.capacities[v], a, b, budget, current, extra)
        old_gain = sum(gains[o >> 1] for o in current)
        new_gain = sum(gains[o >> 1] for o in new)
        new_cost = _segment_cost(p, seqr, a, b, new)
        if (new_gain, -new_cost) > (old_gain, -old_cost):
            assigned.difference_update(o >> 1 for o in current)
            assigned.update(o >> 1 for o in new)
            seq[h:h + width] = new
            durations[v] += new_cost - old_cost
            changed = True
    return changed


def _overtime(problem: Problem, durations: list[int]) -> int:
    T = problem.time_limit
    return sum(d - T for d in durations if d > T)


def _weighted_time(problem: Problem, durations: list[int]) -> int:
    return sum(q * d for q, d in zip(problem.capacities, durations))


def _relaxed_insertion(problem: Problem, seqr: Sequencer, order: list[int],
                       seqs: list[list[int]] | None = None):
    """Insert every street, allowing routes to exceed T: each street goes where the
    total overtime grows least, then where the added time is smallest. Streets that
    fit within T are therefore placed exactly as by cheapest insertion."""
    depot, T = problem.depot, problem.time_limit
    seqs = [list(s) for s in seqs] if seqs else [[] for _ in range(problem.num_vehicles)]
    durations = [seqr.duration(s) for s in seqs]
    for j in order:
        best = None
        for v in range(problem.num_vehicles):
            if problem.capacities[v] < problem.requirement[j]:
                continue
            seq = seqs[v]
            E = [depot] + [end(problem, o) for o in seq]
            S = [start(problem, o) for o in seq] + [depot]
            for o in orientations(problem, j):
                so, eo = start(problem, o), end(problem, o)
                row_e = seqr.row(eo)
                for h in range(len(seq) + 1):
                    ra = seqr.row(E[h])
                    if ra[so] >= INF or row_e[S[h]] >= INF:
                        continue
                    added = ra[so] + problem.time[j] + row_e[S[h]] - ra[S[h]]
                    grow = max(0, durations[v] + added - T) - max(0, durations[v] - T)
                    key = (grow, added, v, h, o)
                    if best is None or key < best:
                        best = key
        if best is None:
            return None
        _, added, v, h, o = best
        seqs[v].insert(h, o)
        durations[v] += added
    return seqs


def _removal_gain(problem: Problem, seqr: Sequencer, seq: list[int], h: int) -> int:
    depot, o = problem.depot, seq[h]
    prev_end = depot if h == 0 else end(problem, seq[h - 1])
    next_start = depot if h == len(seq) - 1 else start(problem, seq[h + 1])
    row = seqr.row
    return (row(prev_end)[start(problem, o)] + problem.time[o >> 1]
            + row(end(problem, o))[next_start] - row(prev_end)[next_start])


def _overtime_relocate(problem: Problem, seqr: Sequencer, seqs: list[list[int]],
                       durations: list[int]) -> bool:
    """Move tasks to the best (vehicle, position, orientation) by overtime change,
    then by capacity-weighted time change. The weights make a move from a larger to
    a smaller vehicle worthwhile even if it adds travel: it frees time on the vehicles
    that alone can serve the high-requirement streets (and wastes less water)."""
    depot, T, caps = problem.depot, problem.time_limit, problem.capacities
    moved = False
    for a in sorted(range(len(seqs)), key=lambda v: (-durations[v], v)):
        h = 0
        while h < len(seqs[a]):
            j = seqs[a][h] >> 1
            gain = _removal_gain(problem, seqr, seqs[a], h)
            before_a = max(0, durations[a] - T)
            after_a = max(0, durations[a] - gain - T)
            best = None
            for b in range(len(seqs)):
                if b == a or caps[b] < problem.requirement[j]:
                    continue
                seq = seqs[b]
                E = [depot] + [end(problem, o) for o in seq]
                S = [start(problem, o) for o in seq] + [depot]
                before_b = max(0, durations[b] - T)
                for oo in orientations(problem, j):
                    so, eo = start(problem, oo), end(problem, oo)
                    row_e = seqr.row(eo)
                    for k in range(len(seq) + 1):
                        ra = seqr.row(E[k])
                        if ra[so] >= INF or row_e[S[k]] >= INF:
                            continue
                        added = ra[so] + problem.time[j] + row_e[S[k]] - ra[S[k]]
                        change = (after_a + max(0, durations[b] + added - T)
                                  - before_a - before_b)
                        weighted = caps[b] * added - caps[a] * gain
                        key = (change, weighted, b, k, oo, added)
                        if best is None or key < best:
                            best = key
            if best is not None and (best[0] < 0 or (best[0] == 0 and best[1] < 0)):
                change, weighted, b, k, oo, added = best
                del seqs[a][h]
                seqs[b].insert(k, oo)
                durations[a] -= gain
                durations[b] += added
                moved = True
            else:
                h += 1
    return moved


def _overtime_block(problem: Problem, seqr: Sequencer, seqs: list[list[int]],
                    durations: list[int]) -> bool:
    """Move a block of consecutive tasks, kept in order, to another vehicle that may
    serve all of them. Same acceptance as `_overtime_relocate`; one block can fill an
    idle vehicle where single tasks would each pay the trip from the depot."""
    depot, T, caps, row = problem.depot, problem.time_limit, problem.capacities, seqr.row
    best = None
    for a in range(len(seqs)):
        seq_a = seqs[a]
        n = len(seq_a)
        for size in OVERTIME_BLOCKS:
            if size > n:
                break
            for i in range(n - size + 1):
                block = seq_a[i:i + size]
                need = max(problem.requirement[o >> 1] for o in block)
                prev_end = depot if i == 0 else end(problem, seq_a[i - 1])
                next_start = depot if i + size == n else start(problem, seq_a[i + size])
                inner = seqr.chain_cost(block)
                first, last = start(problem, block[0]), end(problem, block[-1])
                gain = (row(prev_end)[first] + inner + row(last)[next_start]
                        - row(prev_end)[next_start])
                before_a = max(0, durations[a] - T)
                after_a = max(0, durations[a] - gain - T)
                row_last = row(last)
                for b in range(len(seqs)):
                    if b == a or caps[b] < need:
                        continue
                    seq_b = seqs[b]
                    before_b = max(0, durations[b] - T)
                    E = [depot] + [end(problem, o) for o in seq_b]
                    S = [start(problem, o) for o in seq_b] + [depot]
                    for k in range(len(seq_b) + 1):
                        ra = row(E[k])
                        if ra[first] >= INF or row_last[S[k]] >= INF:
                            continue
                        added = ra[first] + inner + row_last[S[k]] - ra[S[k]]
                        change = (after_a + max(0, durations[b] + added - T)
                                  - before_a - before_b)
                        weighted = caps[b] * added - caps[a] * gain
                        key = (change, weighted, a, i, size, b, k, added, gain)
                        if (change < 0 or (change == 0 and weighted < 0)) and (
                                best is None or key < best):
                            best = key
    if best is None:
        return False
    _, _, a, i, size, b, k, added, gain = best
    block = seqs[a][i:i + size]
    del seqs[a][i:i + size]
    seqs[b][k:k] = block
    durations[a] -= gain
    durations[b] += added
    return True


def _overtime_swap(problem: Problem, seqr: Sequencer, seqs: list[list[int]],
                   durations: list[int]) -> bool:
    """Exchange one task of a route that exceeds T with one task of another route
    (any orientations, capacities respected) when the total overtime drops."""
    T, caps = problem.time_limit, problem.capacities
    best = None
    for a in range(len(seqs)):
        if durations[a] <= T:
            continue
        for b in range(len(seqs)):
            if b == a:
                continue
            before = max(0, durations[a] - T) + max(0, durations[b] - T)
            for ha, oa in enumerate(seqs[a]):
                ja = oa >> 1
                if caps[b] < problem.requirement[ja]:
                    continue
                for hb, ob in enumerate(seqs[b]):
                    jb = ob >> 1
                    if caps[a] < problem.requirement[jb]:
                        continue
                    ca = min(_replace_cost(problem, seqr, seqs[a], ha, x)
                             for x in orientations(problem, jb))
                    cb = min(_replace_cost(problem, seqr, seqs[b], hb, x)
                             for x in orientations(problem, ja))
                    if ca >= INF or cb >= INF:
                        continue
                    after = (max(0, durations[a] + ca - T) + max(0, durations[b] + cb - T))
                    key = (after - before, ca + cb, a, b, ha, hb)
                    if key[0] < 0 and (best is None or key < best):
                        best = key
    if best is None:
        return False
    _, _, a, b, ha, hb = best
    ja, jb = seqs[a][ha] >> 1, seqs[b][hb] >> 1
    new_a = min(orientations(problem, jb), key=lambda x: (
        _replace_cost(problem, seqr, seqs[a], ha, x), x))
    new_b = min(orientations(problem, ja), key=lambda x: (
        _replace_cost(problem, seqr, seqs[b], hb, x), x))
    durations[a] += _replace_cost(problem, seqr, seqs[a], ha, new_a)
    durations[b] += _replace_cost(problem, seqr, seqs[b], hb, new_b)
    seqs[a][ha], seqs[b][hb] = new_a, new_b
    return True


def _insertion_options(problem: Problem, seqr: Sequencer, seqs: list[list[int]],
                       durations: list[int], j: int):
    """Best insertion of street j per vehicle: [(score, added, v, h, o)], where the
    score adds three times the overtime growth to the added time."""
    depot, T = problem.depot, problem.time_limit
    options = []
    for v in range(len(seqs)):
        if problem.capacities[v] < problem.requirement[j]:
            continue
        seq = seqs[v]
        E = [depot] + [end(problem, o) for o in seq]
        S = [start(problem, o) for o in seq] + [depot]
        best = None
        for o in orientations(problem, j):
            so, eo = start(problem, o), end(problem, o)
            row_e = seqr.row(eo)
            for h in range(len(seq) + 1):
                ra = seqr.row(E[h])
                if ra[so] >= INF or row_e[S[h]] >= INF:
                    continue
                added = ra[so] + problem.time[j] + row_e[S[h]] - ra[S[h]]
                grow = max(0, durations[v] + added - T) - max(0, durations[v] - T)
                key = (3 * grow + added, added, v, h, o)
                if best is None or key < best:
                    best = key
        if best is not None:
            options.append(best)
    options.sort()
    return options


def _ruin_recreate(problem: Problem, seqr: Sequencer, seqs: list[list[int]]):
    """Deterministic ruin and recreate: for every task as a seed (in route order) and
    each size, remove the `size` tasks closest to the seed, reinsert them by regret
    (largest gap between the best and second-best vehicle first) and keep the result
    when the overtime, then the capacity-weighted time, drops."""
    durations = [seqr.duration(s) for s in seqs]
    current = (_overtime(problem, durations), _weighted_time(problem, durations))
    improved = False
    for size in RUIN_SIZES:
        seeds = [o for seq in seqs for o in seq]
        for seed in seeds:
            if not current[0]:
                return seqs, improved
            here = end(problem, seed)
            row = seqr.row(here)
            placed = [(row[start(problem, o)], o >> 1) for seq in seqs for o in seq]
            removed = {j for _, j in sorted(placed)[:size]}
            if (seed >> 1) not in removed:
                continue
            trial = [[o for o in seq if (o >> 1) not in removed] for seq in seqs]
            trial_d = [seqr.duration(s) for s in trial]
            left = sorted(removed)
            ok = True
            while left:
                pick = None
                for j in left:
                    options = _insertion_options(problem, seqr, trial, trial_d, j)
                    if not options:
                        ok = False
                        break
                    regret = (options[1][0] - options[0][0]) if len(options) > 1 else INF
                    key = (-regret, options[0][0], j)
                    if pick is None or key < pick[0]:
                        pick = (key, j, options[0])
                if not ok:
                    break
                _, j, (_, added, v, h, o) = pick
                trial[v].insert(h, o)
                trial_d[v] += added
                left.remove(j)
            if not ok:
                continue
            trial = [_improve(seqr, t) if t != s else t for t, s in zip(trial, seqs)]
            trial_d = [seqr.duration(s) for s in trial]
            value = (_overtime(problem, trial_d), _weighted_time(problem, trial_d))
            if value < current:
                seqs, current, improved = trial, value, True
    return seqs, improved


def _overtime_search(problem: Problem, seqr: Sequencer, seqs: list[list[int]]):
    """Reduce the total time above T to zero: route improvement, relocation out of
    late routes and exchanges, repeated while the overtime drops (work-capped)."""
    seqs = [_improve(seqr, s) for s in seqs]
    durations = [seqr.duration(s) for s in seqs]
    for _ in range(FEAS_PASSES):
        if not _overtime(problem, durations):
            break
        before = (_overtime(problem, durations), _weighted_time(problem, durations))
        moved = (_overtime_relocate(problem, seqr, seqs, durations)
                 or _overtime_block(problem, seqr, seqs, durations)
                 or _overtime_swap(problem, seqr, seqs, durations))
        if moved:
            seqs = [_improve(seqr, s) for s in seqs]
            durations = [seqr.duration(s) for s in seqs]
        if not moved or (_overtime(problem, durations),
                         _weighted_time(problem, durations)) >= before:
            seqs, moved = _ruin_recreate(problem, seqr, seqs)
            durations = [seqr.duration(s) for s in seqs]
            if not moved:
                break
    return seqs, _overtime(problem, durations)


def _nearest_tour(problem: Problem, seqr: Sequencer, tasks: list[int], first: int | None = None):
    """Nearest-neighbour tour over `tasks` from the depot (optionally starting with
    task `first`), improved as one long route by Or-opt, 2-opt and flips."""
    left = set(tasks)
    tour: list[int] = []
    node = problem.depot
    if first is not None:
        o = min(orientations(problem, first), key=lambda x: (seqr.row(node)[start(problem, x)], x))
        tour.append(o)
        left.discard(first)
        node = end(problem, o)
    while left:
        row = seqr.row(node)
        best = None
        for j in sorted(left):
            for o in orientations(problem, j):
                key = (row[start(problem, o)], j, o)
                if best is None or key < best:
                    best = key
        _, j, o = best
        if best[0] >= INF:
            return None
        tour.append(o)
        left.discard(j)
        node = end(problem, o)
    return _improve(seqr, tour)


def _class_split(problem: Problem, seqr: Sequencer, tour: list[int], vehicles: list[int]):
    """Optimal split of a tour into consecutive routes, one per vehicle of `vehicles`
    at most, each route on a vehicle that may serve all its streets. Minimises the
    total time above T, then the total time. Returns sequences for the whole fleet."""
    depot, T, row = problem.depot, problem.time_limit, seqr.row
    n = len(tour)
    levels = sorted({problem.capacities[v] for v in vehicles})
    count = [sum(problem.capacities[v] == q for v in vehicles) for q in levels]
    need = [problem.requirement[o >> 1] for o in tour]
    best: dict[tuple, tuple] = {(0, (0,) * len(levels)): ((0, 0), None)}
    states_at: list[list[tuple]] = [[] for _ in range(n + 1)]
    states_at[0].append((0,) * len(levels))
    for i in range(n):
        for used in states_at[i]:
            here = best[(i, used)][0]
            duration, req = 0, 0
            prev = depot
            for j in range(i, n):
                o = tour[j]
                duration += row(prev)[start(problem, o)] + problem.time[o >> 1]
                prev = end(problem, o)
                req = max(req, need[j])
                total = duration + row(prev)[depot]
                if total >= INF:
                    break
                for c, q in enumerate(levels):
                    if q < req or used[c] >= count[c]:
                        continue
                    nxt = used[:c] + (used[c] + 1,) + used[c + 1:]
                    value = (here[0] + max(0, total - T), here[1] + total)
                    key = (j + 1, nxt)
                    old = best.get(key)
                    if old is None or value < old[0]:
                        if old is None:
                            states_at[j + 1].append(nxt)
                        best[key] = (value, (i, used, c))
                    break        # the smallest free class that may serve the route is best
    finals = [(best[(n, used)][0], used) for used in states_at[n]]
    if not finals:
        return None
    _, used = min(finals)
    segments = []
    j = n
    while j:
        i, prev_used, c = best[(j, used)][1]
        segments.append((i, j, c))
        j, used = i, prev_used
    free = {c: [v for v in vehicles if problem.capacities[v] == q] for c, q in enumerate(levels)}
    seqs: list[list[int]] = [[] for _ in range(problem.num_vehicles)]
    for i, j, c in reversed(segments):
        seqs[free[c].pop(0)] = tour[i:j]
    return seqs


def _feasible_placements(problem: Problem, oracle: Oracle, seqr: Sequencer,
                         mandatory: list[int]):
    """Placements of every mandatory street within T found by overtime search from
    each relaxed insertion order; the remaining overtime of the closest attempt."""
    found, closest = [], None
    small = min(problem.capacities)
    # streets that only larger vehicles may serve are routed first, on those vehicles
    high = [j for j in mandatory if problem.requirement[j] > small]
    low = [j for j in mandatory if problem.requirement[j] <= small]
    staged = len(set(problem.capacities)) > 1 and high and low
    low_orders = _orders(problem, oracle, low) if staged else []
    for k, order in enumerate(_orders(problem, oracle, high if staged else mandatory)):
        seqs = _relaxed_insertion(problem, seqr, order)
        if seqs is None:
            continue
        seqs, over = _overtime_search(problem, seqr, seqs)
        if staged and not over:
            seqs = _relaxed_insertion(problem, seqr, low_orders[k], seqs)
            if seqs is None:
                continue
            seqs, over = _overtime_search(problem, seqr, seqs)
        if not over:
            found.append(seqs)
            if len(found) >= POLISH_STARTS:
                break
        elif closest is None or over < closest[0]:
            closest = (over, seqs)
    return found, closest


def _polish(problem: Problem, oracle: Oracle, seqr: Sequencer, seqs: list[list[int]],
            dense: bool, ub: float):
    best_routes, best_eval = _materialise(problem, oracle, seqs, dense)
    best_seqs = [list(s) for s in seqs]
    for _ in range(POLISH_ROUNDS):
        if not best_eval.valid or best_eval.score >= ub - 1e-9:
            break
        work = [_improve(seqr, s) for s in best_seqs]
        if sum(len(s) for s in work) <= SWAP_TASK_LIMIT:
            while _swap(problem, seqr, work):
                work = [_improve(seqr, s) for s in work]
        seqr.relocate(work, problem.capacities)
        if len(set(problem.capacities)) > 1 and sum(map(len, work)) <= 2000:
            _score_moves(problem, seqr, work)   # better vehicle per street (mixed fleets)
        work = [_improve(seqr, s) for s in work]
        if _two_opt_star(problem, seqr, work) | _block_lns(problem, seqr, work):
            work = [_improve(seqr, s) for s in work]
        _refill(problem, seqr, work)
        routes, evaluation = _materialise(problem, oracle, work, dense)
        if evaluation.valid and evaluation.score > best_eval.score + EPS:
            best_routes, best_eval, best_seqs = routes, evaluation, work
        else:
            break
    return best_routes, best_eval


def _relaxed(problem: Problem, oracle: Oracle) -> tuple[Problem, list[int]]:
    """Mandatory streets nobody can serve cannot be required of any solver."""
    largest = max(problem.capacities)
    impossible = [j for j in range(problem.num_streets)
                  if problem.category[j] == "M"
                  and (problem.requirement[j] > largest
                       or not any(servable(problem, oracle, o) for o in orientations(problem, j)))]
    if not impossible:
        return problem, []
    category = list(problem.category)
    for j in impossible:
        category[j] = "O"
    return replace(problem, category=category), impossible


def solve_universal(problem: Problem) -> tuple[list[Route], Report]:
    report = Report()
    objective = ExactObjective(problem)
    if not problem.num_vehicles:
        feasible = "M" not in problem.category
        report = Report(upper_bound=objective.score(0), best_name="no vehicles",
                        best_score=objective.score(0), valid=feasible, optimal=feasible,
                        notes=[] if feasible else ["no vehicle can clean the mandatory streets"])
        return [], report
    oracle = Oracle(problem)
    work_problem, impossible = _relaxed(problem, oracle)
    if impossible:
        report.notes.append(f"{len(impossible)} mandatory streets can never be served "
                            f"(unreachable within T or above every vehicle): "
                            f"{impossible[:10]} - no valid solution exists; best effort returned")
    tasks = _exact_tasks(work_problem, oracle, objective)
    upper = objective.bound(work_problem, oracle)
    ub = objective.score(upper)
    report.upper_bound = ub
    selection = select_streets(work_problem, oracle)
    n_tasks = len(selection.mandatory) + len(selection.optional)
    dense = problem.num_junctions <= DENSE_LIMIT
    sequence_ok = dense and n_tasks * problem.num_vehicles <= ORDERED_CELLS
    polish_ok = (problem.num_junctions <= POLISH_JUNCTIONS
                 and n_tasks * problem.num_vehicles <= ORDERED_CELLS)

    candidates: list[Candidate] = []

    def consider(name: str, routes: list[Route]) -> None:
        objective.assign(problem, routes)
        evaluation = evaluate(problem, routes)
        value = objective.route_value(routes) if evaluation.valid else None
        candidates.append(Candidate(name, routes, evaluation, value))
        report.notes.append(f"{name}: {'valid' if evaluation.valid else 'INVALID'} "
                            f"score={evaluation.score:.6f}")

    def best_candidate() -> Candidate | None:
        if not candidates:
            return None
        # valid solutions first; among equals the earlier stage wins (deterministic)
        return max(enumerate(candidates), key=lambda ic: (
            ic[1].evaluation.valid,
            ic[1].value if ic[1].value is not None else ic[1].evaluation.score,
            -ic[0]))[1]

    def done() -> bool:
        cur = best_candidate()
        return cur is not None and cur.value is not None and cur.value == upper

    def finish_report(proved: bool = False) -> tuple[list[Route], Report]:
        final = best_candidate()
        if final is None:
            raise ValueError("universal: no stage produced a solution")
        report.best_name = final.name
        report.best_score = (objective.score(final.value) if final.value is not None
                             else final.evaluation.score)
        report.valid = final.evaluation.valid
        report.optimal = report.valid and (proved or done())
        if report.optimal:
            report.upper_bound = objective.score(final.value)
        return final.routes, report

    capacity_failure = None if impossible else _mandatory_capacity_failure(problem)
    if impossible or capacity_failure:
        if capacity_failure:
            report.notes.append(capacity_failure)
        report.notes.append("No feasible plan exists. Only a partial diagnostic route is returned.")
        consider("infeasible partial", _infeasible_partial(problem, oracle, set(impossible)))
        return finish_report()

    # An exhaustive search is inexpensive when the number of useful streets is
    # small. It also covers mixed fleets and negative mandatory contributions.
    if not impossible and len(tasks) <= SMALL_EXACT_TASKS:
        result = _branch_and_bound(problem, oracle, objective, tasks, upper)
        report.notes.append(f"exact search: {result.nodes} states")
        if result.sequences is not None:
            consider("exact search", _routes_for_sequences(problem, oracle, result.sequences))
            if candidates[-1].evaluation.valid:
                return finish_report(proved=result.proved)
            report.notes.append("exact search route rejected during validation")
        else:
            report.notes.append("exhaustive search proved that no feasible plan exists")
            consider("infeasible", _routes_for_sequences(
                problem, oracle, [[] for _ in range(problem.num_vehicles)]))
            return finish_report()

    # On an undirected tree, each selected edge must be traversed twice.
    tree = None if impossible else _tree_exact(problem, oracle, objective)
    if tree is not None:
        report.notes.append(f"tree knapsack: {tree.work} combinations")
        if tree.routes is not None:
            consider("tree knapsack", tree.routes)
            if candidates[-1].evaluation.valid:
                return finish_report(proved=True)
            report.notes.append("tree knapsack route rejected during validation")
        else:
            report.notes.append("tree knapsack proved that no feasible plan exists")
            consider("infeasible", _routes_for_sequences(
                problem, oracle, [[] for _ in range(problem.num_vehicles)]))
            return finish_report()

    # Exact branch tours can be combined at the depot for one or two vehicles.
    # A work limit here only selects the method. The general search remains
    # responsible for instances that do not fit this decomposition.
    branches = None if impossible else _independent_branches(problem, oracle, objective, tasks)
    if branches is not None:
        report.notes.append(f"independent depot branches: {branches.work} combinations")
        if branches.routes is not None:
            consider("independent depot branches", branches.routes)
            if candidates[-1].evaluation.valid:
                return finish_report(proved=True)
            report.notes.append("independent depot branch routes rejected during validation")
        else:
            report.notes.append("independent depot branches proved that no feasible plan exists")
            consider("infeasible", _routes_for_sequences(
                problem, oracle, [[] for _ in range(problem.num_vehicles)]))
            return finish_report()

    subset = (None if impossible else
              _subset_exact(problem, oracle, objective, tasks))
    if subset is not None:
        report.notes.append(f"exact subset DP: {subset.nodes} transitions")
        if subset.sequences is not None:
            consider("exact subset DP", _routes_for_sequences(problem, oracle, subset.sequences))
            if candidates[-1].evaluation.valid:
                return finish_report(proved=True)
            report.notes.append("exact subset DP route rejected during validation")
        else:
            report.notes.append("exact subset DP proved that no feasible plan exists")
            consider("infeasible", _routes_for_sequences(
                problem, oracle, [[] for _ in range(problem.num_vehicles)]))
            return finish_report()

    # A common case has one vehicle capacity. One tour and an optimal Split
    # can cover every profitable street and immediately meet the exact bound.
    if not impossible and len(set(problem.capacities)) == 1:
        routes = _uniform_construction(problem, oracle, tasks)
        if routes is not None:
            consider("uniform tour + split", routes)
            if done():
                return finish_report()

    # -- stage 1a: dp-simple ------------------------------------------------
    try:
        consider("dp-simple", solve_simple(work_problem, oracle).routes)
    except (ValueError, RecursionError, MemoryError) as exc:
        report.notes.append(f"dp-simple: failed ({exc})")

    # -- stage 1b: own parallel insertion + polish (dense only) -------------
    seqr = Sequencer(work_problem, oracle) if polish_ok else None
    if not done() and seqr is not None:
        try:
            placements = _parallel_insertion(work_problem, oracle, seqr, selection.mandatory)
            if placements is None:
                report.notes.append("parallel-ins: could not place every mandatory street")
            else:
                # the placement with the least total time is a weak predictor of the
                # polished score: rank by the real score, polish the best few
                ranked = sorted(
                    ((-_materialise(work_problem, oracle, x, dense)[1].score, i)
                     for i, x in enumerate(placements)))
                for _, i in ranked[:POLISH_STARTS]:
                    routes, _ = _polish(work_problem, oracle, seqr, placements[i], dense, ub)
                    consider("parallel-ins+polish", routes)
                    if done():
                        break
        except (ValueError, RecursionError, MemoryError) as exc:
            report.notes.append(f"parallel-ins: failed ({exc})")

    # -- stage 1b': tight instances: allow overtime, then remove it ------------
    def any_valid() -> bool:
        return any(c.evaluation.valid for c in candidates)

    closest = None
    if not done() and seqr is not None and not any_valid():
        try:
            found, closest = _feasible_placements(work_problem, oracle, seqr,
                                                  selection.mandatory)
            report.notes.append(f"overtime search: {len(found)} feasible placements"
                                + (f", closest overtime {closest[0]}" if closest else ""))
            for seqs in found[:POLISH_STARTS]:
                routes, _ = _polish(work_problem, oracle, seqr, seqs, dense, ub)
                consider("overtime search+polish", routes)
                if done():
                    break
        except (ValueError, RecursionError, MemoryError) as exc:
            report.notes.append(f"overtime search: failed ({exc})")

    # -- stage 1c: polish the incumbent before the (slow) memoised DP ---------
    def polish_best(label: str, source: str | None = None) -> None:
        current = (best_candidate() if source is None else
                   next((c for c in candidates if c.name == source), None))
        if current is not None and current.evaluation.valid and seqr is not None:
            try:
                seqs = [_tasks_of(work_problem, r) for r in current.routes]
                routes, _ = _polish(work_problem, oracle, seqr, seqs, dense, ub)
                consider(label, routes)
            except (ValueError, RecursionError, MemoryError) as exc:
                report.notes.append(f"{label}: failed ({exc})")

    if not done():
        polish_best("polish(incumbent)")

    # -- stage 1d: memoised DP + local search --------------------------------
    if (not done() and sequence_ok
            and n_tasks * problem.num_vehicles <= MEMO_CELLS):
        try:
            consider("dp-memo-ls", solve_memo(work_problem, MemoLocalSearchSolver).routes)
        except (ValueError, RecursionError, MemoryError) as exc:
            report.notes.append(f"dp-memo-ls: failed ({exc})")

    # -- stage 2: polish the final incumbent ---------------------------------
    # Different starting points reach different local optima: polish the memoised-DP
    # plan too, not only whichever candidate is currently best.
    if not done():
        polish_best("polish(dp-memo-ls)", "dp-memo-ls")
    if not done():
        polish_best("polish(dp-simple)", "dp-simple")
    if not done():
        polish_best("polish(best)")

    # Reconsider several adjacent services and optional choices together.
    # Every selected window is solved exactly with its endpoints fixed.
    current = best_candidate()
    if (not done() and seqr is not None and current is not None
            and current.evaluation.valid):
        try:
            seqs = [_tasks_of(work_problem, r) for r in current.routes]
            if _window_improve(work_problem, oracle, seqr, objective, seqs, tasks):
                consider("exact windows", _routes_for_sequences(work_problem, oracle, seqs))
                if not done():
                    polish_best("polish(exact windows)")
        except (ValueError, RecursionError, MemoryError) as exc:
            report.notes.append(f"exact windows: failed ({exc})")

    # -- last resort: no valid-or-not candidate at all -> best-effort partial plan
    if not candidates:
        seqs = [[] for _ in range(problem.num_vehicles)]
        if seqr is not None:
            seqs = (_parallel_insertion(work_problem, oracle, seqr, selection.mandatory,
                                        partial=True) or [seqs])[0]
        routes, _ = _materialise(work_problem, oracle, seqs, dense)
        consider("best-effort", routes)
        report.notes.append("best-effort: not every mandatory street fits the fleet and "
                            "time limit; the solution is incomplete (invalid)")

    if done():
        return finish_report()

    # Construction and local search only provide incumbents. The remaining
    # search uses integer bounds; it is complete when it ends within its node
    # budget, otherwise it can only replace the incumbent with a better plan.
    if not impossible:
        previous_upper = upper
        weights = _travel_weights(problem, oracle, tasks)
        if weights is not None:
            upper = min(upper, _travel_upper(problem, objective, tasks, weights))
        integer_upper = _integer_upper(problem, objective, tasks, weights)
        if integer_upper is not None:
            upper = min(upper, integer_upper)
        report.upper_bound = objective.score(upper)
        if upper < previous_upper:
            report.notes.append("travel and knapsack bounds tightened the score bound")
        if done():
            return finish_report()
        current = best_candidate()
        seed = current.value if current is not None else None
        limit = min(SEARCH_NODES, SEARCH_WORK // max(1, len(tasks)))
        result = _branch_and_bound(problem, oracle, objective, tasks, upper, seed,
                                   node_limit=limit, weights=weights)
        report.notes.append(f"branch and bound: {result.nodes} states, "
                            f"{'complete' if result.proved else 'node budget reached'}")
        if result.sequences is not None:
            consider("branch and bound", _routes_for_sequences(problem, oracle, result.sequences))
        if result.proved and result.value is None:
            report.notes.append("exhaustive search proved that no feasible plan exists")
        return finish_report(proved=result.proved and result.value is not None)

    report.notes.append("optimality was not proved")
    return finish_report()


def solve(instance, **_ignored) -> Solution:
    """Solve a parsed instance with the universal solver."""
    global last_report
    problem = problem_from_instance(instance)
    routes, last_report = solve_universal(problem)
    return to_repo_solution(problem, routes)


# ============================================================================
# command line
# ============================================================================

ALGORITHMS = {
    "universal": solve,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "instance",
        help="path of the instance file (.txt)",
    )
    parser.add_argument("--algorithm", choices=sorted(ALGORITHMS),
                        help="solver to use, defaults to universal")
    args = parser.parse_args()
    default_algorithm = args.algorithm is None
    if default_algorithm:
        args.algorithm = "universal"

    try:
        instance = parse_instance(args.instance)
        mandatory_count = sum(s.category == "M" for s in instance.streets)
        solution = ALGORITHMS[args.algorithm](instance)

        errors = validate_solution(instance, solution)
        cleaned = {s for r in solution.routes for s in r.cleaned_street_ids}
        mandatory_ids = {s.id for s in instance.streets if s.category == "M"}
        print(f"Solution generated: {'INVALID' if errors else 'VALID'}")
        print(f"Mandatory streets cleaned: {len(cleaned & mandatory_ids)}/{mandatory_count}")
        for route in solution.routes:
            print(f"Vehicle {route.vehicle_id}: route time {route.total_time}/{instance.max_time}")
        if args.algorithm == "universal" and last_report is not None:
            for line in last_report.lines():
                print(line)
        if errors:
            for error in errors:
                print(error)
            return 1
        score = calculate_score(instance, solution)
        name = Path(args.instance).stem
        if name == "instance":
            name = f"{Path(args.instance).parent.name}_instance"
        folder = Path("data/output")
        if not default_algorithm:
            folder = folder / args.algorithm.replace("-", "_")
        output = folder / f"{name}_solution.txt"
        write_solution(solution, output)
        print(f"Score: {score.score} (cleaned length {score.cleaned_length}, "
              f"water waste {score.total_water_waste:g})")
        print(f"Output: {output}")
        return 0
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
