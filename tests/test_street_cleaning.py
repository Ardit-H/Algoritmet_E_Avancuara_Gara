"""Tests for the universal deterministic solver (street_cleaning.py)."""

import os
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from itertools import combinations, permutations, product
from pathlib import Path
from unittest.mock import patch

import street_cleaning as universal
from street_cleaning import Oracle
from street_cleaning import problem_from_instance
from street_cleaning import Sequencer
from street_cleaning import Route
from street_cleaning import end, orientations, start
from street_cleaning import Instance, Street, parse_instance
from street_cleaning import calculate_score
from street_cleaning import validate_solution

SMALL = """6 10 300 3 0 0.5
0 1 2 30 200 M 10
1 3 2 25 150 O 10
1 2 2 35 300 M 20
0 3 1 20 0 C 0
3 5 2 15 100 O 10
2 4 2 30 250 M 30
3 4 2 40 350 O 20
4 5 2 20 0 C 0
5 2 2 45 400 O 30
5 0 2 25 0 C 0
S M L
"""

UNREACHABLE = """4 4 100 1 0 0.5
0 1 1 10 100 M 10
1 0 1 10 100 O 10
2 3 2 10 100 M 10
3 2 2 10 100 O 10
L
"""


def parsed(text: str):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "instance.txt"
        path.write_text(text, encoding="utf-8")
        return parse_instance(path)


def brute_score(problem):
    """Independent enumeration of assignments, orders and orientations."""
    oracle = Oracle(problem)
    streets = [j for j, c in enumerate(problem.category) if c in ("M", "O")]
    alpha = Fraction(str(problem.alpha))
    length = sum(problem.length[j] for j in streets)
    waste = sum((30 - problem.requirement[j]) * problem.length[j] for j in streets)
    best = None
    for assignment in product(range(-1, problem.num_vehicles), repeat=len(streets)):
        if any(v < 0 and problem.category[j] == "M"
               or v >= 0 and problem.capacities[v] < problem.requirement[j]
               for j, v in zip(streets, assignment)):
            continue
        possible = True
        for v in range(problem.num_vehicles):
            assigned = [j for j, owner in zip(streets, assignment) if owner == v]
            fits = False
            for order in permutations(assigned):
                for oriented in product(*(orientations(problem, j) for j in order)):
                    node, time = problem.depot, 0
                    for o in oriented:
                        time += oracle.d(node, start(problem, o)) + problem.time[o >> 1]
                        node = end(problem, o)
                    if time + oracle.d(node, problem.depot) <= problem.time_limit:
                        fits = True
                        break
                if fits:
                    break
            if not fits:
                possible = False
                break
        if not possible:
            continue
        score = 1 - alpha
        for j, v in zip(streets, assignment):
            if v < 0:
                continue
            if length:
                score += alpha * problem.length[j] / length
            if waste > 0:
                score -= ((1 - alpha) * (problem.capacities[v] - problem.requirement[j])
                          * problem.length[j] / waste)
        best = score if best is None else max(best, score)
    return best


TIGHT = """4 4 25 1 0 0.4
0 1 2 6 50 M 30
0 2 2 8 80 O 30
0 3 2 8 100 O 30
2 3 2 30 0 C 0
L
"""

MIXED = """4 6 45 2 0 0.4
0 1 2 10 70 M 10
1 2 1 10 85 O 30
2 0 1 10 90 M 20
1 3 2 8 55 O 20
3 2 2 8 45 O 30
0 3 2 15 0 C 0
S L
"""

INFEASIBLE_TOGETHER = """3 2 20 1 0 0.4
0 1 2 10 50 M 10
0 2 2 10 50 M 20
L
"""

FRACTIONAL = """4 3 15 1 0 0.4
0 1 2 3 50 M 30
0 2 2 6 80 O 30
0 3 2 7 100 O 30
L
"""


class UniversalTest(unittest.TestCase):
    def test_cli_defaults_to_universal(self):
        with tempfile.TemporaryDirectory() as folder:
            instance = Path(folder) / "tight.txt"
            instance.write_text(TIGHT, encoding="utf-8")
            main = Path(__file__).resolve().parents[1] / "street_cleaning.py"
            run = subprocess.run([sys.executable, "-B", str(main), str(instance)], cwd=folder,
                                 env={**os.environ, "PYTHONHASHSEED": "1"},
                                 capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            self.assertIn("provably optimal", run.stdout)
            default = Path(folder) / "data/output/tight_solution.txt"
            self.assertTrue(default.is_file())
            explicit = subprocess.run([sys.executable, "-B", str(main), str(instance),
                                       "--algorithm", "universal"], cwd=folder,
                                      env={**os.environ, "PYTHONHASHSEED": "73"},
                                      capture_output=True, text=True, check=False)
            self.assertEqual(explicit.returncode, 0, explicit.stderr + explicit.stdout)
            self.assertEqual(default.read_text(),
                             (default.parent / "universal/tight_solution.txt").read_text())

    def test_exact_search_matches_enumeration(self):
        for text in (TIGHT, FRACTIONAL, MIXED, MIXED.replace("0.4", "0.0000000000000001"),
                     TIGHT.replace("0.4", "1.0"), INFEASIBLE_TOGETHER):
            with self.subTest(text=text):
                instance = parsed(text)
                problem = problem_from_instance(instance)
                expected = brute_score(problem)
                solution = universal.solve(instance)
                report = universal.last_report
                if expected is None:
                    self.assertFalse(report.valid)
                    self.assertTrue(any("no feasible plan" in n for n in report.notes))
                    continue
                self.assertTrue(report.valid)
                self.assertTrue(report.optimal)
                self.assertEqual(validate_solution(instance, solution), [])
                self.assertAlmostEqual(calculate_score(instance, solution).score, float(expected),
                                       places=12)
                self.assertAlmostEqual(report.upper_bound, float(expected), places=12)

    def test_integer_objective_and_bound(self):
        for text in (TIGHT, FRACTIONAL, MIXED, SMALL):
            with self.subTest(text=text):
                instance = parsed(text)
                problem = problem_from_instance(instance)
                objective = universal.ExactObjective(problem)
                oracle = Oracle(problem)
                expected = brute_score(problem)
                if expected is not None:
                    bound = objective.bound(problem, oracle)
                    self.assertGreaterEqual(Fraction(objective.base + bound, objective.scale), expected)
                    solution = universal.solve(instance)
                    value = objective.route_value([
                        Route(v, r.capacity, [], [], r.cleaned_street_ids)
                        for v, r in enumerate(solution.routes)
                    ])
                    self.assertEqual(Fraction(objective.base + value, objective.scale), expected)

    def test_node_budget_does_not_claim_proof(self):
        problem = problem_from_instance(parsed(TIGHT))
        oracle = Oracle(problem)
        objective = universal.ExactObjective(problem)
        tasks = universal._exact_tasks(problem, oracle, objective)
        result = universal._branch_and_bound(problem, oracle, objective, tasks,
                                             objective.bound(problem, oracle), node_limit=1)
        self.assertFalse(result.proved)
        self.assertEqual(result.nodes, 1)

    def test_lazy_search_matches_ordered_search(self):
        for text in (TIGHT, MIXED, INFEASIBLE_TOGETHER):
            with self.subTest(text=text):
                problem = problem_from_instance(parsed(text))
                oracle, objective = Oracle(problem), universal.ExactObjective(problem)
                tasks = universal._exact_tasks(problem, oracle, objective)
                upper = objective.bound(problem, oracle)
                expected = universal._branch_and_bound(problem, oracle, objective, tasks, upper)
                with patch.object(universal, "LAZY_CHILDREN_TASKS", 0):
                    actual = universal._branch_and_bound(problem, oracle, objective, tasks, upper)
                self.assertTrue(actual.proved)
                self.assertEqual(actual.value, expected.value)
                if actual.sequences is not None:
                    routes = universal._routes_for_sequences(problem, oracle, actual.sequences)
                    objective.assign(problem, routes)
                    self.assertTrue(universal.evaluate(problem, routes).valid)

    def test_mandatory_capacity_infeasibility_is_reported_before_construction(self):
        instance = parsed("""3 4 6 2 0 0.4
0 1 1 4 50 M 30
1 0 1 0 0 C 0
0 2 1 4 70 M 30
2 0 1 0 0 C 0
S L
""")
        with patch.object(universal, "solve_simple", side_effect=AssertionError("unexpected")):
            solution = universal.solve(instance)
        self.assertFalse(universal.last_report.valid)
        self.assertTrue(any("mandatory service time exceeds" in n for n in universal.last_report.notes))
        self.assertTrue(validate_solution(instance, solution))
        self.assertTrue(all(r.total_time <= instance.max_time for r in solution.routes))

    def test_mandatory_capacity_check_respects_vehicle_types_and_equality(self):
        template = """3 4 10 2 0 0.4
0 1 1 {first} 50 M 30
1 0 1 0 0 C 0
0 2 1 {second} 70 M {requirement}
2 0 1 0 0 C 0
S L
"""
        overloaded = problem_from_instance(parsed(template.format(first=6, second=6, requirement=30)))
        self.assertIn("1 eligible vehicle", universal._mandatory_capacity_failure(overloaded))
        exact = problem_from_instance(parsed(template.format(first=10, second=10, requirement=10)))
        self.assertIsNone(universal._mandatory_capacity_failure(exact))

    def test_search_proves_seed_even_when_relaxation_is_loose(self):
        problem = problem_from_instance(parsed(FRACTIONAL))
        oracle = Oracle(problem)
        objective = universal.ExactObjective(problem)
        tasks = universal._exact_tasks(problem, oracle, objective)
        upper = objective.bound(problem, oracle)
        first = universal._branch_and_bound(problem, oracle, objective, tasks, upper)
        self.assertTrue(first.proved)
        self.assertLess(first.value, upper)
        second = universal._branch_and_bound(problem, oracle, objective, tasks, upper,
                                              incumbent=first.value)
        self.assertTrue(second.proved)
        self.assertEqual(second.value, first.value)
        self.assertIsNone(second.sequences)

    def test_full_solver_proves_a_tight_larger_instance(self):
        streets = [Street(i, 0, i + 1, 2, 3 + i % 5, 50 + 7 * i,
                          "M" if i == 0 else "O", 30) for i in range(11)]
        instance = Instance(12, 11, 24, 1, 0, 1.0, streets, ["L"])
        expected = max(sum(streets[i].length for i in (0, *subset))
                       for n in range(11) for subset in combinations(range(1, 11), n)
                       if sum(2 * streets[i].time for i in (0, *subset)) <= 24)
        solution = universal.solve(instance)
        self.assertEqual(validate_solution(instance, solution), [])
        self.assertTrue(universal.last_report.optimal)
        self.assertTrue(any("tree knapsack" in n for n in universal.last_report.notes))
        self.assertAlmostEqual(calculate_score(instance, solution).score,
                               expected / sum(s.length for s in streets), places=12)

    def test_independent_branches_match_enumeration(self):
        for limit, alpha in product((16, 24, 34, 55), (0, 0.4, 1)):
            text = f"""7 9 {limit} 1 0 {alpha}
0 1 2 4 90 M 10
1 2 1 3 100 O 30
2 0 1 4 0 C 0
0 3 1 5 80 O 30
3 4 2 3 60 M 20
4 0 1 4 0 C 0
0 5 2 4 110 O 30
5 6 1 2 70 O 20
6 0 1 3 0 C 0
L
"""
            with self.subTest(limit=limit, alpha=alpha):
                instance = parsed(text)
                problem = problem_from_instance(instance)
                oracle, objective = Oracle(problem), universal.ExactObjective(problem)
                tasks = [j for j, c in enumerate(problem.category) if c in ("M", "O")]
                expected = brute_score(problem)
                result = universal._independent_branches(problem, oracle, objective, tasks)
                self.assertIsNotNone(result)
                if expected is None:
                    self.assertIsNone(result.routes)
                else:
                    self.assertIsNotNone(result.routes)
                    objective.assign(problem, result.routes)
                    self.assertTrue(universal.evaluate(problem, result.routes).valid)
                    value = objective.route_value(result.routes)
                    self.assertEqual(Fraction(objective.base + value, objective.scale), expected)

    def test_branch_budget_falls_back_without_a_proof(self):
        problem = problem_from_instance(parsed(FRACTIONAL))
        oracle, objective = Oracle(problem), universal.ExactObjective(problem)
        tasks = universal._exact_tasks(problem, oracle, objective)
        with patch.object(universal, "BRANCH_WORK", 1):
            self.assertIsNone(universal._independent_branches(problem, oracle, objective, tasks))

    def test_two_vehicle_branches_match_enumeration(self):
        for limit, alpha in product((14, 24, 40), (0, 0.4, 1)):
            text = f"""7 9 {limit} 2 0 {alpha}
0 1 2 4 90 M 10
1 2 1 3 100 O 30
2 0 1 4 0 C 0
0 3 1 5 80 O 30
3 4 2 3 60 M 20
4 0 1 4 0 C 0
0 5 2 4 110 O 30
5 6 1 2 70 O 20
6 0 1 3 0 C 0
S L
"""
            with self.subTest(limit=limit, alpha=alpha):
                problem = problem_from_instance(parsed(text))
                oracle, objective = Oracle(problem), universal.ExactObjective(problem)
                tasks = [j for j, c in enumerate(problem.category) if c in ("M", "O")]
                expected = brute_score(problem)
                result = universal._independent_branches(problem, oracle, objective, tasks)
                self.assertIsNotNone(result)
                if expected is None:
                    self.assertIsNone(result.routes)
                else:
                    objective.assign(problem, result.routes)
                    self.assertTrue(universal.evaluate(problem, result.routes).valid)
                    self.assertEqual(Fraction(objective.base + objective.route_value(result.routes),
                                              objective.scale), expected)

    def test_two_vehicle_branches_solve_larger_instance(self):
        streets = [Street(i, 0, i + 1, 2, 2 + i % 5, 50 + i * 11,
                          "M" if i % 7 == 0 else "O", 30) for i in range(24)]
        limit = 50
        instance = Instance(25, 24, limit, 2, 0, 1.0, streets, ["L", "L"])
        states = {(0, 0): 0}
        for street in streets:
            nxt = {}
            for times, value in states.items():
                for v in (-1, 0, 1):
                    if v == -1 and street.category == "M":
                        continue
                    t = list(times)
                    if v >= 0:
                        t[v] += 2 * street.time
                    if max(t) <= limit:
                        key = tuple(t)
                        gain = value + (street.length if v >= 0 else 0)
                        nxt[key] = max(nxt.get(key, -1), gain)
            states = nxt
        expected = max(states.values()) / sum(s.length for s in streets)
        solution = universal.solve(instance)
        self.assertEqual(validate_solution(instance, solution), [])
        self.assertTrue(universal.last_report.optimal)
        self.assertEqual(universal.last_report.best_name, "independent depot branches")
        self.assertAlmostEqual(calculate_score(instance, solution).score, expected, places=12)

    def test_two_vehicle_branches_agree_with_subset_dp(self):
        edges = ((0, 1), (1, 2), (2, 0), (1, 3), (3, 0),
                 (0, 4), (4, 5), (5, 0), (0, 6))
        checked = 0
        for case in range(48):
            streets = [Street(i, a, b, 1 if (case + i) % 4 == 0 else 2,
                              (case + 3 * i) % 6, 40 + (case * 13 + i * 31) % 160,
                              "C" if i in (2, 4, 7) else "M" if (case + i) % 3 == 0 else "O",
                              (10, 20, 30)[(case + i) % 3]) for i, (a, b) in enumerate(edges)]
            fleet = (["S", "L"], ["M", "L"], ["L", "L"])[case % 3]
            instance = Instance(7, len(streets), 9 + case % 20, 2, 0,
                                (0, 0.4, 1)[(case // 3) % 3], streets, fleet)
            with self.subTest(case=case):
                problem = problem_from_instance(instance)
                oracle, objective = Oracle(problem), universal.ExactObjective(problem)
                tasks = universal._exact_tasks(problem, oracle, objective)
                if any(c == "M" and j not in tasks for j, c in enumerate(problem.category)):
                    continue
                expected = universal._subset_exact(problem, oracle, objective, tasks)
                actual = universal._independent_branches(problem, oracle, objective, tasks)
                if actual is None:
                    continue
                checked += 1
                if actual.routes is None:
                    self.assertIsNone(expected.value)
                else:
                    objective.assign(problem, actual.routes)
                    self.assertTrue(universal.evaluate(problem, actual.routes).valid)
                    self.assertEqual(objective.route_value(actual.routes), expected.value)
        self.assertGreaterEqual(checked, 10)

    def test_subset_dp_matches_enumeration(self):
        for text in (TIGHT, FRACTIONAL, MIXED, INFEASIBLE_TOGETHER,
                     MIXED.replace("0.4", "0"), MIXED.replace("0.4", "1")):
            with self.subTest(text=text):
                problem = problem_from_instance(parsed(text))
                oracle, objective = Oracle(problem), universal.ExactObjective(problem)
                tasks = [j for j, c in enumerate(problem.category) if c in ("M", "O")]
                result = universal._subset_exact(problem, oracle, objective, tasks)
                self.assertIsNotNone(result)
                expected = brute_score(problem)
                self.assertTrue(result.proved)
                if expected is None:
                    self.assertIsNone(result.sequences)
                else:
                    self.assertEqual(Fraction(objective.base + result.value, objective.scale), expected)
                    routes = universal._routes_for_sequences(problem, oracle, result.sequences)
                    objective.assign(problem, routes)
                    self.assertTrue(universal.evaluate(problem, routes).valid)
                    self.assertEqual(objective.route_value(routes), result.value)

    def test_subset_dp_solves_connected_larger_instance(self):
        streets = [Street(0, 0, 1, 1, 2, 0, "C", 0)]
        streets += [Street(i + 1, 1, i + 2, 2, 3 + i % 5, 70 + 13 * i,
                           "M" if i == 0 else "O", 30) for i in range(11)]
        streets.append(Street(12, 1, 0, 1, 2, 0, "C", 0))
        instance = Instance(13, len(streets), 55, 1, 0, 1.0, streets, ["L"])
        expected = max(sum(streets[i + 1].length for i in (0, *subset))
                       for n in range(11) for subset in combinations(range(1, 11), n)
                       if 4 + sum(2 * streets[i + 1].time for i in (0, *subset)) <= 55)
        solution = universal.solve(instance)
        self.assertEqual(validate_solution(instance, solution), [])
        self.assertTrue(universal.last_report.optimal)
        self.assertEqual(universal.last_report.best_name, "exact subset DP")
        self.assertAlmostEqual(calculate_score(instance, solution).score,
                               expected / sum(s.length for s in streets), places=12)

    def test_subset_dp_budget_falls_back(self):
        problem = problem_from_instance(parsed(MIXED))
        oracle, objective = Oracle(problem), universal.ExactObjective(problem)
        tasks = universal._exact_tasks(problem, oracle, objective)
        with patch.object(universal, "SUBSET_WORK", 1):
            self.assertIsNone(universal._subset_exact(problem, oracle, objective, tasks))

    def test_tree_knapsack_agrees_with_subset_dp(self):
        for case in range(48):
            streets = [Street(i, i // 2 if case % 2 else i, i + 1, 2,
                              (case + i * 3) % 7, 40 + (case * 13 + i * 31) % 160,
                              "C" if i % 4 == 0 else "M" if (case + i) % 3 == 0 else "O",
                              (10, 20, 30)[(case + i) % 3]) for i in range(7)]
            instance = Instance(8, 7, case % 27, 1, 0, (0, 0.4, 1)[case % 3], streets, ["L"])
            with self.subTest(case=case):
                problem = problem_from_instance(instance)
                oracle, objective = Oracle(problem), universal.ExactObjective(problem)
                tasks = [j for j, c in enumerate(problem.category) if c in ("M", "O")]
                expected = universal._subset_exact(problem, oracle, objective, tasks)
                result = universal._tree_exact(problem, oracle, objective)
                self.assertIsNotNone(result)
                if result.routes is None:
                    self.assertIsNone(expected.value)
                else:
                    objective.assign(problem, result.routes)
                    self.assertTrue(universal.evaluate(problem, result.routes).valid)
                    self.assertEqual(objective.route_value(result.routes), expected.value)

    def test_tree_knapsack_handles_a_large_shared_branch(self):
        streets = [Street(0, 0, 1, 2, 5, 0, "C", 0)]
        streets += [Street(i + 1, 1, i + 2, 2, 2 + i % 7, 50 + i * 3,
                           "M" if i % 11 == 0 else "O", 30) for i in range(80)]
        instance = Instance(82, 81, 350, 1, 0, 1.0, streets, ["L"])
        problem = problem_from_instance(instance)
        oracle, objective = Oracle(problem), universal.ExactObjective(problem)
        result = universal._tree_exact(problem, oracle, objective)
        self.assertIsNotNone(result.routes)
        objective.assign(problem, result.routes)
        self.assertTrue(universal.evaluate(problem, result.routes).valid)
        solution = universal.solve(instance)
        self.assertTrue(universal.last_report.optimal)
        self.assertEqual(universal.last_report.best_name, "tree knapsack")
        self.assertEqual(validate_solution(instance, solution), [])

    def test_search_bounds_agree_with_subset_dp_on_varied_networks(self):
        pairs = ((0, 1), (1, 2), (2, 0), (0, 3), (3, 2), (1, 3))
        for case in range(48):
            streets = [Street(i, a, b, 1 if (case + i * 3) % 5 == 0 else 2,
                              2 + (case * 3 + i * 7) % 8, 40 + (case * 13 + i * 31) % 150,
                              "M" if (case + i) % 4 == 0 else "O", (10, 20, 30)[(case + i) % 3])
                       for i, (a, b) in enumerate(pairs)]
            fleet = (["L"], ["S", "L"], ["S", "M", "L"])[case % 3]
            instance = Instance(4, len(streets), 15 + case % 17, len(fleet), 0,
                                (0, 0.4, 1)[case % 3], streets, fleet)
            with self.subTest(case=case):
                problem = problem_from_instance(instance)
                oracle, objective = Oracle(problem), universal.ExactObjective(problem)
                tasks = universal._exact_tasks(problem, oracle, objective)
                if any(c == "M" and j not in tasks for j, c in enumerate(problem.category)):
                    continue
                expected = universal._subset_exact(problem, oracle, objective, tasks)
                actual = universal._branch_and_bound(problem, oracle, objective, tasks,
                                                    objective.bound(problem, oracle))
                self.assertTrue(actual.proved)
                self.assertEqual(actual.value, expected.value)
                if expected.value is not None:
                    seeded = universal._branch_and_bound(problem, oracle, objective, tasks,
                                                        objective.bound(problem, oracle), expected.value)
                    self.assertTrue(seeded.proved)
                    self.assertEqual(seeded.value, expected.value)
                    lower = universal._branch_and_bound(problem, oracle, objective, tasks,
                                                       objective.bound(problem, oracle), expected.value - 1)
                    self.assertTrue(lower.proved)
                    self.assertEqual(lower.value, expected.value)

    def test_travel_bounds_match_pairwise_distances_and_preserve_optimum(self):
        edges = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6),
                 (6, 0), (0, 3), (4, 1), (2, 5))
        checked = 0
        for case in range(48):
            streets = [Street(i, a, b, 2 if (case + i) % 3 else 1,
                              (case * 3 + i * 5) % 8, 40 + (case * 13 + i * 31) % 150,
                              "C" if i in (1, 3, 5, 8) else "M" if (case + i) % 4 == 0 else "O",
                              (10, 20, 30)[(case + i) % 3]) for i, (a, b) in enumerate(edges)]
            fleet = (["L"], ["S", "L"], ["S", "M", "L"])[case % 3]
            instance = Instance(7, len(streets), 16 + case % 19, len(fleet), 0,
                                (0, 0.4, 1)[(case // 3) % 3], streets, fleet)
            with self.subTest(case=case):
                problem = problem_from_instance(instance)
                oracle, objective = Oracle(problem), universal.ExactObjective(problem)
                tasks = universal._exact_tasks(problem, oracle, objective)
                if not tasks or any(c == "M" and j not in tasks
                                    for j, c in enumerate(problem.category)):
                    continue
                with patch.object(universal, "TRAVEL_BOUND_TASKS", 0):
                    weights = universal._travel_weights(problem, oracle, tasks)
                self.assertIsNotNone(weights)
                checked += 1
                for i, j in enumerate(tasks):
                    predecessors = [problem.depot] + [end(problem, o) for k in tasks if k != j
                                                       for o in orientations(problem, k)]
                    successors = [problem.depot] + [start(problem, o) for k in tasks if k != j
                                                     for o in orientations(problem, k)]
                    before = min(oracle.d(u, start(problem, o)) for u in predecessors
                                 for o in orientations(problem, j))
                    after = min(oracle.d(end(problem, o), u) for u in successors
                                for o in orientations(problem, j))
                    self.assertEqual(weights.local[i], (problem.time[j] + before, problem.time[j] + after))
                    other_before = min((oracle.d(end(problem, p), start(problem, o))
                                        for k in tasks if k != j for p in orientations(problem, k)
                                        for o in orientations(problem, j)), default=1 << 60)
                    other_after = min((oracle.d(end(problem, o), start(problem, p))
                                       for k in tasks if k != j for p in orientations(problem, k)
                                       for o in orientations(problem, j)), default=1 << 60)
                    home_in = min(oracle.d(problem.depot, start(problem, o)) for o in orientations(problem, j))
                    home_out = min(oracle.d(end(problem, o), problem.depot) for o in orientations(problem, j))
                    linked = (min(other_before, home_in + home_out), min(other_after, home_in + home_out))
                    self.assertEqual(weights.linked[i], tuple(problem.time[j] + x for x in linked))
                    self.assertEqual(weights.discounts[i], (max(0, linked[0] - home_in),
                                                            max(0, linked[1] - home_out)))
                expected = universal._subset_exact(problem, oracle, objective, tasks)
                upper = min(objective.bound(problem, oracle),
                            universal._travel_upper(problem, objective, tasks, weights))
                if expected.value is not None:
                    self.assertGreaterEqual(upper, expected.value)
                result = universal._branch_and_bound(
                    problem, oracle, objective, tasks, upper,
                    None if expected.value is None else expected.value - 1, weights=weights)
                self.assertTrue(result.proved)
                self.assertEqual(result.value, expected.value)
        self.assertGreaterEqual(checked, 10)

    def test_travel_bounds_tighten_a_sparse_network(self):
        streets = []
        for i in range(10):
            a, b = 2 * i + 1, 2 * i + 2
            j = len(streets)
            streets.extend([Street(j, 0, a, 1, 4 + i % 2, 0, "C", 0),
                            Street(j + 1, a, b, 1, 2 + i % 3, 50 + i * 13, "M" if i == 0 else "O", 30),
                            Street(j + 2, b, 0, 1, 3 + i % 3, 0, "C", 0)])
        problem = problem_from_instance(Instance(21, len(streets), 55, 1, 0, 1, streets, ["L"]))
        oracle, objective = Oracle(problem), universal.ExactObjective(problem)
        tasks = universal._exact_tasks(problem, oracle, objective)
        with patch.object(universal, "TRAVEL_BOUND_TASKS", 0):
            weights = universal._travel_weights(problem, oracle, tasks)
        old = objective.bound(problem, oracle)
        new = universal._travel_upper(problem, objective, tasks, weights)
        expected = universal._subset_exact(problem, oracle, objective, tasks).value
        integer = universal._integer_upper(problem, objective, tasks, weights)
        self.assertLess(new, old)
        self.assertGreaterEqual(new, expected)
        self.assertLessEqual(integer, new)
        self.assertGreaterEqual(integer, expected)
        plain = universal._branch_and_bound(problem, oracle, objective, tasks, old, expected)
        weighted = universal._branch_and_bound(problem, oracle, objective, tasks, new, expected,
                                                weights=weights)
        self.assertTrue(weighted.proved)
        self.assertEqual(weighted.value, expected)
        self.assertLess(weighted.nodes, plain.nodes)

    def test_integer_and_travel_bounds_on_sparse_networks(self):
        tightened = 0
        for case in range(48):
            n, streets = 4 + case % 4, []
            for i in range(n):
                a, b, j = 2 * i + 1, 2 * i + 2, len(streets)
                code = case * 13 + i * 17
                streets.extend([Street(j, 0, a, 1 if code % 3 else 2, code % 5, 0, "C", 0),
                                Street(j + 1, a, b, 1 if code % 2 else 2, (code // 3) % 5,
                                       20 + code % 100, "M" if (case + i) % 5 == 0 else "O",
                                       (10, 20, 30)[code % 3]),
                                Street(j + 2, b, 0, 1 if code % 4 else 2, (code // 5) % 5, 0, "C", 0)])
                if i and (case + i) % 3 == 0:
                    streets.append(Street(len(streets), a - 1, a, 1, 1 + code % 13, 0, "C", 0))
            fleet = (["L"], ["S", "L"], ["S", "M", "L"])[case % 3]
            problem = problem_from_instance(Instance(2 * n + 1, len(streets), 7 + case % 31,
                                                     len(fleet), 0, (0, 0.4, 1)[case // 3 % 3],
                                                     streets, fleet))
            oracle, objective = Oracle(problem), universal.ExactObjective(problem)
            tasks = universal._exact_tasks(problem, oracle, objective)
            if not tasks or any(c == "M" and j not in tasks for j, c in enumerate(problem.category)):
                continue
            with self.subTest(case=case), patch.object(universal, "TRAVEL_BOUND_TASKS", 0):
                weights = universal._travel_weights(problem, oracle, tasks)
                exact = universal._subset_exact(problem, oracle, objective, tasks).value
                old = objective.bound(problem, oracle)
                travel = universal._travel_upper(problem, objective, tasks, weights)
                integer = universal._integer_upper(problem, objective, tasks, weights)
                tightened += travel < old
                if exact is not None:
                    self.assertGreaterEqual(travel, exact)
                    if integer is not None:
                        self.assertGreaterEqual(integer, exact)
                for costs, discounts in universal._travel_variants(problem, tasks, weights):
                    if exact is not None:
                        self.assertGreaterEqual(universal._variant_upper(problem, objective, tasks,
                                                                          costs, discounts), exact)
        self.assertGreater(tightened, 0)

    def test_integer_knapsack_bound_and_work_limit(self):
        streets = [Street(0, 0, 1, 2, 2, 5, "M", 30),
                   Street(1, 0, 2, 2, 6, 11, "O", 30),
                   Street(2, 0, 3, 2, 10, 17, "O", 30),
                   Street(3, 0, 4, 2, 14, 22, "O", 30),
                   Street(4, 0, 5, 2, 0, 9, "O", 30)]
        problem = problem_from_instance(Instance(6, 5, 17, 1, 0, 1.0, streets, ["L"]))
        objective = universal.ExactObjective(problem)
        self.assertEqual(universal._integer_upper(problem, objective, list(range(5)), None), 36)
        with patch.object(universal, "KNAPSACK_WORK", 1):
            self.assertIsNone(universal._integer_upper(problem, objective, list(range(5)), None))

    def test_exact_solver_on_connected_sparse_network(self):
        streets, service = [], []
        for i in range(16):
            a, b, j = 2 * i + 1, 2 * i + 2, len(streets)
            streets.extend([Street(j, 0, a, 1, 4, 0, "C", 0),
                            Street(j + 1, a, b, 1, 2, 50 + i * 13,
                                   "M" if i == 0 else "O", 30),
                            Street(j + 2, b, 0, 1, 4, 0, "C", 0)])
            service.append(j + 1)
            if i:
                streets.append(Street(len(streets), a - 1, a, 1, 1000, 0, "C", 0))
        instance = Instance(33, len(streets), 55, 1, 0, 1.0, streets, ["L"])
        solution = universal.solve(instance)
        self.assertTrue(universal.last_report.optimal)
        self.assertEqual(validate_solution(instance, solution), [])
        expected = sum(streets[j].length for j in [service[0], *service[-4:]])
        total = sum(streets[j].length for j in service)
        self.assertAlmostEqual(calculate_score(instance, solution).score, expected / total, places=12)

    def test_window_dp_matches_enumeration(self):
        problem = problem_from_instance(parsed(MIXED))
        oracle, objective = Oracle(problem), universal.ExactObjective(problem)
        seqr = Sequencer(problem, oracle)
        current, extra = [0, 4], [1, 3, 4]
        for budget in (30, 37, 45, 55):
            with self.subTest(budget=budget):
                result = universal._window_best(problem, seqr, objective, 30, 0, 0,
                                                budget, current, extra)
                best = None
                for n in range(len(extra) + 1):
                    for subset in combinations(extra, n):
                        tasks = [0, 2, *subset]
                        for order in permutations(tasks):
                            for seq in product(*(orientations(problem, j) for j in order)):
                                cost = universal._segment_cost(problem, seqr, 0, 0, seq)
                                if cost <= budget:
                                    gain = sum(objective.values[30][o >> 1] for o in seq)
                                    key = (gain, -cost)
                                    best = key if best is None else max(best, key)
                actual = (sum(objective.values[30][o >> 1] for o in result),
                          -universal._segment_cost(problem, seqr, 0, 0, result))
                self.assertEqual(actual, best)

    def test_window_improvement_replaces_a_low_value_street(self):
        instance = parsed("""4 3 20 1 0 1
0 1 2 4 50 M 30
0 2 2 6 60 O 30
0 3 2 6 150 O 30
L
""")
        problem = problem_from_instance(instance)
        oracle, objective = Oracle(problem), universal.ExactObjective(problem)
        seqs = [[0, 2]]
        self.assertTrue(universal._window_improve(problem, oracle, Sequencer(problem, oracle),
                                                  objective, seqs, [0, 1, 2]))
        self.assertEqual({o >> 1 for o in seqs[0]}, {0, 2})
        self.assertLessEqual(Sequencer(problem, oracle).duration(seqs[0]), problem.time_limit)

    def test_insertions_can_replace_existing_travel_at_full_time(self):
        problem = problem_from_instance(parsed("""3 3 4 1 0 1
0 1 1 1 0 C 0
1 2 1 1 100 O 30
2 0 1 2 100 M 30
L
"""))
        seqr = Sequencer(problem, Oracle(problem))
        self.assertEqual(seqr.duration([4]), problem.time_limit)
        self.assertEqual(seqr.insert([4], 30, {1}), [2, 4])
        self.assertEqual(universal._insert_cached(problem, seqr, [4], 30, {1}), [2, 4])

    def test_directed_and_mixed_fleets_against_enumeration(self):
        for direction, limit, alpha in product((1, 2), (18, 25, 40), (0, 0.4, 1)):
            text = f"""4 5 {limit} 2 0 {alpha}
0 1 2 4 60 M 10
1 2 {direction} 5 90 O 30
2 0 1 6 70 M 20
0 3 2 5 80 O 20
3 2 2 4 100 O 30
S L
"""
            with self.subTest(direction=direction, limit=limit, alpha=alpha):
                instance = parsed(text)
                expected = brute_score(problem_from_instance(instance))
                solution = universal.solve(instance)
                self.assertEqual(universal.last_report.valid, expected is not None)
                if expected is not None:
                    self.assertTrue(universal.last_report.optimal)
                    self.assertAlmostEqual(calculate_score(instance, solution).score,
                                           float(expected), places=12)

    def test_score_moves_exchange_when_routes_are_full(self):
        instance = parsed("""3 2 20 2 0 0.4
0 1 2 10 100 M 10
0 2 2 10 300 M 10
M L
""")
        problem = problem_from_instance(instance)
        seqr = Sequencer(problem, Oracle(problem))
        sequences = [[0], [2]]
        universal._score_moves(problem, seqr, sequences)
        self.assertEqual(sequences, [[2], [0]])
        self.assertTrue(all(seqr.duration(s) <= problem.time_limit for s in sequences))

    def test_score_moves_relocates_to_a_compatible_vehicle(self):
        problem = problem_from_instance(parsed("""2 1 25 2 0 0.4
0 1 2 10 100 M 10
M L
"""))
        seqr = Sequencer(problem, Oracle(problem))
        sequences = [[], [0]]
        universal._score_moves(problem, seqr, sequences)
        self.assertEqual(sequences, [[0], []])

    def test_no_vehicles(self):
        for category, feasible in (("O", True), ("M", False)):
            with self.subTest(category=category):
                instance = parsed(f"2 1 20 0 0 0.4\n0 1 2 10 100 {category} 10\n\n")
                solution = universal.solve(instance)
                self.assertEqual(universal.last_report.valid, feasible)
                self.assertEqual(universal.last_report.optimal, feasible)
                self.assertEqual(not validate_solution(instance, solution), feasible)

    def test_valid_and_within_bound(self):
        instance = parsed(SMALL)
        solution = universal.solve(instance)
        self.assertEqual(validate_solution(instance, solution), [])
        score = calculate_score(instance, solution).score
        self.assertLessEqual(score, universal.last_report.upper_bound + 1e-9)
        self.assertAlmostEqual(score, universal.last_report.best_score, places=9)

    def test_deterministic(self):
        instance = parsed(SMALL)
        first = universal.solve(instance)
        second = universal.solve(instance)
        self.assertEqual([r.junctions for r in first.routes],
                         [r.junctions for r in second.routes])
        self.assertEqual([r.cleaned_street_ids for r in first.routes],
                         [r.cleaned_street_ids for r in second.routes])

    def test_never_worse_than_dp_simple(self):
        from street_cleaning import solve_simple
        instance = parsed(SMALL)
        problem = problem_from_instance(instance)
        base = solve_simple(problem).evaluation.score
        universal.solve(instance)
        self.assertGreaterEqual(universal.last_report.best_score, base - 1e-9)

    def test_impossible_mandatory_is_reported_not_crashing(self):
        instance = parsed(UNREACHABLE)
        solution = universal.solve(instance)
        self.assertFalse(universal.last_report.valid)
        self.assertTrue(any("can never be served" in n for n in universal.last_report.notes))
        self.assertTrue(validate_solution(instance, solution))


class MovesTest(unittest.TestCase):
    """The route-improvement moves must never lose a street, break T or add time."""

    def setUp(self):
        from street_cleaning import Oracle
        from street_cleaning import Sequencer
        from street_cleaning import solve_simple
        self.problem = problem_from_instance(parsed(SMALL))
        self.oracle = Oracle(self.problem)
        self.seqr = Sequencer(self.problem, self.oracle)
        routes = solve_simple(self.problem, self.oracle).routes
        self.seqs = [universal._tasks_of(self.problem, r) for r in routes]

    def check(self, before):
        served = lambda seqs: sorted(o >> 1 for s in seqs for o in s)
        self.assertEqual(served(before), served(self.seqs))
        for seq in self.seqs:
            self.assertLessEqual(self.seqr.duration(seq), self.problem.time_limit)
        self.assertLessEqual(sum(self.seqr.duration(s) for s in self.seqs),
                             sum(self.seqr.duration(s) for s in before))

    def test_two_opt_star(self):
        before = [list(s) for s in self.seqs]
        universal._two_opt_star(self.problem, self.seqr, self.seqs)
        self.check(before)

    def test_block_lns(self):
        before = [list(s) for s in self.seqs]
        universal._block_lns(self.problem, self.seqr, self.seqs)
        self.check(before)

    def test_swap(self):
        before = [list(s) for s in self.seqs]
        universal._swap(self.problem, self.seqr, self.seqs)
        self.check(before)

    def test_cached_insertion_matches_time_limit(self):
        seq = universal._insert_cached(self.problem, self.seqr, [], 30,
                                       {j for j in range(self.problem.num_streets)
                                        if self.problem.category[j] != "C"})
        self.assertLessEqual(self.seqr.duration(seq), self.problem.time_limit)
        self.assertEqual(len({o >> 1 for o in seq}), len(seq))


if __name__ == "__main__":
    unittest.main()
