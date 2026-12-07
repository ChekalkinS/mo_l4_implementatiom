"""Independent checks of the portfolio dynamic-programming solver."""

from decimal import Decimal as D, localcontext
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest

from src.dp_solver import (
    ComputationLimitExceeded,
    DPSolver,
    NoFeasiblePolicyError,
    terminal_value,
)
from src.model import (
    Asset,
    Problem,
    Scenario,
    State,
    apply_scenario,
    apply_trades,
    generate_admissible_controls,
    load_problem,
)


def small_problem() -> Problem:
    assets = (
        Asset("A", D("1"), D("0.1"), D("1")),
        Asset("B", D("1"), D("0.1"), D("1")),
        Asset("C", D("1"), D("0.1"), D("1")),
    )
    stage_one = (
        Scenario("high", D("0.5"), (D("2"), D("1"), D("1"))),
        Scenario("middle", D("0.3"), (D("1.5"), D("1"), D("1"))),
        Scenario("low", D("0.2"), (D("0.5"), D("1"), D("1"))),
    )
    stage_two = (
        Scenario("up", D("0.2"), (D("1.2"), D("1"), D("1"))),
        Scenario("flat", D("0.5"), (D("1"), D("1"), D("1"))),
        Scenario("down", D("0.3"), (D("0.8"), D("1"), D("1"))),
    )
    return Problem((D("1"), D("1"), D("1"), D("2")), assets, (stage_one, stage_two))


def independent_controls(state: State, problem: Problem):
    """Enumerate controls from direct per-asset bounds and the cash equation."""
    sell_maxima = [
        max(0, int((state[index] - asset.minimum) // asset.package_size))
        for index, asset in enumerate(problem.assets)
    ]
    upper_cash_bound = state[3] + sum(
        max(D("0"), asset.package_size - asset.fee) * sell_maxima[index]
        for index, asset in enumerate(problem.assets)
    )
    choices = []
    for index, asset in enumerate(problem.assets):
        sell_max = sell_maxima[index]
        buy_max = max(0, int(upper_cash_bound // (asset.package_size + asset.fee)))
        choices.append(range(-sell_max, buy_max + 1))
    for control in product(*choices):
        post_assets = tuple(
            state[index] + problem.assets[index].package_size * control[index]
            for index in range(3)
        )
        cash = state[3] + sum(
            (asset.package_size - asset.fee) * (-control[index])
            if control[index] < 0 else
            -(asset.package_size + asset.fee) * control[index]
            for index, asset in enumerate(problem.assets)
        )
        if cash >= 0 and all(
            post_assets[index] >= problem.assets[index].minimum for index in range(3)
        ):
            yield control, (*post_assets, cash)


def independent_full_search(problem: Problem, stage: int, state: State) -> D | None:
    """Unmemoized exhaustive Bellman recursion independent of model helpers."""
    if stage == len(problem.stages):
        best = None
        for _, after_trade in independent_controls(state, problem):
            expected = D("0")
            for scenario in problem.stages[stage - 1]:
                next_state = tuple(
                    after_trade[index] * scenario.multipliers[index] for index in range(3)
                ) + (after_trade[3],)
                expected += scenario.probability * sum(next_state, D("0"))
            if best is None or expected > best:
                best = expected
        return best

    best = None
    for _, after_trade in independent_controls(state, problem):
        expected = D("0")
        feasible = True
        for scenario in problem.stages[stage - 1]:
            next_state = tuple(
                after_trade[index] * scenario.multipliers[index] for index in range(3)
            ) + (after_trade[3],)
            continuation = independent_full_search(problem, stage + 1, next_state)
            if continuation is None:
                feasible = False
                break
            expected += scenario.probability * continuation
        if feasible and (best is None or expected > best):
            best = expected
    return best


def reference_last_stage(problem: Problem, state: State) -> tuple[D | None, tuple[tuple[int, int, int], ...]]:
    """Use the production full-control generator as a test-only last-stage oracle."""
    best = None
    best_controls = []
    for control in generate_admissible_controls(state, problem):
        after_trade = apply_trades(state, control, problem)
        expected = sum(
            (scenario.probability * terminal_value(apply_scenario(after_trade, scenario))
             for scenario in problem.stages[-1]),
            D("0"),
        )
        if best is None or expected > best:
            best = expected
            best_controls = [control]
        elif expected == best:
            best_controls.append(control)
    return best, tuple(best_controls)


class DPSolverTests(unittest.TestCase):
    def test_terminal_function_sums_assets_and_cash(self):
        self.assertEqual(terminal_value((D("1.1"), D("2.2"), D("3.3"), D("4.4"))), D("11.0"))

    def test_bellman_matches_independent_full_enumeration(self):
        problem = small_problem()
        expected = independent_full_search(problem, 1, problem.initial_state)
        actual = DPSolver(problem).solve()
        self.assertIsNotNone(expected)
        self.assertEqual(actual, expected)

    def test_maximum_control_and_scenario_probabilities(self):
        problem = small_problem()
        solver = DPSolver(problem)
        self.assertEqual(solver.solve(), D("5.9380"))
        self.assertEqual(solver.optimal_controls(1, problem.initial_state), ((1, 0, 0),))

    def test_memoization_returns_cached_value(self):
        problem = small_problem()
        solver = DPSolver(problem)
        first = solver.solve()
        states_before = solver.stats.computed_states
        hits_before = solver.stats.cache_hits
        self.assertEqual(solver.value(1, problem.initial_state), first)
        self.assertEqual(solver.stats.computed_states, states_before)
        self.assertGreater(solver.stats.cache_hits, hits_before)

    def test_terminal_values_are_memoized_by_stage_and_exact_state(self):
        problem = small_problem()
        solver = DPSolver(problem)
        state = (D("1.10"), D("2.20"), D("3.30"), D("4.40"))
        terminal_stage = len(problem.stages) + 1
        self.assertEqual(solver.value(terminal_stage, state), D("11.00"))
        entries = solver.stats.cache_entries
        self.assertEqual(solver.value(terminal_stage, state), D("11.00"))
        self.assertEqual(solver.stats.cache_entries, entries)
        self.assertEqual(solver.stats.cache_hits, 1)

    def test_variant_states_are_encoded_exactly_on_the_1e4_grid(self):
        problem = load_problem(Path(__file__).parents[1] / "data" / "variant.json")
        solver = DPSolver(problem)
        initial = problem.initial_state
        first_control = next(generate_admissible_controls(initial, problem))
        post_trade = apply_trades(initial, first_control, problem)
        scenario_states = tuple(
            apply_scenario(post_trade, scenario) for scenario in problem.stages[0]
        )

        with localcontext() as context:
            context.prec = 3
            initial_key = solver._cache_key(1, initial)
            self.assertEqual(initial_key, (1, 0, 1_000_000, 8_000_000, 4_000_000, 6_000_000))
            for state in scenario_states:
                key = solver._cache_key(2, state)
                self.assertEqual(key[1], 0)
                encoded = key[2:]
                for value, units in zip(state, encoded):
                    numerator, denominator = value.as_integer_ratio()
                    self.assertEqual(numerator * 10_000, units * denominator)

    def test_compact_cache_distinguishes_states_by_one_grid_unit(self):
        solver = DPSolver(small_problem())
        stage = len(solver.problem.stages) + 1
        first = (D("1"), D("0"), D("0"), D("0"))
        second = (D("1.0001"), D("0"), D("0"), D("0"))
        self.assertNotEqual(solver._cache_key(stage, first), solver._cache_key(stage, second))
        solver.value(stage, first)
        solver.value(stage, second)
        self.assertEqual(solver.stats.cache_entries, 2)

    def test_out_of_grid_high_precision_state_uses_exact_fallback(self):
        solver = DPSolver(small_problem())
        stage = len(solver.problem.stages) + 1
        state = (D("1.0000000000000000000000000000000000000001"), D("0"), D("0"), D("0"))
        with localcontext() as context:
            context.prec = 6
            key = solver._cache_key(stage, state)
            self.assertEqual(key[1], 1)
            value = solver.value(stage, state)
        self.assertEqual(value, state[0])
        self.assertEqual(solver.stats.cache_entries, 1)

    def test_numerically_equal_decimal_formats_share_compact_and_fallback_keys(self):
        solver = DPSolver(small_problem())
        stage = len(solver.problem.stages) + 1
        compact_a = (D("1.25"), D("0"), D("0"), D("0"))
        compact_b = (D("1.2500"), D("0.00"), D("0E-9"), D("0"))
        fallback_a = (D("1.00001"), D("0"), D("0"), D("0"))
        fallback_b = (D("1.0000100"), D("0.0"), D("0E-8"), D("0"))

        self.assertEqual(solver._cache_key(stage, compact_a), solver._cache_key(stage, compact_b))
        self.assertEqual(solver._cache_key(stage, fallback_a), solver._cache_key(stage, fallback_b))
        self.assertEqual(solver.value(stage, compact_a), solver.value(stage, compact_b))
        self.assertEqual(solver.value(stage, fallback_a), solver.value(stage, fallback_b))
        self.assertEqual(solver.stats.cache_entries, 2)
        self.assertEqual(solver.stats.cache_hits, 2)

    def test_cache_does_not_round_distinct_decimal_states(self):
        solver = DPSolver(small_problem())
        stage = len(solver.problem.stages) + 1
        first = (D("1.0000000000000000000000000000000000000001"), D("0"), D("0"), D("0"))
        second = (D("1.0000000000000000000000000000000000000002"), D("0"), D("0"), D("0"))
        self.assertNotEqual(solver.value(stage, first), solver.value(stage, second))
        self.assertEqual(solver.stats.cache_entries, 2)

    def test_diagnostic_limit_interrupts_without_returning_a_value(self):
        solver = DPSolver(small_problem(), max_states=1)
        with self.assertRaises(ComputationLimitExceeded):
            solver.solve()
        self.assertEqual(solver.stats.states_started, 1)
        self.assertEqual(solver.stats.computed_states, 0)

    def test_state_without_any_feasible_control_has_no_policy(self):
        problem = small_problem()
        blocked_state = (D("0.5"), D("1"), D("1"), D("0"))
        with self.assertRaises(NoFeasiblePolicyError):
            DPSolver(problem).value(1, blocked_state)

    def test_strategy_branches_and_decimal_json(self):
        problem = small_problem()
        solver = DPSolver(problem)
        strategy = solver.strategy()
        self.assertEqual(strategy["stage"], 1)
        self.assertEqual(strategy["optimal_controls"], [[1, 0, 0]])
        branches = strategy["choices"][0]["branches"]
        self.assertEqual([branch["scenario"] for branch in branches], ["high", "middle", "low"])
        self.assertEqual(sum((D(item["probability"]) for item in branches), D("0")), D("1.0"))
        self.assertTrue(all(item["continuation"]["stage"] == 2 for item in branches))
        with tempfile.TemporaryDirectory() as temp_dir:
            path = solver.save_strategy(Path(temp_dir) / "strategy.json")
            stored = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(stored["bellman_value"], "5.9380")
        self.assertTrue(all(isinstance(value, str) for value in stored["state"]))

    def test_scenario_weights_change_expected_result(self):
        problem = small_problem()
        result = DPSolver(problem).solve()
        changed_scenarios = (
            Scenario("high", D("0.2"), (D("2"), D("1"), D("1"))),
            Scenario("middle", D("0.3"), (D("1.5"), D("1"), D("1"))),
            Scenario("low", D("0.5"), (D("0.5"), D("1"), D("1"))),
        )
        changed = Problem(problem.initial_state, problem.assets, (changed_scenarios, problem.stages[1]))
        self.assertNotEqual(result, DPSolver(changed).solve())

    def test_decimal_precision_exceeds_default_context(self):
        precise = D("1.12345678901234567890123456789012345678901234567890")
        assets = (
            Asset("A", D("1"), D("1"), precise),
            Asset("B", D("1"), D("1"), D("0")),
            Asset("C", D("1"), D("1"), D("0")),
        )
        state = (precise, D("0"), D("0"), D("0"))
        scenario = Scenario("fixed", D("1"), (D("1"), D("1"), D("1")))
        self.assertEqual(DPSolver(Problem(state, assets, ((scenario,),))).solve(), precise)

    def test_all_equal_maximizers_are_preserved(self):
        assets = tuple(Asset(name, D("1"), D("0"), D("1")) for name in ("A", "B", "C"))
        fixed_scenarios = (
            Scenario("fixed-a", D("0.2"), (D("1"), D("1"), D("1"))),
            Scenario("fixed-b", D("0.3"), (D("1"), D("1"), D("1"))),
            Scenario("fixed-c", D("0.5"), (D("1"), D("1"), D("1"))),
        )
        problem = Problem((D("1"), D("1"), D("1"), D("2")), assets, (fixed_scenarios,))
        solver = DPSolver(problem)
        controls = solver.optimal_controls(1, problem.initial_state)
        self.assertEqual(len(controls), 10)
        self.assertTrue(all(solver.value(1, problem.initial_state) == D("5") for _ in controls))

    def test_last_stage_no_trade_is_optimal_when_minima_are_met(self):
        problem = load_problem(Path(__file__).parents[1] / "data" / "variant.json")
        solver = DPSolver(problem)
        controls = solver.optimal_controls(3, problem.initial_state)
        self.assertEqual(controls, ((0, 0, 0),))

    def test_last_stage_value_is_cached_without_caching_controls(self):
        problem = load_problem(Path(__file__).parents[1] / "data" / "variant.json")
        solver = DPSolver(problem)
        state = problem.initial_state
        value = solver.value(3, state)
        self.assertEqual(solver._values[solver._cache_key(3, state)], value)
        self.assertNotIn(solver._cache_key(3, state), solver._controls)

    def test_unlimited_final_stage_cache_reports_hits_and_preserves_default(self):
        problem = small_problem()
        state = (D("1"), D("1"), D("1"), D("2"))
        default_solver = DPSolver(problem)
        explicit_solver = DPSolver(problem, max_stage3_cache_entries=None)

        self.assertEqual(default_solver.value(2, state), explicit_solver.value(2, state))
        self.assertEqual(default_solver.value(2, state), explicit_solver.value(2, state))
        self.assertEqual(default_solver._values, explicit_solver._values)
        self.assertEqual(default_solver._controls, explicit_solver._controls)
        self.assertEqual(default_solver.stats.final_stage_cache_hits, 1)
        self.assertEqual(default_solver.stats.final_stage_cache_misses, 1)
        self.assertEqual(default_solver.stats.final_stage_cache_evictions, 0)
        self.assertEqual(default_solver.stats.final_stage_cache_max_size, 1)

    def test_final_stage_lru_evicts_least_recently_used_and_recomputes(self):
        problem = small_problem()
        states = (
            (D("1"), D("1"), D("1"), D("2")),
            (D("1.1"), D("1"), D("1"), D("2")),
            (D("1.2"), D("1"), D("1"), D("2")),
        )
        solver = DPSolver(problem, max_stage3_cache_entries=2)
        reference = DPSolver(problem)

        values = {state: reference.value(2, state) for state in states}
        self.assertEqual(solver.value(2, states[0]), values[states[0]])
        self.assertEqual(solver.value(2, states[1]), values[states[1]])
        self.assertEqual(solver.value(2, states[0]), values[states[0]])  # refresh state 0
        self.assertEqual(solver.value(2, states[2]), values[states[2]])  # evicts state 1

        keys = [solver._cache_key(2, state) for state in states]
        self.assertIn(keys[0], solver._values)
        self.assertNotIn(keys[1], solver._values)
        self.assertIn(keys[2], solver._values)
        self.assertEqual(solver.value(2, states[1]), values[states[1]])
        self.assertLessEqual(solver.stats.final_stage_cache_max_size, 2)
        self.assertEqual(solver.stats.final_stage_cache_max_size, 2)
        self.assertEqual(solver.stats.final_stage_cache_evictions, 2)
        self.assertEqual(solver.stats.final_stage_cache_misses, 4)
        self.assertEqual(solver.stats.final_stage_cache_hits, 1)
        self.assertEqual(solver.stats.final_stage_value_computations, 4)

    def test_zero_final_stage_cache_disables_storage_not_computation(self):
        problem = small_problem()
        state = problem.initial_state
        limited = DPSolver(problem, max_stage3_cache_entries=0)
        unlimited = DPSolver(problem)

        self.assertEqual(limited.value(2, state), unlimited.value(2, state))
        self.assertEqual(limited.value(2, state), unlimited.value(2, state))
        self.assertEqual(limited.stats.final_stage_cache_max_size, 0)
        self.assertEqual(limited.stats.final_stage_cache_hits, 0)
        self.assertEqual(limited.stats.final_stage_cache_misses, 2)
        self.assertEqual(limited.stats.final_stage_value_computations, 2)
        self.assertFalse(any(key[0] == 2 for key in limited._values))

    def test_bounded_final_stage_cache_preserves_controls_and_other_stage_values(self):
        problem = load_problem(Path(__file__).parents[1] / "data" / "variant.json")
        solver = DPSolver(problem, max_stage3_cache_entries=1)
        state = problem.initial_state

        value = solver.value(2, state)
        stage_two_key = solver._cache_key(2, state)
        stage_three_keys = [key for key in solver._values if key[0] == 3]
        self.assertIn(stage_two_key, solver._values)
        self.assertIn(stage_two_key, solver._controls)
        self.assertEqual(solver._values[stage_two_key], value)
        self.assertLessEqual(len(stage_three_keys), 1)

    def test_bounded_final_stage_cache_restores_strategy_after_evictions(self):
        problem = small_problem()
        limited = DPSolver(problem, max_stage3_cache_entries=1)
        unlimited = DPSolver(problem)

        limited_strategy = limited.strategy()
        unlimited_strategy = unlimited.strategy()
        self.assertEqual(limited_strategy, unlimited_strategy)
        self.assertGreater(limited.stats.final_stage_cache_evictions, 0)
        self.assertLessEqual(limited.stats.final_stage_cache_max_size, 1)

    def test_bounded_final_stage_cache_preserves_all_equal_optima(self):
        assets = tuple(Asset(name, D("1"), D("0"), D("1")) for name in ("A", "B", "C"))
        fixed = (Scenario("fixed", D("1"), (D("1"), D("1"), D("1"))),)
        problem = Problem((D("1"), D("1"), D("1"), D("2")), assets,
                          (fixed, fixed, fixed))
        state = problem.initial_state
        reference = DPSolver(problem)
        limited = DPSolver(problem, max_stage3_cache_entries=0)

        reference_controls = reference.optimal_controls(3, state)
        self.assertEqual(limited.value(3, state), reference.value(3, state))
        self.assertEqual(set(limited.optimal_controls(3, state)), set(reference_controls))
        self.assertEqual(len(limited.optimal_controls(3, state)), 10)

    def test_bounded_cache_recomputation_keeps_decimal_precision_and_ties(self):
        assets = tuple(Asset(name, D("1"), D("0"), D("0")) for name in ("A", "B", "C"))
        fixed = (Scenario("fixed", D("1"), (D("1"), D("1"), D("1"))),)
        problem = Problem(
            (D("0.1234567890123456789012345678901234567890123456"),
             D("0.2345678901234567890123456789012345678901234567"),
             D("0.3456789012345678901234567890123456789012345678"), D("2")),
            assets, (fixed, fixed, fixed),
        )
        state = problem.initial_state
        other_state = (state[0], state[1], state[2], D("3"))
        solver = DPSolver(problem, precision=50, max_stage3_cache_entries=1)

        with localcontext() as reference_context:
            reference_context.prec = 50
            expected_value, expected_controls = reference_last_stage(problem, state)
        with localcontext() as context:
            context.prec = 7
            actual_value = solver.value(3, state)
            solver.value(3, other_state)  # evict `state`
            recomputed_value = solver.value(3, state)
            controls = solver.optimal_controls(3, state)

        self.assertEqual(actual_value, expected_value)
        self.assertEqual(recomputed_value, expected_value)
        self.assertEqual(set(controls), set(expected_controls))
        self.assertEqual(len(controls), 10)
        self.assertGreater(solver.stats.final_stage_cache_evictions, 0)

    def test_invalid_final_stage_cache_limits_are_rejected(self):
        problem = small_problem()
        for invalid in (-1, 1.5, True):
            with self.subTest(limit=invalid):
                with self.assertRaises(ValueError):
                    DPSolver(problem, max_stage3_cache_entries=invalid)

    def test_last_stage_buys_only_minimum_required_packages(self):
        problem = load_problem(Path(__file__).parents[1] / "data" / "variant.json")
        state = (D("24"), D("684"), D("400"), D("648"))
        solver = DPSolver(problem)
        self.assertEqual(solver.optimal_controls(3, state), ((1, 0, 0),))

    def test_last_stage_selects_least_costly_funding_sale_and_respects_fees(self):
        problem = load_problem(Path(__file__).parents[1] / "data" / "variant.json")
        state = (D("24"), D("350"), D("200"), D("0"))
        solver = DPSolver(problem)
        controls = solver.optimal_controls(3, state)
        self.assertEqual(controls, ((1, 0, -1),))
        self.assertGreaterEqual(apply_trades(state, controls[0], problem)[3], D("0"))
        self.assertEqual(apply_trades(state, controls[0], problem),
                         (D("49"), D("350"), D("100"), D("69")))

    def test_last_stage_never_sells_an_asset_below_minimum(self):
        problem = load_problem(Path(__file__).parents[1] / "data" / "variant.json")
        state = (D("24"), D("350"), D("200"), D("0"))
        controls = DPSolver(problem).optimal_controls(3, state)
        self.assertTrue(all(control[0] >= 0 for control in controls))

    def test_last_stage_reports_impossible_recovery(self):
        problem = load_problem(Path(__file__).parents[1] / "data" / "variant.json")
        state = (D("24"), D("149"), D("100"), D("0"))
        with self.assertRaises(NoFeasiblePolicyError):
            DPSolver(problem).value(3, state)

    def test_last_stage_specialization_matches_full_generator_on_multiple_states(self):
        source_problem = load_problem(Path(__file__).parents[1] / "data" / "variant.json")
        source_states = (
            source_problem.initial_state,
            (D("24"), D("684"), D("400"), D("648")),
            (D("24"), D("350"), D("200"), D("0")),
            (D("24"), D("149"), D("100"), D("0")),
        )
        cases = [(source_problem, 3, state) for state in source_states]
        mini = small_problem()
        cases.extend((mini, 2, state) for state in (
            mini.initial_state,
            (D("0.5"), D("3"), D("1"), D("0")),
            (D("1"), D("2"), D("1"), D("0.5")),
        ))

        for problem, stage, state in cases:
            with self.subTest(stage=stage, state=state):
                reference_value, reference_controls = reference_last_stage(problem, state)
                solver = DPSolver(problem)
                if reference_value is None:
                    with self.assertRaises(NoFeasiblePolicyError):
                        solver.value(stage, state)
                    continue
                self.assertEqual(solver.value(stage, state), reference_value)
                self.assertEqual(set(solver.optimal_controls(stage, state)), set(reference_controls))

    def test_lazy_last_stage_controls_match_full_generator_on_multiple_states(self):
        problem = load_problem(Path(__file__).parents[1] / "data" / "variant.json")
        states = (
            problem.initial_state,
            (D("24"), D("684"), D("400"), D("648")),
            (D("24"), D("350"), D("200"), D("0")),
        )
        for state in states:
            with self.subTest(state=state):
                expected_value, expected_controls = reference_last_stage(problem, state)
                solver = DPSolver(problem)
                self.assertEqual(solver.value(3, state), expected_value)
                self.assertNotIn(solver._cache_key(3, state), solver._controls)
                self.assertEqual(
                    set(solver.optimal_controls(3, state)), set(expected_controls)
                )
                self.assertNotIn(solver._cache_key(3, state), solver._controls)

    def test_repeated_lazy_control_recovery_does_not_recompute_bellman_value(self):
        problem = load_problem(Path(__file__).parents[1] / "data" / "variant.json")
        state = problem.initial_state
        solver = DPSolver(problem)
        value = solver.value(3, state)
        before = solver.stats

        first = solver.optimal_controls(3, state)
        middle = solver.stats
        second = solver.optimal_controls(3, state)
        after = solver.stats

        self.assertEqual(first, second)
        self.assertEqual(solver._values[solver._cache_key(3, state)], value)
        self.assertEqual(before.computed_states, middle.computed_states)
        self.assertEqual(middle.computed_states, after.computed_states)
        self.assertEqual(before.controls_examined, middle.controls_examined)
        self.assertEqual(middle.controls_examined, after.controls_examined)
        self.assertEqual(before.scenario_transitions, after.scenario_transitions)
        self.assertEqual(before.cache_entries, after.cache_entries)
        self.assertNotIn(solver._cache_key(3, state), solver._controls)

    def test_lazy_last_stage_recovery_preserves_all_equal_optima(self):
        assets = tuple(Asset(name, D("1"), D("0"), D("1")) for name in ("A", "B", "C"))
        fixed = (Scenario("fixed", D("1"), (D("1"), D("1"), D("1"))),)
        problem = Problem((D("1"), D("1"), D("1"), D("2")), assets,
                          (fixed, fixed, fixed))
        solver = DPSolver(problem)
        state = problem.initial_state
        value = solver.value(3, state)
        controls = solver.optimal_controls(3, state)
        self.assertEqual(value, D("5"))
        self.assertEqual(len(controls), 10)
        _, reference_controls = reference_last_stage(problem, state)
        self.assertEqual(set(controls), set(reference_controls))
        self.assertNotIn(solver._cache_key(3, state), solver._controls)

    def test_lazy_recovery_uses_solver_decimal_precision_for_all_ties(self):
        assets = tuple(Asset(name, D("1"), D("0"), D("0")) for name in ("A", "B", "C"))
        fixed = (Scenario("fixed", D("1"), (D("1"), D("1"), D("1"))),)
        state = (
            D("0.1234567890123456789012345678901234567890123456"),
            D("0.2345678901234567890123456789012345678901234567"),
            D("0.3456789012345678901234567890123456789012345678"),
            D("2"),
        )
        problem = Problem(state, assets, (fixed, fixed, fixed))
        solver = DPSolver(problem, precision=50)

        with localcontext() as global_context:
            global_context.prec = 7
            value = solver.value(3, state)
            self.assertEqual(solver._values[solver._cache_key(3, state)], value)
            with localcontext() as reference_context:
                reference_context.prec = 50
                _, reference_controls = reference_last_stage(problem, state)
            controls = solver.optimal_controls(3, state)

        self.assertEqual(len(reference_controls), 10)
        self.assertEqual(set(controls), set(reference_controls))
        self.assertEqual(len(controls), 10)
        self.assertNotIn(solver._cache_key(3, state), solver._controls)

    def test_strategy_reconstructs_third_stage_controls_lazily(self):
        two_stage = small_problem()
        problem = Problem(
            two_stage.initial_state,
            two_stage.assets,
            (*two_stage.stages, two_stage.stages[-1]),
        )
        solver = DPSolver(problem)
        strategy = solver.strategy()

        pending = [strategy]
        final_nodes = []
        while pending:
            node = pending.pop()
            if node["stage"] == 3:
                final_nodes.append(node)
            for choice in node.get("choices", []):
                pending.extend(branch["continuation"] for branch in choice["branches"])
        self.assertTrue(final_nodes)
        self.assertTrue(all(node["optimal_controls"] for node in final_nodes))
        self.assertTrue(all(
            solver._cache_key(3, tuple(D(value) for value in node["state"]))
            not in solver._controls
            for node in final_nodes
        ))


if __name__ == "__main__":
    unittest.main()
