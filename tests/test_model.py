"""Tests for the investment portfolio's one-step computational kernel."""

from decimal import Decimal as D
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest

from src.model import (
    apply_scenario,
    apply_trades,
    generate_admissible_controls,
    is_admissible,
    is_valid_state,
    load_problem,
)


DATA = Path(__file__).parents[1] / "data" / "variant.json"


class PortfolioModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = load_problem(DATA)

    def test_initial_state(self):
        self.assertEqual(self.problem.initial_state, (D("100"), D("800"), D("400"), D("600")))
        self.assertTrue(is_valid_state(self.problem.initial_state))

    def test_buy_and_sell_fees(self):
        self.assertEqual(apply_trades(self.problem.initial_state, (1, 0, 0), self.problem),
                         (D("125"), D("800"), D("400"), D("574")))
        self.assertEqual(apply_trades(self.problem.initial_state, (-1, 0, 0), self.problem),
                         (D("75"), D("800"), D("400"), D("624")))

    def test_sell_cb2_fee(self):
        self.assertEqual(apply_trades(self.problem.initial_state, (0, -1, 0), self.problem),
                         (D("100"), D("600"), D("400"), D("786")))

    def test_sell_deposit_fee(self):
        self.assertEqual(apply_trades(self.problem.initial_state, (0, 0, -1), self.problem),
                         (D("100"), D("800"), D("300"), D("695")))

    def test_buy_two_different_assets(self):
        self.assertEqual(apply_trades(self.problem.initial_state, (1, 0, 1), self.problem),
                         (D("125"), D("800"), D("500"), D("469")))

    def test_asset_minimum_is_allowed_exactly_at_boundary(self):
        state = (D("55"), D("800"), D("400"), D("600"))
        self.assertTrue(is_admissible(state, (-1, 0, 0), self.problem))
        self.assertEqual(apply_trades(state, (-1, 0, 0), self.problem)[0], D("30"))

    def test_sales_can_fund_purchases(self):
        state = (D("100"), D("800"), D("400"), D("0"))
        self.assertEqual(apply_trades(state, (1, 0, -1), self.problem),
                         (D("125"), D("800"), D("300"), D("69")))

    def test_rejects_negative_cash_and_asset_below_minimum(self):
        self.assertFalse(is_admissible(self.problem.initial_state, (30, 0, 0), self.problem))
        self.assertFalse(is_admissible(self.problem.initial_state, (-3, 0, 0), self.problem))
        with self.assertRaises(ValueError):
            apply_trades(self.problem.initial_state, (30, 0, 0), self.problem)

    def test_control_has_integer_signed_quantity(self):
        self.assertTrue(is_admissible(self.problem.initial_state, (1, -1, 0), self.problem))
        self.assertFalse(is_admissible(self.problem.initial_state, (1.0, 0, 0), self.problem))

    def test_market_transition_for_every_stage_scenario(self):
        traded = apply_trades(self.problem.initial_state, (0, 0, 0), self.problem)
        for stage in self.problem.stages:
            for scenario in stage:
                result = apply_scenario(traded, scenario)
                self.assertEqual(result[:3], tuple(traded[i] * scenario.multipliers[i] for i in range(3)))
                self.assertEqual(result[3], traded[3])
                self.assertTrue(is_valid_state(result))

    def test_post_market_asset_can_be_below_minimum(self):
        scenario = self.problem.stages[0][2]
        state = apply_scenario((D("30"), D("200"), D("100"), D("50")), scenario)
        self.assertEqual(state[0], D("24.00"))
        self.assertTrue(is_valid_state(state))
        self.assertTrue(is_admissible(state, (1, 0, 0), self.problem))

    def test_below_minimum_after_market_with_insufficient_recovery_cash(self):
        state = (D("24"), D("190"), D("100"), D("25"))
        self.assertTrue(is_valid_state(state))
        self.assertFalse(is_admissible(state, (1, 0, 0), self.problem))
        self.assertEqual(list(generate_admissible_controls(state, self.problem)), [])

    def test_generator_contains_no_trade_and_only_admissible_controls(self):
        generated = list(generate_admissible_controls(self.problem.initial_state, self.problem))
        self.assertIn((0, 0, 0), generated)
        self.assertEqual(len(generated), len(set(generated)))
        self.assertTrue(all(is_admissible(self.problem.initial_state, u, self.problem) for u in generated))

    def test_generator_is_unique_and_admissible_for_synthetic_states(self):
        states = (
            self.problem.initial_state,
            (D("24"), D("190"), D("100"), D("100")),
            (D("55"), D("350"), D("250"), D("0")),
        )
        for state in states:
            with self.subTest(state=state):
                generated = list(generate_admissible_controls(state, self.problem))
                self.assertEqual(len(generated), len(set(generated)))
                self.assertTrue(all(is_admissible(state, control, self.problem) for control in generated))

    def test_generator_matches_independent_bounded_brute_force(self):
        state = (D("50"), D("200"), D("100"), D("120"))
        generated = set(generate_admissible_controls(state, self.problem))
        brute = {
            control for control in product(range(-2, 5), repeat=3)
            if is_admissible(state, control, self.problem)
        }
        self.assertEqual(generated, brute)

    def test_initial_generator_matches_independent_complete_enumeration(self):
        state = self.problem.initial_state
        sell_ranges = [
            range(int((state[index] - asset.minimum) // asset.package_size) + 1)
            for index, asset in enumerate(self.problem.assets)
        ]
        independent = set()
        for sells in product(*sell_ranges):
            cash_after_sales = state[3] + sum(
                (asset.package_size - asset.fee) * count
                for asset, count in zip(self.problem.assets, sells)
            )
            buy_ranges = [
                range(1) if sells[index] else
                range(int(cash_after_sales // (asset.package_size + asset.fee)) + 1)
                for index, asset in enumerate(self.problem.assets)
            ]
            for buys in product(*buy_ranges):
                purchase_cost = sum(
                    (asset.package_size + asset.fee) * count
                    for asset, count in zip(self.problem.assets, buys)
                )
                if purchase_cost <= cash_after_sales:
                    independent.add(tuple(
                        -sells[index] if sells[index] else buys[index]
                        for index in range(3)
                    ))

        generated = set(generate_admissible_controls(state, self.problem))
        self.assertEqual(generated, independent)
        self.assertEqual(len(independent), 1502)
        self.assertEqual(len(generated), len(independent))

    def test_invalid_problem_data_rejected(self):
        raw = json.loads(DATA.read_text(encoding="utf-8"))
        raw["stages"][0][0]["probability"] = "0.50"
        with tempfile.TemporaryDirectory() as temp_dir:
            malformed = Path(temp_dir) / "invalid_variant.json"
            malformed.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_problem(malformed)

    def test_invalid_problem_structure_and_values_raise_value_error(self):
        base = json.loads(DATA.read_text(encoding="utf-8"))
        cases = []

        wrong_initial_length = json.loads(json.dumps(base))
        wrong_initial_length["initial_state"] = ["100", "800", "400"]
        cases.append(wrong_initial_length)

        initial_below_minimum = json.loads(json.dumps(base))
        initial_below_minimum["initial_state"][0] = "29"
        cases.append(initial_below_minimum)

        nonfinite_initial = json.loads(json.dumps(base))
        nonfinite_initial["initial_state"][0] = "NaN"
        cases.append(nonfinite_initial)

        negative_initial = json.loads(json.dumps(base))
        negative_initial["initial_state"][3] = "-1"
        cases.append(negative_initial)

        wrong_asset_count = json.loads(json.dumps(base))
        wrong_asset_count["assets"].pop()
        cases.append(wrong_asset_count)

        wrong_scenario_count = json.loads(json.dumps(base))
        wrong_scenario_count["stages"][0].pop()
        cases.append(wrong_scenario_count)

        negative_probability = json.loads(json.dumps(base))
        negative_probability["stages"][0][0]["probability"] = "-0.1"
        negative_probability["stages"][0][1]["probability"] = "0.7"
        cases.append(negative_probability)

        invalid_multiplier = json.loads(json.dumps(base))
        invalid_multiplier["stages"][0][0]["multipliers"][0] = "Infinity"
        cases.append(invalid_multiplier)

        wrong_root = []
        cases.append(wrong_root)

        malformed_asset = json.loads(json.dumps(base))
        malformed_asset["assets"][0]["name"] = None
        cases.append(malformed_asset)

        negative_fee = json.loads(json.dumps(base))
        negative_fee["assets"][0]["fee"] = "-1"
        cases.append(negative_fee)

        negative_multiplier = json.loads(json.dumps(base))
        negative_multiplier["stages"][0][0]["multipliers"][0] = "-0.1"
        cases.append(negative_multiplier)
        with tempfile.TemporaryDirectory() as temp_dir:
            malformed = Path(temp_dir) / "invalid_variant.json"
            for index, value in enumerate(cases):
                with self.subTest(case=index):
                    malformed.write_text(json.dumps(value), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_problem(malformed)


if __name__ == "__main__":
    unittest.main()
