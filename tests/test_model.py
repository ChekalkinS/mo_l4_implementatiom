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

    def test_generator_contains_no_trade_and_only_admissible_controls(self):
        generated = list(generate_admissible_controls(self.problem.initial_state, self.problem))
        self.assertIn((0, 0, 0), generated)
        self.assertEqual(len(generated), len(set(generated)))
        self.assertTrue(all(is_admissible(self.problem.initial_state, u, self.problem) for u in generated))

    def test_generator_matches_independent_bounded_brute_force(self):
        state = (D("50"), D("200"), D("100"), D("120"))
        generated = set(generate_admissible_controls(state, self.problem))
        brute = {
            control for control in product(range(-2, 5), repeat=3)
            if is_admissible(state, control, self.problem)
        }
        self.assertEqual(generated, brute)

    def test_invalid_problem_data_rejected(self):
        raw = json.loads(DATA.read_text(encoding="utf-8"))
        raw["stages"][0][0]["probability"] = "0.50"
        with tempfile.TemporaryDirectory() as temp_dir:
            malformed = Path(temp_dir) / "invalid_variant.json"
            malformed.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_problem(malformed)


if __name__ == "__main__":
    unittest.main()
