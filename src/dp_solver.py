"""Memoized dynamic programming solver for the investment portfolio model."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from decimal import Decimal, localcontext
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

from src.model import (
    Control,
    Problem,
    Scenario,
    State,
    apply_scenario,
    apply_trades,
    generate_admissible_controls,
    is_admissible,
    is_valid_state,
)

CacheKey = tuple[int, int, int, int, int, int] | tuple[int, int, State]
_CACHE_SCALE = 10_000
_COMPACT_KEY = 0
_DECIMAL_KEY = 1


@dataclass(frozen=True)
class SolverStats:
    """Work counters accumulated by a solver instance."""

    computed_states: int
    states_started: int
    cache_entries: int
    calls: int
    cache_hits: int
    controls_examined: int
    scenario_transitions: int
    elapsed_seconds: float
    current_stage: int | None
    states_by_stage: tuple[tuple[int, int], ...]
    final_stage_cache_hits: int
    final_stage_cache_misses: int
    final_stage_cache_evictions: int
    final_stage_value_computations: int
    final_stage_cache_max_size: int


class ComputationLimitExceeded(RuntimeError):
    """Raised when a configured diagnostic state limit interrupts a solve."""


class NoFeasiblePolicyError(RuntimeError):
    """Raised when no policy can satisfy constraints on every future branch."""


def terminal_value(state: State, *, precision: int = 50) -> Decimal:
    """Return terminal capital, the sum of all assets and available cash."""
    if not is_valid_state(state):
        raise ValueError("terminal state must contain four finite nonnegative Decimal values")
    if precision < 1:
        raise ValueError("precision must be positive")
    with localcontext() as context:
        context.prec = precision
        return sum(state, Decimal("0"))


class DPSolver:
    """Solve the finite-horizon problem with exact-state memoization.

    All controls attaining the maximum are retained for non-final stages. At
    the final decision stage, controls are reconstructed on demand to keep the
    value cache compact. The control generator's deterministic order is also
    used to choose the first control for display.
    `max_stage3_cache_entries` optionally bounds final-decision values with LRU;
    `None` preserves unlimited caching and zero disables storage.
    `max_states` is an optional diagnostic stop, never a pruning rule.
    """

    def __init__(self, problem: Problem, *, precision: int = 50,
                 max_states: int | None = None,
                 max_stage3_cache_entries: int | None = None) -> None:
        if precision < 1:
            raise ValueError("precision must be positive")
        if max_states is not None and max_states < 1:
            raise ValueError("max_states must be positive or None")
        if (max_stage3_cache_entries is not None and
                (type(max_stage3_cache_entries) is not int or max_stage3_cache_entries < 0)):
            raise ValueError("max_stage3_cache_entries must be a nonnegative integer or None")
        self.problem = problem
        self.precision = precision
        self.max_states = max_states
        self.max_stage3_cache_entries = max_stage3_cache_entries
        self._values: dict[CacheKey, Decimal | None] = {}
        self._controls: dict[CacheKey, tuple[Control, ...]] = {}
        self._stage3_lru: OrderedDict[CacheKey, None] | None = (
            OrderedDict() if max_stage3_cache_entries is not None else None
        )
        self._calls = 0
        self._cache_hits = 0
        self._computed_states = 0
        self._states_started = 0
        self._controls_examined = 0
        self._scenario_transitions = 0
        self._final_stage_cache_hits = 0
        self._final_stage_cache_misses = 0
        self._final_stage_cache_evictions = 0
        self._final_stage_value_computations = 0
        self._final_stage_cache_size = 0
        self._final_stage_cache_max_size = 0
        self._started_at: float | None = None
        self._current_stage: int | None = None

    @property
    def stats(self) -> SolverStats:
        """Return current counters and elapsed wall-clock time."""
        elapsed = 0.0 if self._started_at is None else perf_counter() - self._started_at
        stage_counts: dict[int, int] = {}
        for key in self._values:
            stage = key[0]
            stage_counts[stage] = stage_counts.get(stage, 0) + 1
        return SolverStats(
            computed_states=self._computed_states,
            states_started=self._states_started,
            cache_entries=len(self._values),
            calls=self._calls,
            cache_hits=self._cache_hits,
            controls_examined=self._controls_examined,
            scenario_transitions=self._scenario_transitions,
            elapsed_seconds=elapsed,
            current_stage=self._current_stage,
            states_by_stage=tuple(sorted(stage_counts.items())),
            final_stage_cache_hits=self._final_stage_cache_hits,
            final_stage_cache_misses=self._final_stage_cache_misses,
            final_stage_cache_evictions=self._final_stage_cache_evictions,
            final_stage_value_computations=self._final_stage_value_computations,
            final_stage_cache_max_size=self._final_stage_cache_max_size,
        )

    def estimated_cache_bytes(self) -> int:
        """Estimate shallow Python memory held by memo dictionaries.

        This intentionally excludes scalar objects referenced from the state
        payload (Decimal components or compact integer units), allocator
        overhead, and objects shared with the input problem. Use
        `tracemalloc` and `sys.getsizeof` graph inspection for fuller estimates.
        """
        total = sys.getsizeof(self._values) + sys.getsizeof(self._controls)
        if self._stage3_lru is not None:
            total += sys.getsizeof(self._stage3_lru)
        for key, value in self._values.items():
            total += sys.getsizeof(key) + sys.getsizeof(value)
            total += self._cache_key_payload_size(key)
        for key, controls in self._controls.items():
            total += sys.getsizeof(key) + sys.getsizeof(controls)
            total += self._cache_key_payload_size(key)
            total += sum(sys.getsizeof(control) for control in controls)
        return total

    @staticmethod
    def _cache_key_payload_size(key: CacheKey) -> int:
        """Return nested state-tuple size, excluding its scalar components."""
        if key[1] == _COMPACT_KEY:
            return 0
        return sys.getsizeof(key[2])

    @staticmethod
    def _cache_key(stage: int, state: State) -> CacheKey:
        """Encode 1e-4-grid states as integer units, with an exact fallback.

        The ratio check uses integer arithmetic and is independent of the
        active Decimal context. Out-of-grid states retain their Decimal tuple,
        whose equality and hashing preserve Decimal's numeric equivalence.
        """
        scaled: list[int] = []
        for component in state:
            numerator, denominator = component.as_integer_ratio()
            scaled_numerator = numerator * _CACHE_SCALE
            units, remainder = divmod(scaled_numerator, denominator)
            if remainder:
                return (stage, _DECIMAL_KEY, state)
            scaled.append(units)
        return (stage, _COMPACT_KEY, scaled[0], scaled[1], scaled[2], scaled[3])

    def value(self, stage: int, state: State) -> Decimal:
        """Compute the Bellman value at a 1-based stage and exact state."""
        self._validate_request(stage, state)
        if self._started_at is None:
            self._started_at = perf_counter()
        with localcontext() as context:
            context.prec = self.precision
            result = self._value(stage, state)
        if result is None:
            raise NoFeasiblePolicyError(
                f"no feasible continuation policy from stage {stage}, state {state}"
            )
        return result

    def solve(self, initial_state: State | None = None) -> Decimal:
        """Compute the expected terminal capital from stage 1."""
        state = self.problem.initial_state if initial_state is None else initial_state
        return self.value(1, state)

    def optimal_controls(self, stage: int, state: State) -> tuple[Control, ...]:
        """Return every maximizing control for the given stage and state."""
        if stage == len(self.problem.stages) + 1:
            raise ValueError("terminal stage has no controls")
        self.value(stage, state)
        return self._controls_for(stage, state)

    def strategy(self, initial_state: State | None = None) -> dict[str, Any]:
        """Build the complete conditional scenario tree for optimal controls."""
        state = self.problem.initial_state if initial_state is None else initial_state
        self.solve(state)
        with localcontext() as context:
            context.prec = self.precision
            return self._strategy_node(1, state)

    def save_strategy(self, path: str | Path,
                      initial_state: State | None = None) -> Path:
        """Write a full strategy tree to JSON, encoding decimal values as strings."""
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(self.strategy(initial_state), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return output

    def _value(self, stage: int, state: State) -> Decimal | None:
        self._calls += 1
        self._current_stage = stage
        key = self._cache_key(stage, state)
        final_stage = len(self.problem.stages)
        is_final_decision = stage == final_stage
        if key in self._values:
            self._cache_hits += 1
            if is_final_decision:
                self._final_stage_cache_hits += 1
                self._touch_final_stage_cache_key(key)
            return self._values[key]
        if is_final_decision:
            self._final_stage_cache_misses += 1

        if self.max_states is not None and self._states_started >= self.max_states:
            raise ComputationLimitExceeded(
                f"diagnostic limit of {self.max_states} states reached at stage {stage}"
            )
        self._states_started += 1

        if stage == len(self.problem.stages) + 1:
            result = terminal_value(state, precision=self.precision)
            self._values[key] = result
            self._computed_states += 1
            return result

        if is_final_decision:
            self._final_stage_value_computations += 1
            result, _ = self._last_stage_value(state)
            self._store_final_stage_value(key, result)
            self._computed_states += 1
            return result

        best_value: Decimal | None = None
        best_controls: list[Control] = []
        scenarios = self.problem.stages[stage - 1]
        for control in generate_admissible_controls(state, self.problem):
            self._controls_examined += 1
            post_trade = apply_trades(state, control, self.problem)
            expected_value = Decimal("0")
            feasible = True
            for scenario in scenarios:
                next_state = apply_scenario(post_trade, scenario)
                self._scenario_transitions += 1
                continuation = self._value(stage + 1, next_state)
                if continuation is None:
                    feasible = False
                    break
                expected_value += scenario.probability * continuation
            if not feasible:
                continue
            if best_value is None or expected_value > best_value:
                best_value = expected_value
                best_controls = [control]
            elif expected_value == best_value:
                best_controls.append(control)

        self._values[key] = best_value
        self._controls[key] = tuple(best_controls)
        self._computed_states += 1
        return best_value

    def _store_final_stage_value(self, key: CacheKey, value: Decimal | None) -> None:
        """Store a final-decision value and evict the least-recently-used entry."""
        limit = self.max_stage3_cache_entries
        if limit == 0:
            return
        self._values[key] = value
        self._final_stage_cache_size += 1
        if self._stage3_lru is not None:
            self._stage3_lru[key] = None
            while len(self._stage3_lru) > limit:
                evicted_key, _ = self._stage3_lru.popitem(last=False)
                del self._values[evicted_key]
                self._final_stage_cache_size -= 1
                self._final_stage_cache_evictions += 1
        self._final_stage_cache_max_size = max(
            self._final_stage_cache_max_size, self._final_stage_cache_size,
        )

    def _touch_final_stage_cache_key(self, key: CacheKey) -> None:
        """Refresh LRU recency when a cached final-stage value is inspected."""
        if self._stage3_lru is not None and key in self._stage3_lru:
            self._stage3_lru.move_to_end(key)

    def _last_stage_value(
        self, state: State, *, target_value: Decimal | None = None,
        record_stats: bool = True,
    ) -> tuple[Decimal | None, tuple[Control, ...]]:
        """Optimize the final stage from expected package effects.

        When every optional package trade has nonpositive expected effect,
        negative-effect purchases can be omitted except for the minimum buys
        required to restore post-trade asset minima. Sales are then considered
        only as needed for cash, with exact bounded enumeration. When
        `target_value` is supplied, use the cached Bellman value to collect
        every control attaining it without recomputing the maximum; set
        `record_stats=False` for this inspection-only path.
        """
        scenarios = self.problem.stages[-1]
        probability_sum = sum((item.probability for item in scenarios), Decimal("0"))
        if probability_sum != Decimal("1"):
            raise ValueError("last-stage scenario probabilities must sum exactly to 1")

        expected_multipliers = tuple(
            sum((item.probability * item.multipliers[index] for item in scenarios), Decimal("0"))
            for index in range(3)
        )
        buy_effects = tuple(
            asset.package_size * (expected_multipliers[index] - Decimal("1")) - asset.fee
            for index, asset in enumerate(self.problem.assets)
        )
        sell_effects = tuple(
            asset.package_size * (Decimal("1") - expected_multipliers[index]) - asset.fee
            for index, asset in enumerate(self.problem.assets)
        )
        if any(effect > 0 for effect in (*buy_effects, *sell_effects)):
            raise ValueError(
                "last-stage specialization requires nonpositive optional package effects"
            )

        required_buys = tuple(
            _ceil_decimal_ratio(asset.minimum - state[index], asset.package_size)
            if state[index] < asset.minimum else 0
            for index, asset in enumerate(self.problem.assets)
        )
        required_cash = sum(
            (asset.package_size + asset.fee) * count
            for asset, count in zip(self.problem.assets, required_buys)
        )
        no_trade_value = state[3] + sum(
            state[index] * expected_multipliers[index] for index in range(3)
        )
        has_deficit = any(required_buys)

        if not has_deficit and all(effect < 0 for effect in (*buy_effects, *sell_effects)):
            if record_stats:
                self._controls_examined += 1
            return (no_trade_value if target_value is None else target_value), ((0, 0, 0),)

        if (has_deficit and state[3] >= required_cash and
                all(effect < 0 for effect in (*buy_effects, *sell_effects))):
            control = tuple(required_buys)
            if is_admissible(state, control, self.problem):
                if record_stats:
                    self._controls_examined += 1
                value = target_value if target_value is not None else no_trade_value + sum(
                    buy_effects[index] * required_buys[index] for index in range(3)
                )
                return value, (control,)

        sale_limits = tuple(
            _floor_decimal_ratio(state[index] - asset.minimum, asset.package_size)
            if not required_buys[index] and state[index] >= asset.minimum else 0
            for index, asset in enumerate(self.problem.assets)
        )
        sale_ranges = tuple(range(limit + 1) for limit in sale_limits)

        best_value: Decimal | None = target_value
        best_controls: list[Control] = []
        for sales in product(*sale_ranges):
            cash_for_required = state[3] + sum(
                (asset.package_size - asset.fee) * count
                for asset, count in zip(self.problem.assets, sales)
            ) - required_cash
            if cash_for_required < 0:
                continue

            extra_buy_limits = tuple(
                _floor_decimal_ratio(cash_for_required, asset.package_size + asset.fee)
                if buy_effects[index] == 0 and not sales[index] else 0
                for index, asset in enumerate(self.problem.assets)
            )
            extra_buy_ranges = tuple(range(limit + 1) for limit in extra_buy_limits)
            for extra_buys in product(*extra_buy_ranges):
                buys = tuple(required_buys[index] + extra_buys[index] for index in range(3))
                control = tuple(
                    buys[index] if buys[index] else -sales[index]
                    for index in range(3)
                )
                if not is_admissible(state, control, self.problem):
                    continue

                if record_stats:
                    self._controls_examined += 1
                candidate_value = no_trade_value + sum(
                    buy_effects[index] * buys[index] + sell_effects[index] * sales[index]
                    for index in range(3)
                )
                if target_value is not None:
                    if candidate_value == target_value:
                        best_controls.append(control)
                elif best_value is None or candidate_value > best_value:
                    best_value = candidate_value
                    best_controls = [control]
                elif target_value is None and candidate_value == best_value:
                    best_controls.append(control)

        return best_value, tuple(best_controls)

    def _controls_for(self, stage: int, state: State) -> tuple[Control, ...]:
        """Return stored controls or reconstruct final-stage controls on demand.

        The final-stage value is read from `_values`; recomputation is used only
        to recover its maximizing controls. That recovery is excluded from the
        DP work counters so repeated strategy inspection does not inflate them.
        """
        key = self._cache_key(stage, state)
        controls = self._controls.get(key)
        if controls is not None:
            return controls
        if stage != len(self.problem.stages):
            raise NoFeasiblePolicyError(f"no stored controls at stage {stage}, state {state}")
        if key in self._values:
            cached_value = self._values[key]
            self._touch_final_stage_cache_key(key)
            if cached_value is None:
                raise NoFeasiblePolicyError(f"no feasible policy at stage {stage}, state {state}")
        else:
            # A bounded cache may have evicted this value (or have a zero limit).
            # Recompute the final-stage maximum and its complete tie set directly.
            with localcontext() as context:
                context.prec = self.precision
                self._final_stage_value_computations += 1
                value, controls = self._last_stage_value(state, record_stats=False)
            if value is None or not controls:
                raise NoFeasiblePolicyError(f"no feasible policy at stage {stage}, state {state}")
            return controls
        with localcontext() as context:
            context.prec = self.precision
            _, controls = self._last_stage_value(
                state, target_value=cached_value, record_stats=False,
            )
        return controls

    def _strategy_node(self, stage: int, state: State) -> dict[str, Any]:
        if stage == len(self.problem.stages) + 1:
            return {
                "stage": stage,
                "state": [str(value) for value in state],
                "terminal_capital": str(terminal_value(state, precision=self.precision)),
            }
        key = self._cache_key(stage, state)
        recovered_controls: tuple[Control, ...] | None = None
        if key in self._values:
            value = self._values[key]
            if stage == len(self.problem.stages):
                self._touch_final_stage_cache_key(key)
        elif stage == len(self.problem.stages):
            # Recover value and the complete tie set together. Strategy
            # inspection must remain possible after a diagnostic solve limit
            # has been reached, and must use the solver's Decimal precision.
            with localcontext() as context:
                context.prec = self.precision
                self._final_stage_value_computations += 1
                value, recovered_controls = self._last_stage_value(
                    state, record_stats=False,
                )
        else:
            value = None
        controls = (
            recovered_controls if recovered_controls is not None else
            self._controls_for(stage, state) if value is not None else ()
        )
        if value is None or not controls:
            raise NoFeasiblePolicyError(f"no feasible policy at stage {stage}, state {state}")

        choices = []
        for control in controls:
            post_trade = apply_trades(state, control, self.problem)
            branches = []
            for scenario in self.problem.stages[stage - 1]:
                next_state = apply_scenario(post_trade, scenario)
                branches.append({
                    "scenario": scenario.name,
                    "probability": str(scenario.probability),
                    "next_state": [str(item) for item in next_state],
                    "continuation": self._strategy_node(stage + 1, next_state),
                })
            choices.append({"control": list(control), "branches": branches})

        return {
            "stage": stage,
            "state": [str(value) for value in state],
            "bellman_value": str(value),
            "optimal_controls": [list(control) for control in controls],
            "choices": choices,
        }

    def _validate_request(self, stage: int, state: State) -> None:
        if type(stage) is not int or not 1 <= stage <= len(self.problem.stages) + 1:
            raise ValueError("stage must be a valid 1-based stage or terminal stage")
        if not is_valid_state(state):
            raise ValueError("state must contain four finite nonnegative Decimal values")


def _floor_decimal_ratio(numerator: Decimal, denominator: Decimal) -> int:
    """Compute floor(numerator / denominator) without Decimal division."""
    numerator_n, numerator_d = numerator.as_integer_ratio()
    denominator_n, denominator_d = denominator.as_integer_ratio()
    return (numerator_n * denominator_d) // (numerator_d * denominator_n)


def _ceil_decimal_ratio(numerator: Decimal, denominator: Decimal) -> int:
    """Compute ceil(numerator / denominator) exactly for positive numerator."""
    numerator_n, numerator_d = numerator.as_integer_ratio()
    denominator_n, denominator_d = denominator.as_integer_ratio()
    scaled_numerator = numerator_n * denominator_d
    scaled_denominator = numerator_d * denominator_n
    return (scaled_numerator + scaled_denominator - 1) // scaled_denominator
