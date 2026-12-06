"""Exact-decimal data model and one-step operations for the portfolio task."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from itertools import product
import json
from pathlib import Path
from typing import Iterable

ZERO = Decimal("0")
State = tuple[Decimal, Decimal, Decimal, Decimal]
Control = tuple[int, int, int]


@dataclass(frozen=True)
class Asset:
    """Trading parameters for one portfolio asset."""

    name: str
    package_size: Decimal
    fee: Decimal
    minimum: Decimal


@dataclass(frozen=True)
class Scenario:
    """Market outcome and its asset multipliers for one stage."""

    name: str
    probability: Decimal
    multipliers: tuple[Decimal, Decimal, Decimal]


@dataclass(frozen=True)
class Problem:
    """Input data independent of the transition operations."""

    initial_state: State
    assets: tuple[Asset, Asset, Asset]
    stages: tuple[tuple[Scenario, ...], ...]


def _decimal(value: object, field: str) -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"{field} must be a finite decimal") from exc
    if not result.is_finite():
        raise ValueError(f"{field} must be finite")
    return result


def load_problem(path: str | Path) -> Problem:
    """Load and validate a problem definition from JSON."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("top-level JSON value must be an object")
        if not isinstance(raw.get("initial_state"), list) or len(raw["initial_state"]) != 4:
            raise ValueError("initial_state must be a list of exactly four values")
        if not isinstance(raw.get("assets"), list) or len(raw["assets"]) != 3:
            raise ValueError("assets must be a list of exactly three objects")
        if not isinstance(raw.get("stages"), list) or not raw["stages"]:
            raise ValueError("stages must be a nonempty list")
        if any(not isinstance(item, dict) for item in raw["assets"]):
            raise ValueError("each asset must be an object")
        if any(not isinstance(item.get("name"), str) or not item["name"].strip()
               for item in raw["assets"]):
            raise ValueError("each asset must have a nonempty string name")
        for stage_number, stage in enumerate(raw["stages"], start=1):
            if not isinstance(stage, list) or len(stage) != 3:
                raise ValueError(f"stage {stage_number} must contain exactly three scenarios")
            if any(not isinstance(item, dict) for item in stage):
                raise ValueError(f"each scenario at stage {stage_number} must be an object")
            if any(not isinstance(item.get("name"), str) or not item["name"].strip()
                   for item in stage):
                raise ValueError(f"each scenario at stage {stage_number} must have a nonempty string name")
            if any(not isinstance(item.get("multipliers"), list) or len(item["multipliers"]) != 3
                   for item in stage):
                raise ValueError(f"each scenario at stage {stage_number} must have three multipliers")
        initial = tuple(_decimal(v, "initial_state") for v in raw["initial_state"])
        assets = tuple(
            Asset(
                str(item["name"]),
                _decimal(item["package_size"], "package_size"),
                _decimal(item["fee"], "fee"),
                _decimal(item["minimum"], "minimum"),
            )
            for item in raw["assets"]
        )
        stages = tuple(
            tuple(
                Scenario(
                    str(item["name"]),
                    _decimal(item["probability"], "probability"),
                    tuple(_decimal(v, "multiplier") for v in item["multipliers"]),
                )
                for item in stage
            )
            for stage in raw["stages"]
        )
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid problem data: {exc}") from exc
    if any(v < ZERO for v in initial):
        raise ValueError("initial state values must be nonnegative")
    if any(a.package_size <= ZERO or a.fee < ZERO or a.minimum < ZERO for a in assets):
        raise ValueError("package sizes must be positive; fees and minimums nonnegative")
    if any(initial[index] < asset.minimum for index, asset in enumerate(assets)):
        raise ValueError("initial asset values must meet their minimums")
    for index, stage in enumerate(stages, start=1):
        if any(s.probability < ZERO for s in stage):
            raise ValueError(f"scenario probabilities at stage {index} must be nonnegative")
        if sum((s.probability for s in stage), ZERO) != Decimal("1"):
            raise ValueError(f"scenario probabilities at stage {index} must sum exactly to 1")
        if any(any(m < ZERO for m in s.multipliers) for s in stage):
            raise ValueError(f"invalid scenario at stage {index}")
    return Problem(initial, assets, stages)


def is_admissible(state: State, control: Control, problem: Problem) -> bool:
    """Return whether trades meet post-trade asset minima and cash limit."""
    if not is_valid_state(state) or len(control) != 3 or any(type(u) is not int for u in control):
        return False
    post_assets = tuple(state[i] + problem.assets[i].package_size * control[i] for i in range(3))
    cash = state[3] + sum(
        ((a.package_size - a.fee) * (-u) if u < 0 else
         -(a.package_size + a.fee) * u if u > 0 else ZERO)
        for a, u in zip(problem.assets, control)
    )
    return cash >= ZERO and all(x >= a.minimum for x, a in zip(post_assets, problem.assets))


def apply_trades(state: State, control: Control, problem: Problem) -> State:
    """Apply a signed package vector, accounting for fees; reject inadmissible trades."""
    if not is_admissible(state, control, problem):
        raise ValueError("control is not admissible for this state")
    post_assets = tuple(state[i] + problem.assets[i].package_size * control[i] for i in range(3))
    cash = state[3] + sum(
        ((a.package_size - a.fee) * (-u) if u < 0 else
         -(a.package_size + a.fee) * u if u > 0 else ZERO)
        for a, u in zip(problem.assets, control)
    )
    return (*post_assets, cash)


def generate_admissible_controls(state: State, problem: Problem) -> Iterable[Control]:
    """Yield all admissible integer package vectors in deterministic order.

    Sells are bounded by each asset's post-trade minimum. For each sell vector,
    purchases are bounded by the cash available after sales.
    """
    if not is_valid_state(state):
        raise ValueError("state values must be finite and nonnegative")
    sell_limits = [
        max(0, int((state[i] - asset.minimum) // asset.package_size))
        for i, asset in enumerate(problem.assets)
    ]
    for sells in product(*(range(limit + 1) for limit in sell_limits)):
        cash_after_sales = state[3] + sum(
            (asset.package_size - asset.fee) * count
            for asset, count in zip(problem.assets, sells)
        )
        buy_limits = [
            0 if sells[i] else max(0, int(cash_after_sales // (asset.package_size + asset.fee)))
            for i, asset in enumerate(problem.assets)
        ]
        for buys in product(*(range(limit + 1) for limit in buy_limits)):
            control = tuple(buys[i] if buys[i] else -sells[i] for i in range(3))
            if is_admissible(state, control, problem):
                yield control  # type: ignore[misc]


def apply_scenario(post_trade_state: State, scenario: Scenario) -> State:
    """Apply market multipliers to asset values; cash is unchanged."""
    if not is_valid_state(post_trade_state) or len(scenario.multipliers) != 3:
        raise ValueError("state and scenario must contain three assets and cash")
    if any(not value.is_finite() or value < ZERO for value in scenario.multipliers):
        raise ValueError("scenario multipliers must be finite and nonnegative")
    return tuple(post_trade_state[i] * scenario.multipliers[i] for i in range(3)) + (post_trade_state[3],)  # type: ignore[return-value]


def is_valid_state(state: State) -> bool:
    """Check that all portfolio values are finite and nonnegative."""
    return (
        len(state) == 4
        and all(isinstance(value, Decimal) and value.is_finite() and value >= ZERO for value in state)
    )
