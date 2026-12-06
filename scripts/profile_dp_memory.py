"""Profile DPSolver cache memory on a deterministic stage-two sample.

Run from the repository root with ``python scripts/profile_dp_memory.py``.
The script only reads the problem and solver caches; it does not modify the
solver or run the full initial-state calculation.
"""

from __future__ import annotations

import gc
import argparse
import json
from pathlib import Path
import sys
import tracemalloc
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dp_solver import DPSolver
from src.model import apply_scenario, apply_trades, generate_admissible_controls, load_problem


def stage_two_states(problem: Any) -> list[tuple]:
    """Return unique stage-two states in a stable lexicographic order."""
    states = set()
    for control in generate_admissible_controls(problem.initial_state, problem):
        after_trade = apply_trades(problem.initial_state, control, problem)
        for scenario in problem.stages[0]:
            states.add(apply_scenario(after_trade, scenario))
    return sorted(states)


def cache_object_report(solver: DPSolver) -> dict[str, Any]:
    """Measure unique shallow objects reachable directly from both caches."""
    category_objects: dict[str, dict[int, int]] = {}
    category_order = (
        "cache dictionaries",
        "outer key tuples",
        "stage integers",
        "key tag integers",
        "compact key integers",
        "fallback state tuples",
        "fallback state Decimal objects",
        "value Decimal objects",
        "None values",
        "control tuples",
        "control integers",
    )

    def add(category: str, obj: object) -> None:
        category_objects.setdefault(category, {})[id(obj)] = sys.getsizeof(obj)

    add("cache dictionaries", solver._values)
    add("cache dictionaries", solver._controls)
    stage_members: dict[int, dict[str, dict[int, int]]] = {}

    def stage_add(stage: int, category: str, obj: object) -> None:
        stage_members.setdefault(stage, {}).setdefault(category, {})[id(obj)] = sys.getsizeof(obj)

    def add_key(key: tuple) -> None:
        stage = key[0]
        add("outer key tuples", key)
        add("stage integers", stage)
        stage_add(stage, "outer key tuples", key)
        stage_add(stage, "stage integers", stage)
        add("key tag integers", key[1])
        stage_add(stage, "key tag integers", key[1])
        if key[1] == 0:
            for component in key[2:]:
                add("compact key integers", component)
                stage_add(stage, "compact key integers", component)
        else:
            state = key[2]
            add("fallback state tuples", state)
            stage_add(stage, "fallback state tuples", state)
            for amount in state:
                add("fallback state Decimal objects", amount)
                stage_add(stage, "fallback state Decimal objects", amount)

    for key, value in solver._values.items():
        stage = key[0]
        add_key(key)
        if value is None:
            add("None values", value)
            stage_add(stage, "None values", value)
        else:
            add("value Decimal objects", value)
            stage_add(stage, "value Decimal objects", value)

    # Dicts retain the original key tuple objects. Count those references by id
    # so keys shared between `_values` and `_controls` are included once.
    for key, controls in solver._controls.items():
        stage = key[0]
        add_key(key)
        add("control tuples", controls)
        stage_add(stage, "control tuples", controls)
        for control in controls:
            add("control tuples", control)
            stage_add(stage, "control tuples", control)
            for quantity in control:
                add("control integers", quantity)
                stage_add(stage, "control integers", quantity)

    # The set union counts each object once even when both caches or multiple
    # states hold references to the same Decimal/int/key object.
    all_objects: dict[int, int] = {}
    for objects in category_objects.values():
        all_objects.update(objects)
    category_report = {}
    claimed_ids: set[int] = set()
    for name in category_order:
        objects = category_objects.get(name, {})
        exclusive_ids = set(objects) - claimed_ids
        claimed_ids.update(objects)
        category_report[name] = {
            "unique_objects_referenced": len(objects),
            "referenced_shallow_bytes_non_additive": sum(objects.values()),
            "unique_objects_exclusive": len(exclusive_ids),
            "exclusive_shallow_bytes": sum(objects[object_id] for object_id in exclusive_ids),
        }

    per_stage = {}
    stage_seen_ids: set[int] = set()
    for stage in sorted(stage_members):
        groups = stage_members[stage]
        unique_ids: dict[int, int] = {}
        for objects in groups.values():
            unique_ids.update(objects)
        new_ids = set(unique_ids) - stage_seen_ids
        stage_seen_ids.update(unique_ids)
        per_stage[str(stage)] = {
            "records": sum(1 for key in solver._values if key[0] == stage),
            "unique_outer_key_tuples": len(groups.get("outer key tuples", {})),
            "unique_state_tuples": len(groups.get("fallback state tuples", {})),
            "unique_state_decimals": len(groups.get("fallback state Decimal objects", {})),
            "unique_compact_key_integers": len(groups.get("compact key integers", {})),
            "unique_value_decimals": len(groups.get("value Decimal objects", {})),
            "none_values": len(groups.get("None values", {})),
            "unique_control_tuples": len(groups.get("control tuples", {})),
            "unique_control_integers": len(groups.get("control integers", {})),
            "cache_graph_objects_exclusive_of_earlier_stages": len(new_ids),
            "cache_graph_shallow_bytes_exclusive_of_earlier_stages": sum(
                unique_ids[object_id] for object_id in new_ids
            ),
        }

    return {
        "values_dict_shallow_bytes": sys.getsizeof(solver._values),
        "controls_dict_shallow_bytes": sys.getsizeof(solver._controls),
        "category_referenced_bytes_are_non_additive": True,
        "categories": category_report,
        "unique_cache_object_graph_shallow_bytes": sum(all_objects.values()),
        "stages": per_stage,
    }


def run_profile(problem: Any, states: list[tuple], sample_size: int) -> dict[str, Any]:
    """Run one isolated sample and inspect the resulting caches."""
    solver = DPSolver(problem)
    gc.collect()
    tracemalloc.start()
    started = perf_counter()
    try:
        for state in states[:sample_size]:
            solver.value(2, state)
        elapsed = perf_counter() - started
        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    stats = solver.stats
    stage_three_entries = dict(stats.states_by_stage).get(3, 0)
    repeated_scenario_transitions = max(0, stats.scenario_transitions - stage_three_entries)
    structure = cache_object_report(solver)
    result = {
        "sample_states": sample_size,
        "values_entries": len(solver._values),
        "controls_entries": len(solver._controls),
        "estimated_cache_bytes": solver.estimated_cache_bytes(),
        "tracemalloc_current_bytes": current_bytes,
        "tracemalloc_peak_bytes": peak_bytes,
        "elapsed_seconds": elapsed,
        "peak_bytes_per_values_entry": peak_bytes / len(solver._values),
        "cache_graph_bytes_per_values_entry": (
            structure["unique_cache_object_graph_shallow_bytes"]
            / len(solver._values)
        ),
        "seconds_per_scenario_transition": (
            elapsed / stats.scenario_transitions if stats.scenario_transitions else None
        ),
        "repeated_scenario_transitions": repeated_scenario_transitions,
        "repeated_scenario_fraction": (
            repeated_scenario_transitions / stats.scenario_transitions
            if stats.scenario_transitions else 0.0
        ),
        "stats": {
            "computed_states": stats.computed_states,
            "states_started": stats.states_started,
            "cache_entries": stats.cache_entries,
            "calls": stats.calls,
            "cache_hits": stats.cache_hits,
            "controls_examined": stats.controls_examined,
            "scenario_transitions": stats.scenario_transitions,
            "states_by_stage": dict(stats.states_by_stage),
        },
        "cache_structure": structure,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--up-to", type=int, choices=(50, 100, 200), default=100,
        help="largest sample to run; includes all smaller configured samples",
    )
    selection.add_argument(
        "--only", type=int, choices=(10, 25, 50, 100, 200),
        help="run only one sample size, using the same deterministic state list",
    )
    args = parser.parse_args()
    problem = load_problem(ROOT / "data" / "variant.json")
    states = stage_two_states(problem)
    sample_sizes = (
        (args.only,) if args.only is not None else
        tuple(size for size in (10, 25, 50, 100, 200) if size <= args.up_to)
    )
    reports = [run_profile(problem, states, size) for size in sample_sizes]
    scaling = []
    for previous, current in zip(reports, reports[1:]):
        scaling.append({
            "from_states": previous["sample_states"],
            "to_states": current["sample_states"],
            "peak_memory_delta_bytes": (
                current["tracemalloc_peak_bytes"] - previous["tracemalloc_peak_bytes"]
            ),
            "peak_memory_growth_fraction": (
                current["tracemalloc_peak_bytes"] / previous["tracemalloc_peak_bytes"] - 1
            ),
            "elapsed_delta_seconds": current["elapsed_seconds"] - previous["elapsed_seconds"],
            "elapsed_growth_fraction": (
                current["elapsed_seconds"] / previous["elapsed_seconds"] - 1
            ),
        })
    print(json.dumps({
        "unique_stage_two_states": len(states),
        "sample_order": "lexicographic over exact Decimal state tuples",
        "reports": reports,
        "scaling_between_adjacent_samples": scaling,
    }, indent=2))


if __name__ == "__main__":
    main()
