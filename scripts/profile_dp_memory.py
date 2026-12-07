"""Profile DPSolver cache memory on a deterministic stage-two sample.

Run from the repository root with ``python scripts/profile_dp_memory.py``.
The script only reads the problem and solver caches; it does not modify the
solver or run the full initial-state calculation.
"""

from __future__ import annotations

import gc
import argparse
import ctypes
import hashlib
import json
import os
import platform
from pathlib import Path
import random
import statistics
import subprocess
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


def run_profile(
    problem: Any,
    states: list[tuple],
    sample_size: int,
    *,
    stage3_cache_limit: int | None = None,
    include_cache_structure: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one isolated sample and inspect the resulting caches."""
    solver = DPSolver(problem, max_stage3_cache_entries=stage3_cache_limit)
    gc.collect()
    tracemalloc.start()
    started = perf_counter()
    try:
        for state in states[:sample_size]:
            solver.value(2, state)
        elapsed = perf_counter() - started
        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        rss = process_rss()
    finally:
        tracemalloc.stop()

    stats = solver.stats
    stage_three_entries = dict(stats.states_by_stage).get(3, 0)
    repeated_scenario_transitions = (
        max(0, stats.scenario_transitions - stage_three_entries)
        if stage3_cache_limit is None else None
    )
    structure = cache_object_report(solver) if include_cache_structure else None
    root_results = []
    for state in states[:sample_size]:
        root_key = solver._cache_key(2, state)
        root_results.append({
            "state": [str(value) for value in state],
            "value": str(solver._values[root_key]),
            "optimal_controls": [list(control) for control in solver._controls[root_key]],
        })
    serialized_results = json.dumps(root_results, separators=(",", ":"), ensure_ascii=True)
    root_result_digest = hashlib.sha256(serialized_results.encode("ascii")).hexdigest()
    result = {
        "sample_states": sample_size,
        "processed_root_states": sample_size,
        "stage3_cache_limit": stage3_cache_limit,
        "values_entries": len(solver._values),
        "controls_entries": len(solver._controls),
        "stage3_values_resident": stage_three_entries,
        "estimated_cache_bytes": solver.estimated_cache_bytes(),
        "tracemalloc_current_bytes": current_bytes,
        "tracemalloc_peak_bytes": peak_bytes,
        "rss_bytes": rss["bytes"],
        "rss_status": rss["status"],
        "rss_method": rss.get("method"),
        "peak_working_set_bytes": rss.get("peak_bytes"),
        "peak_working_set_status": rss.get("peak_status", "unavailable"),
        "peak_working_set_method": rss.get("peak_method"),
        "peak_working_set_unavailable_reason": rss.get("peak_reason"),
        "elapsed_seconds": elapsed,
        "peak_bytes_per_values_entry": peak_bytes / len(solver._values),
        "cache_graph_bytes_per_values_entry": (
            structure["unique_cache_object_graph_shallow_bytes"]
            / len(solver._values) if structure is not None else None
        ),
        "seconds_per_scenario_transition": (
            elapsed / stats.scenario_transitions if stats.scenario_transitions else None
        ),
        "repeated_scenario_transitions": repeated_scenario_transitions,
        "repeated_scenario_fraction": (
            repeated_scenario_transitions / stats.scenario_transitions
            if repeated_scenario_transitions is not None and stats.scenario_transitions
            else 0.0 if repeated_scenario_transitions is not None else None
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
            "final_stage_cache_hits": stats.final_stage_cache_hits,
            "final_stage_cache_misses": stats.final_stage_cache_misses,
            "final_stage_cache_evictions": stats.final_stage_cache_evictions,
            "final_stage_value_computations": stats.final_stage_value_computations,
            "final_stage_cache_max_size": stats.final_stage_cache_max_size,
        },
        "cache_structure": structure,
        "root_results_sha256": root_result_digest,
        "last_root_value": root_results[-1]["value"] if root_results else None,
    }
    return result, root_results


def run_stage3_cache_experiment(problem: Any, states: list[tuple]) -> dict[str, Any]:
    """Compare independent solver instances on the same first 100 roots."""
    limits = (None, 10_000, 50_000, 100_000, 250_000)
    reports = []
    reference_results: list[dict[str, Any]] | None = None
    unique_final_stage_states = None
    for limit in limits:
        gc.collect()
        report, root_results = run_profile(
            problem, states, 100, stage3_cache_limit=limit,
            include_cache_structure=False,
        )
        if reference_results is None:
            reference_results = root_results
            unique_final_stage_states = report["stats"]["states_by_stage"].get(3, 0)
            report["matches_unlimited_values_and_controls"] = True
            report["mismatch_root_indices"] = []
        else:
            mismatch_indices = [
                index for index, (expected, actual)
                in enumerate(zip(reference_results, root_results), start=1)
                if expected != actual
            ]
            report["matches_unlimited_values_and_controls"] = (
                not mismatch_indices and len(reference_results) == len(root_results)
            )
            report["mismatch_root_indices"] = mismatch_indices[:10]
        report["unique_final_stage_states_reference"] = unique_final_stage_states
        report["repeated_scenario_transitions"] = (
            max(0, report["stats"]["scenario_transitions"] - unique_final_stage_states)
            if unique_final_stage_states is not None else None
        )
        report["repeated_scenario_fraction"] = (
            report["repeated_scenario_transitions"] / report["stats"]["scenario_transitions"]
            if report["repeated_scenario_transitions"] is not None
            and report["stats"]["scenario_transitions"] else None
        )
        reports.append(report)
        print(json.dumps({
            "stage3_cache_limit": limit,
            "sample_states": report["sample_states"],
            "processed_root_states": report["processed_root_states"],
            "values_entries": report["values_entries"],
            "stage3_cache_hits": report["stats"]["final_stage_cache_hits"],
            "stage3_cache_misses": report["stats"]["final_stage_cache_misses"],
            "stage3_cache_evictions": report["stats"]["final_stage_cache_evictions"],
            "stage3_cache_max_size": report["stats"]["final_stage_cache_max_size"],
            "tracemalloc_current_bytes": report["tracemalloc_current_bytes"],
            "tracemalloc_peak_bytes": report["tracemalloc_peak_bytes"],
            "rss_bytes": report["rss_bytes"],
            "elapsed_seconds": report["elapsed_seconds"],
            "last_root_value": report["last_root_value"],
            "matches_unlimited_values_and_controls": report[
                "matches_unlimited_values_and_controls"
            ],
        }, ensure_ascii=False), flush=True)
        del root_results
    return {
        "mode": "stage3_cache_limit_comparison",
        "sample_size": 100,
        "root_order": "first 100 states from the shared lexicographic stage-two list",
        "independent_solver_per_limit": True,
        "rss_comparability_note": (
            "Modes use separate solver objects sequentially in this process; gc.collect() runs "
            "between modes, but the Python allocator may retain pages, so tracemalloc peaks "
            "are the cleaner cross-mode memory comparison."
        ),
        "limits": list(limits),
        "reports": reports,
    }


def _sha256_json(value: Any) -> str:
    serialized = json.dumps(value, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(serialized.encode("ascii")).hexdigest()


def run_isolated_cache_worker(
    problem: Any,
    states: list[tuple],
    *,
    cache_limit: int | None,
    run_number: int,
) -> dict[str, Any]:
    """Run one cache-limit profile in a child process and return JSON-safe data."""
    report, root_results = run_profile(
        problem, states, 100, stage3_cache_limit=cache_limit,
        include_cache_structure=False,
    )
    report.update({
        "run_number": run_number,
        "unique_final_stage_states": (
            report["stats"]["states_by_stage"].get(3)
            if cache_limit is None else None
        ),
        "root_states_sha256": _sha256_json([item["state"] for item in root_results]),
        "variant_sha256": hashlib.sha256(
            (ROOT / "data" / "variant.json").read_bytes()
        ).hexdigest(),
        "root_results": root_results,
        "python_version": sys.version,
        "platform": platform.platform(),
        "decimal_precision": 50,
    })
    return report


def write_profile_report_atomic(path: Path, report: dict[str, Any]) -> None:
    """Atomically update an already reserved profile report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(path)


def _median(records: list[dict[str, Any]], field: str) -> float | int | None:
    values = [record[field] for record in records if record.get(field) is not None]
    return statistics.median(values) if values else None


def aggregate_isolated_runs(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build per-limit medians and observed timing ranges from successful runs."""
    aggregates = []
    for limit in (None, 50_000, 100_000):
        group = [
            record for record in records
            if record.get("cache_limit") == limit and record.get("process_status") == "ok"
        ]
        times = [record["elapsed_seconds"] for record in group]
        aggregates.append({
            "cache_limit": limit,
            "successful_runs": len(group),
            "median_elapsed_seconds": statistics.median(times) if times else None,
            "min_elapsed_seconds": min(times) if times else None,
            "max_elapsed_seconds": max(times) if times else None,
            "median_tracemalloc_peak_bytes": _median(group, "tracemalloc_peak_bytes"),
            "median_peak_working_set_bytes": _median(group, "peak_working_set_bytes"),
            "peak_working_set_available_runs": sum(
                record.get("peak_working_set_bytes") is not None for record in group
            ),
            "median_cache_hits": _median(group, "cache_hits"),
            "median_cache_misses": _median(group, "cache_misses"),
            "median_final_stage_value_computations": _median(
                group, "final_stage_value_computations",
            ),
            "all_runs_correct": bool(group) and all(record.get("checks_passed") for record in group),
        })
    baseline = aggregates[0]
    baseline_trace = baseline["median_tracemalloc_peak_bytes"]
    baseline_peak_rss = baseline["median_peak_working_set_bytes"]
    for aggregate in aggregates:
        current_trace = aggregate["median_tracemalloc_peak_bytes"]
        aggregate["tracemalloc_peak_savings_percent_vs_unlimited"] = (
            100 * (baseline_trace - current_trace) / baseline_trace
            if baseline_trace and current_trace is not None else None
        )
        current_peak_rss = aggregate["median_peak_working_set_bytes"]
        aggregate["peak_working_set_savings_percent_vs_unlimited"] = (
            100 * (baseline_peak_rss - current_peak_rss) / baseline_peak_rss
            if baseline_peak_rss and current_peak_rss is not None else None
        )
    baseline_times = [record["elapsed_seconds"] for record in records
                      if record.get("cache_limit") is None and record.get("process_status") == "ok"]
    for aggregate in aggregates[1:]:
        times = [record["elapsed_seconds"] for record in records
                 if record.get("cache_limit") == aggregate["cache_limit"]
                 and record.get("process_status") == "ok"]
        overlap = bool(baseline_times and times and
                       max(min(baseline_times), min(times)) <= min(max(baseline_times), max(times)))
        aggregate["elapsed_ranges_overlap_unlimited"] = overlap if baseline_times and times else None
        aggregate["observed_speedup_outside_unlimited_range"] = (
            max(times) < min(baseline_times) if baseline_times and times else None
        )
    if aggregates:
        aggregates[0]["elapsed_ranges_overlap_unlimited"] = True
        aggregates[0]["observed_speedup_outside_unlimited_range"] = False
    return aggregates


def run_isolated_cache_experiment(output_path: Path) -> dict[str, Any]:
    """Run 3 cache modes x 3 replicates, each in a fresh Python process."""
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if output_path.exists() or temporary_path.exists():
        raise FileExistsError(f"refusing to overwrite existing profile: {output_path}")

    problem = load_problem(ROOT / "data" / "variant.json")
    states = stage_two_states(problem)
    variant_hash = hashlib.sha256((ROOT / "data" / "variant.json").read_bytes()).hexdigest()
    states_hash = _sha256_json([[str(value) for value in state] for state in states[:100]])
    jobs = [(limit, run_number) for limit in (None, 50_000, 100_000)
            for run_number in (1, 2, 3)]
    random.Random(20260607).shuffle(jobs)
    baseline_job = (None, 1)
    jobs.remove(baseline_job)
    jobs.insert(0, baseline_job)
    report: dict[str, Any] = {
        "mode": "isolated_stage3_cache_replicates",
        "status": "running",
        "output_file": str(output_path),
        "sample_size": 100,
        "root_order": "first 100 states from the exact lexicographically sorted stage-two list",
        "root_states_sha256": states_hash,
        "variant_sha256": variant_hash,
        "python_version": sys.version,
        "platform": platform.platform(),
        "decimal_precision": 50,
        "run_order_seed": 20260607,
        "launch_order": [{"cache_limit": limit, "run_number": number} for limit, number in jobs],
        "expected_scenario_transitions": 391_443,
        "expected_unique_final_stage_states": 294_477,
        "runs": [],
        "aggregates": [],
        "measurement_note": (
            "Solver elapsed_seconds starts immediately before value(2, state) calls; "
            "process_wall_seconds separately includes Python startup and child setup."
        ),
        "memory_measurement_note": (
            "Windows current and peak RSS are WorkingSetSize and PeakWorkingSetSize "
            "from GetProcessMemoryInfo; tracemalloc metrics are reported separately."
        ),
    }
    write_profile_report_atomic(output_path, report)
    baseline_results: list[dict[str, Any]] | None = None
    baseline_digest: str | None = None
    baseline_unique_states: int | None = None
    baseline_rss_method: str | None = None
    baseline_peak_rss_method: str | None = None

    try:
        for launch_index, (limit, run_number) in enumerate(jobs, start=1):
            command = [
                sys.executable, str(Path(__file__).resolve()), "--isolated-cache-worker",
                "--worker-cache-limit", "none" if limit is None else str(limit),
                "--worker-run-number", str(run_number),
            ]
            started = perf_counter()
            try:
                child = subprocess.run(
                    command, cwd=ROOT, capture_output=True, text=True,
                    encoding="utf-8", errors="replace", check=False,
                )
            except OSError as exc:
                process_wall_seconds = perf_counter() - started
                record = {
                    "cache_limit": limit,
                    "run_number": run_number,
                    "process_wall_seconds": process_wall_seconds,
                    "process_return_code": None,
                    "process_status": "error",
                    "error": f"could not launch worker: {type(exc).__name__}: {exc}",
                }
                report["runs"].append(record)
                report["aggregates"] = aggregate_isolated_runs(report["runs"])
                if len(report["runs"]) == len(jobs):
                    report["status"] = "completed_with_errors"
                write_profile_report_atomic(output_path, report)
                print(json.dumps({
                    "launch": launch_index, "total": len(jobs),
                    "cache_limit": limit, "run_number": run_number,
                    "process_status": "error", "error": record["error"],
                }, ensure_ascii=False), flush=True)
                continue
            process_wall_seconds = perf_counter() - started
            record: dict[str, Any] = {
                "cache_limit": limit,
                "run_number": run_number,
                "process_wall_seconds": process_wall_seconds,
                "process_return_code": child.returncode,
                "process_status": "error",
            }
            if child.returncode == 0:
                try:
                    worker_report = json.loads(child.stdout)
                    record.update(worker_report)
                    record["cache_limit"] = limit
                    record["run_number"] = run_number
                    record["process_wall_seconds"] = process_wall_seconds
                    record["process_return_code"] = child.returncode
                    record["process_status"] = "ok"
                    checks: dict[str, bool] = {
                        "processed_100_roots": worker_report.get("processed_root_states") == 100,
                        "transition_count_matches": worker_report.get("stats", {}).get(
                            "scenario_transitions"
                        ) == report["expected_scenario_transitions"],
                        "variant_matches": worker_report.get("variant_sha256") == variant_hash,
                        "root_states_match": worker_report.get("root_states_sha256") == states_hash,
                        "python_matches": worker_report.get("python_version") == sys.version,
                        "platform_matches": worker_report.get("platform") == platform.platform(),
                        "precision_matches": worker_report.get("decimal_precision") == 50,
                        "cache_limit_respected": (
                            limit is None or worker_report.get("stats", {}).get(
                                "final_stage_cache_max_size", limit + 1
                            ) <= limit
                        ),
                    }
                    root_results = worker_report.get("root_results", [])
                    checks["root_result_count_matches"] = len(root_results) == 100
                    checks["result_signature_matches"] = (
                        worker_report.get("root_results_sha256") == _sha256_json(root_results)
                    )
                    if baseline_results is None:
                        if limit is None and worker_report.get("unique_final_stage_states") is not None:
                            baseline_results = root_results
                            baseline_digest = worker_report.get("root_results_sha256")
                            baseline_unique_states = worker_report["unique_final_stage_states"]
                            baseline_rss_method = worker_report.get("rss_method")
                            baseline_peak_rss_method = worker_report.get("peak_working_set_method")
                        checks["matches_unlimited_values_and_controls"] = (
                            limit is None and baseline_results is not None
                        )
                    else:
                        mismatches = [
                            index for index, (expected, actual)
                            in enumerate(zip(baseline_results, root_results), start=1)
                            if expected != actual
                        ]
                        checks["matches_unlimited_values_and_controls"] = (
                            not mismatches and len(baseline_results) == len(root_results)
                        )
                        record["mismatch_root_indices"] = mismatches[:20]
                    if baseline_digest is not None:
                        checks["sha256_matches_unlimited"] = (
                            worker_report.get("root_results_sha256") == baseline_digest
                        )
                    record["unique_final_stage_states"] = baseline_unique_states
                    checks["unique_state_count_matches"] = (
                        baseline_unique_states == report["expected_unique_final_stage_states"]
                    )
                    if baseline_rss_method is not None:
                        checks["rss_method_matches_baseline"] = (
                            worker_report.get("rss_method") == baseline_rss_method
                        )
                    if baseline_peak_rss_method is not None:
                        checks["peak_rss_method_matches_baseline"] = (
                            worker_report.get("peak_working_set_method") == baseline_peak_rss_method
                        )
                    record["checks"] = checks
                    record["checks_passed"] = all(checks.values())
                    record["cache_hits"] = worker_report.get("stats", {}).get(
                        "final_stage_cache_hits"
                    )
                    record["cache_misses"] = worker_report.get("stats", {}).get(
                        "final_stage_cache_misses"
                    )
                    record["evictions"] = worker_report.get("stats", {}).get(
                        "final_stage_cache_evictions"
                    )
                    record["max_cache_size"] = worker_report.get("stats", {}).get(
                        "final_stage_cache_max_size"
                    )
                    record["final_stage_value_computations"] = worker_report.get(
                        "stats", {}
                    ).get("final_stage_value_computations")
                except Exception as exc:
                    record["process_status"] = "error"
                    record["error"] = f"invalid worker JSON/result: {type(exc).__name__}: {exc}"
            if child.returncode != 0:
                record["error"] = child.stderr[-8000:] or child.stdout[-8000:] or "worker failed without output"
            record["worker_stderr"] = child.stderr[-4000:] if child.stderr else None
            report["runs"].append(record)
            report["aggregates"] = aggregate_isolated_runs(report["runs"])
            if len(report["runs"]) == len(jobs):
                report["status"] = (
                    "complete" if all(r.get("process_status") == "ok" and r.get("checks_passed")
                                      for r in report["runs"])
                    else "completed_with_errors"
                )
            write_profile_report_atomic(output_path, report)
            print(json.dumps({
                "launch": launch_index,
                "total": len(jobs),
                "cache_limit": limit,
                "run_number": run_number,
                "process_status": record["process_status"],
                "process_wall_seconds": process_wall_seconds,
                "solver_elapsed_seconds": record.get("elapsed_seconds"),
                "tracemalloc_peak_bytes": record.get("tracemalloc_peak_bytes"),
                "peak_working_set_bytes": record.get("peak_working_set_bytes"),
                "checks_passed": record.get("checks_passed"),
            }, ensure_ascii=False), flush=True)
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        write_profile_report_atomic(output_path, report)
    return report


def write_incremental_report(path: Path, report: dict[str, Any]) -> None:
    """Atomically persist all checkpoints collected so far."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(path)


def process_rss() -> dict[str, Any]:
    """Return current RSS and peak RSS where the platform exposes both."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]
        try:
            counters = PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(counters)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            get_info = psapi.GetProcessMemoryInfo
            get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), ctypes.c_ulong]
            get_info.restype = ctypes.c_int
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if get_info(handle, ctypes.byref(counters), counters.cb):
                return {
                    "bytes": int(counters.WorkingSetSize),
                    "status": "available",
                    "method": "Windows GetProcessMemoryInfo (WorkingSetSize)",
                    "peak_bytes": int(counters.PeakWorkingSetSize),
                    "peak_status": "available",
                    "peak_method": "Windows GetProcessMemoryInfo (PeakWorkingSetSize)",
                }
            win_error = ctypes.get_last_error()
            raise OSError(win_error, ctypes.FormatError(win_error))
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            return {
                "bytes": None, "status": "unavailable",
                "method": "Windows GetProcessMemoryInfo", "reason": reason,
                "peak_bytes": None, "peak_status": "unavailable",
                "peak_method": "Windows GetProcessMemoryInfo",
                "peak_reason": reason,
            }

    try:
        import psutil  # type: ignore[import-not-found]
    except ImportError:
        psutil = None
    if psutil is not None:
        try:
            memory_info = psutil.Process(os.getpid()).memory_info()
            current = int(memory_info.rss)
            peak = getattr(memory_info, "peak_wset", None)
            peak_method = "psutil peak_wset" if peak is not None else None
            peak_reason = None
            if peak is None:
                try:
                    import resource
                    peak_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    peak = int(peak_raw if sys.platform == "darwin" else peak_raw * 1024)
                    peak_method = "resource.getrusage(RUSAGE_SELF).ru_maxrss"
                except Exception as exc:
                    peak_reason = f"psutil has no peak value; {type(exc).__name__}: {exc}"
            return {
                "bytes": current, "status": "available", "method": "psutil",
                "peak_bytes": int(peak) if peak is not None else None,
                "peak_status": "available" if peak is not None else "unavailable",
                "peak_method": peak_method,
                "peak_reason": peak_reason,
            }
        except Exception as exc:
            psutil_error = f"psutil: {type(exc).__name__}: {exc}"
    else:
        psutil_error = "psutil is not installed"

    # Linux exposes current RSS in resident pages in /proc/self/statm;
    # getrusage provides peak RSS (KiB on Linux, bytes on macOS).
    try:
        resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
        current = resident_pages * os.sysconf("SC_PAGE_SIZE")
    except Exception as exc:
        current = None
        current_reason = f"{psutil_error}; {type(exc).__name__}: {exc}"
    try:
        import resource
        peak_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_bytes = int(peak_raw if sys.platform == "darwin" else peak_raw * 1024)
        peak = {"peak_bytes": peak_bytes, "peak_status": "available",
                "peak_method": "resource.getrusage(RUSAGE_SELF).ru_maxrss"}
    except Exception as exc:
        peak = {"peak_bytes": None, "peak_status": "unavailable", "peak_method": None,
                "peak_reason": f"{type(exc).__name__}: {exc}"}
    return {
        "bytes": current, "status": "available" if current is not None else "unavailable",
        "method": "/proc/self/statm" if current is not None else None,
        "reason": None if current is not None else current_reason,
        **peak,
    }


def incremental_profile(
    problem: Any,
    states: list[tuple],
    *,
    max_roots: int,
    time_limit_seconds: float | None,
    output_path: Path,
) -> dict[str, Any]:
    """Profile a single shared solver, persisting a checkpoint every 10 roots."""
    if not 1 <= max_roots <= 500:
        raise ValueError("max_roots must be between 1 and 500")
    if time_limit_seconds is not None and time_limit_seconds <= 0:
        raise ValueError("time_limit_seconds must be positive")
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if output_path.exists() or temporary_path.exists():
        raise FileExistsError(f"refusing to overwrite existing profile: {output_path}")

    solver = DPSolver(problem)
    report: dict[str, Any] = {
        "mode": "incremental_shared_solver",
        "unique_stage_two_states": len(states),
        "state_order": "lexicographic over exact Decimal state tuples",
        "max_roots": max_roots,
        "time_limit_seconds": time_limit_seconds,
        "rss_measurement": "current process RSS in bytes; unavailable is represented as null with status and reason",
        "output_file": str(output_path),
        "status": "running",
        "checkpoints": [],
    }
    started = perf_counter()
    completed_roots = 0
    interval_roots = 0
    interval_compute_seconds = 0.0
    last_checkpoint_roots = 0
    last_checkpoint_rss: int | None = None
    tracemalloc.start()

    def save_checkpoint(*, checkpoint_status: str, partial_interval: bool) -> None:
        nonlocal interval_roots, interval_compute_seconds, last_checkpoint_rss
        stats = solver.stats
        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        rss = process_rss()
        rss_bytes = rss["bytes"]
        checkpoint = {
            "processed_root_states": completed_roots,
            "interval_root_states": interval_roots,
            "partial_interval": partial_interval,
            "values_entries": len(solver._values),
            "controls_entries": len(solver._controls),
            "tracemalloc_current_bytes": current_bytes,
            "tracemalloc_peak_bytes": peak_bytes,
            "rss_bytes": rss_bytes,
            "rss_status": rss["status"],
            "rss_method": rss.get("method"),
            "rss_unavailable_reason": rss.get("reason"),
            "rss_to_tracemalloc_current_ratio": (
                rss_bytes / current_bytes if rss_bytes is not None and current_bytes else None
            ),
            "rss_delta_since_previous_checkpoint_bytes": (
                rss_bytes - last_checkpoint_rss
                if rss_bytes is not None and last_checkpoint_rss is not None else None
            ),
            "estimated_cache_bytes": solver.estimated_cache_bytes(),
            "stage_three_unique_states": dict(stats.states_by_stage).get(3, 0),
            "scenario_transitions": stats.scenario_transitions,
            "cache_hits": stats.cache_hits,
            "controls_examined": stats.controls_examined,
            "elapsed_seconds": perf_counter() - started,
            "last_interval_root_compute_seconds": interval_compute_seconds,
            "status": checkpoint_status,
        }
        report["checkpoints"].append(checkpoint)
        report["status"] = checkpoint_status
        write_incremental_report(output_path, report)
        print(json.dumps(checkpoint, ensure_ascii=False), flush=True)
        if rss_bytes is not None:
            last_checkpoint_rss = rss_bytes
        interval_roots = 0
        interval_compute_seconds = 0.0

    try:
        for state in states[:max_roots]:
            if (time_limit_seconds is not None and
                    perf_counter() - started >= time_limit_seconds):
                report["status"] = "time_limit_reached"
                if completed_roots > last_checkpoint_roots:
                    save_checkpoint(checkpoint_status="time_limit_reached", partial_interval=True)
                else:
                    if report["checkpoints"]:
                        report["checkpoints"][-1]["status"] = "time_limit_reached"
                    write_incremental_report(output_path, report)
                break

            root_started = perf_counter()
            solver.value(2, state)
            interval_compute_seconds += perf_counter() - root_started
            completed_roots += 1
            interval_roots += 1

            if completed_roots % 10 == 0:
                save_checkpoint(checkpoint_status="running", partial_interval=False)
                last_checkpoint_roots = completed_roots

            if time_limit_seconds is not None and perf_counter() - started >= time_limit_seconds:
                report["status"] = "time_limit_reached"
                if completed_roots > last_checkpoint_roots:
                    save_checkpoint(checkpoint_status="time_limit_reached", partial_interval=True)
                else:
                    if report["checkpoints"]:
                        report["checkpoints"][-1]["status"] = "time_limit_reached"
                    write_incremental_report(output_path, report)
                break
        else:
            report["status"] = "max_roots_reached"
            if completed_roots > last_checkpoint_roots:
                save_checkpoint(checkpoint_status="max_roots_reached", partial_interval=True)
            else:
                if report["checkpoints"]:
                    report["checkpoints"][-1]["status"] = "max_roots_reached"
                write_incremental_report(output_path, report)
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        if completed_roots > last_checkpoint_roots:
            save_checkpoint(checkpoint_status="interrupted", partial_interval=True)
        else:
            if report["checkpoints"]:
                report["checkpoints"][-1]["status"] = "interrupted"
            write_incremental_report(output_path, report)
    finally:
        tracemalloc.stop()

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--incremental", action="store_true", help="use one shared solver and checkpoint every 10 roots")
    parser.add_argument(
        "--compare-stage3-cache-isolated", action="store_true",
        help="run three cache limits x three repeats in separate Python processes",
    )
    parser.add_argument(
        "--isolated-output", type=Path,
        default=ROOT / "results" / "profile_dp_cache_isolated_100.json",
        help="new JSON report path for isolated cache comparison; existing files are not overwritten",
    )
    parser.add_argument("--isolated-cache-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-cache-limit", help=argparse.SUPPRESS)
    parser.add_argument("--worker-run-number", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--compare-stage3-cache", action="store_true",
        help="profile independent solvers on the first 100 roots with limits None, 10000, 50000, 100000, 250000",
    )
    parser.add_argument(
        "--stage3-cache-limit", type=int,
        help="maximum cached final-stage values for each solver (0 disables storage)",
    )
    parser.add_argument("--max-roots", type=int, default=500, help="maximum root states in incremental mode (1..500)")
    parser.add_argument("--time-limit-seconds", type=float, help="stop incremental mode after this wall time")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "profile_dp_incremental.json",
        help="new JSON report path; existing files are never overwritten",
    )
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

    if args.isolated_cache_worker:
        if args.worker_cache_limit not in ("none", "50000", "100000"):
            parser.error("isolated worker requires cache limit none, 50000, or 100000")
        if args.worker_run_number not in (1, 2, 3):
            parser.error("isolated worker requires run number 1, 2, or 3")
        cache_limit = None if args.worker_cache_limit == "none" else int(args.worker_cache_limit)
        problem = load_problem(ROOT / "data" / "variant.json")
        states = stage_two_states(problem)
        worker_report = run_isolated_cache_worker(
            problem, states, cache_limit=cache_limit,
            run_number=args.worker_run_number,
        )
        print(json.dumps(worker_report, ensure_ascii=False), flush=True)
        return

    if args.worker_cache_limit is not None or args.worker_run_number is not None:
        parser.error("worker arguments are only valid with --isolated-cache-worker")

    if args.compare_stage3_cache_isolated:
        if (args.incremental or args.compare_stage3_cache or
                args.stage3_cache_limit is not None or args.only is not None or
                args.up_to != 100 or args.max_roots != 500 or
                args.time_limit_seconds is not None or
                args.output != ROOT / "results" / "profile_dp_incremental.json"):
            parser.error("isolated comparison uses fixed 100-root runs; incompatible profile options supplied")
        report = run_isolated_cache_experiment(args.isolated_output)
        print(json.dumps({
            "status": report["status"],
            "completed_runs": len(report["runs"]),
            "successful_runs": sum(run.get("process_status") == "ok" for run in report["runs"]),
            "checks_passed": bool(report["runs"]) and all(
                run.get("checks_passed") for run in report["runs"]
            ),
            "output_file": str(args.isolated_output),
            "aggregates": report["aggregates"],
        }, ensure_ascii=False, indent=2), flush=True)
        return

    if args.isolated_output != ROOT / "results" / "profile_dp_cache_isolated_100.json":
        parser.error("--isolated-output requires --compare-stage3-cache-isolated")
    problem = load_problem(ROOT / "data" / "variant.json")
    states = stage_two_states(problem)
    if args.incremental:
        if args.compare_stage3_cache or args.stage3_cache_limit is not None:
            parser.error("stage-3 cache options cannot be combined with --incremental")
        if args.max_roots < 1 or args.max_roots > 500:
            parser.error("--max-roots must be between 1 and 500")
        if args.time_limit_seconds is not None and args.time_limit_seconds <= 0:
            parser.error("--time-limit-seconds must be positive")
        report = incremental_profile(
            problem,
            states,
            max_roots=args.max_roots,
            time_limit_seconds=args.time_limit_seconds,
            output_path=args.output,
        )
        print(json.dumps({
            "status": report["status"],
            "processed_root_states": (
                report["checkpoints"][-1]["processed_root_states"]
                if report["checkpoints"] else 0
            ),
            "checkpoint_count": len(report["checkpoints"]),
            "output_file": str(args.output),
        }, ensure_ascii=False, indent=2), flush=True)
        return

    if args.compare_stage3_cache:
        if args.stage3_cache_limit is not None:
            parser.error("--stage3-cache-limit cannot be combined with --compare-stage3-cache")
        if args.max_roots != 500 or args.time_limit_seconds is not None:
            parser.error("--max-roots and --time-limit-seconds require --incremental")
        if args.only is not None or args.up_to != 100:
            parser.error("--compare-stage3-cache always uses the first 100 roots")
        if args.output != ROOT / "results" / "profile_dp_incremental.json":
            parser.error("--output requires --incremental")
        report = run_stage3_cache_experiment(problem, states)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return

    if args.stage3_cache_limit is not None and args.stage3_cache_limit < 0:
        parser.error("--stage3-cache-limit must be nonnegative")

    if args.max_roots != 500 or args.time_limit_seconds is not None:
        parser.error("--max-roots and --time-limit-seconds require --incremental")
    if args.output != ROOT / "results" / "profile_dp_incremental.json":
        parser.error("--output requires --incremental")
    sample_sizes = (
        (args.only,) if args.only is not None else
        tuple(size for size in (10, 25, 50, 100, 200) if size <= args.up_to)
    )
    reports = [
        run_profile(
            problem, states, size,
            stage3_cache_limit=args.stage3_cache_limit,
        )[0]
        for size in sample_sizes
    ]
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
