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


def write_incremental_report(path: Path, report: dict[str, Any]) -> None:
    """Atomically persist all checkpoints collected so far."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(path)


def process_rss() -> dict[str, Any]:
    """Return current resident set size, or an explicit unavailable status."""
    try:
        import psutil  # type: ignore[import-not-found]
    except ImportError:
        psutil = None
    if psutil is not None:
        try:
            return {"bytes": int(psutil.Process(os.getpid()).memory_info().rss),
                    "status": "available", "method": "psutil"}
        except Exception as exc:
            psutil_error = f"psutil: {type(exc).__name__}: {exc}"
    else:
        psutil_error = "psutil is not installed"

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
                return {"bytes": int(counters.WorkingSetSize), "status": "available",
                        "method": "Windows GetProcessMemoryInfo (WorkingSetSize)"}
            win_error = ctypes.get_last_error()
            raise OSError(win_error, ctypes.FormatError(win_error))
        except Exception as exc:
            return {"bytes": None, "status": "unavailable",
                    "method": "Windows GetProcessMemoryInfo",
                    "reason": f"{psutil_error}; {type(exc).__name__}: {exc}"}

    # Linux exposes current RSS in resident pages in /proc/self/statm.
    try:
        resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
        return {"bytes": resident_pages * os.sysconf("SC_PAGE_SIZE"),
                "status": "available", "method": "/proc/self/statm"}
    except Exception as exc:
        return {"bytes": None, "status": "unavailable", "method": None,
                "reason": f"{psutil_error}; {type(exc).__name__}: {exc}"}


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
