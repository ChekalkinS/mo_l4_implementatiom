"""Run and validate the full portfolio DP solution.

Run from the repository root with ``python scripts/run_full_solution.py``.
The script uses the project's DP solver with an uncached final stage, writes
the strategy and run summary under ``results/``, and validates every branch
of the recovered policy tree against the model.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import platform
import sys
from threading import Event, Thread
from time import perf_counter
import ctypes
from ctypes import wintypes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dp_solver import DPSolver, terminal_value
from src.model import (
    State,
    apply_scenario,
    apply_trades,
    is_admissible,
    load_problem,
)

DATA_PATH = ROOT / "data" / "variant.json"
STRATEGY_PATH = ROOT / "results" / "full_solution_strategy.json"
SUMMARY_PATH = ROOT / "results" / "full_solution_summary.json"
PRECISION = 50
FINAL_STAGE_CACHE_ENTRIES = 0
ZERO = Decimal("0")


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def working_set_bytes() -> tuple[int, int]:
    """Return current and peak process working set on Windows."""
    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    process = kernel32.GetCurrentProcess()
    ok = psapi.GetProcessMemoryInfo(
        process, ctypes.byref(counters), counters.cb,
    )
    if not ok:
        raise ctypes.WinError()
    return counters.WorkingSetSize, counters.PeakWorkingSetSize


def validate_tree(
    node: dict,
    problem,
    solver: DPSolver,
    path_probability: Decimal = Decimal("1"),
) -> dict:
    """Validate transitions and compute the policy tree's expected terminal value."""
    stage = node["stage"]
    state: State = tuple(Decimal(value) for value in node["state"])
    if stage == len(problem.stages) + 1:
        capital = terminal_value(state, precision=PRECISION)
        if Decimal(node["terminal_capital"]) != capital:
            raise AssertionError("terminal capital does not match terminal state")
        return {
            "decision_nodes": 0,
            "terminal_paths": 1,
            "probability": path_probability,
            "expected_capital": capital,
        }

    value = Decimal(node["bellman_value"])
    controls = tuple(tuple(control) for control in node["optimal_controls"])
    if not controls:
        raise AssertionError(f"stage {stage} has no optimal controls")
    expected_controls = solver.optimal_controls(stage, state)
    if controls != expected_controls:
        raise AssertionError(f"strategy omits or changes an optimal control at stage {stage}")
    if [list(control) for control in controls] != [choice["control"] for choice in node["choices"]]:
        raise AssertionError(f"stage {stage} choice list differs from optimal controls")

    outcomes = []
    selected_metrics = None
    for choice_index, choice in enumerate(node["choices"]):
        control = tuple(choice["control"])
        if not is_admissible(state, control, problem):
            raise AssertionError(f"inadmissible control at stage {stage}: {control}")
        post_trade = apply_trades(state, control, problem)
        branches = choice["branches"]
        if len(branches) != len(problem.stages[stage - 1]):
            raise AssertionError(f"stage {stage} has an incomplete scenario branch set")
        probabilities = sum((Decimal(branch["probability"]) for branch in branches), ZERO)
        if probabilities != Decimal("1"):
            raise AssertionError(f"stage {stage} scenario probabilities sum to {probabilities}")

        control_expected = ZERO
        control_probability_sum = ZERO
        control_nodes = 1
        control_terminal_paths = 0
        for branch, scenario in zip(branches, problem.stages[stage - 1]):
            if branch["scenario"] != scenario.name:
                raise AssertionError(f"unexpected scenario order at stage {stage}")
            probability = Decimal(branch["probability"])
            if probability != scenario.probability:
                raise AssertionError(f"scenario probability mismatch at stage {stage}")
            expected_next = apply_scenario(post_trade, scenario)
            recorded_next = tuple(Decimal(value) for value in branch["next_state"])
            if recorded_next != expected_next:
                raise AssertionError(f"scenario transition mismatch at stage {stage}")
            continuation = branch["continuation"]
            if tuple(Decimal(value) for value in continuation["state"]) != expected_next:
                raise AssertionError(f"continuation state mismatch at stage {stage}")
            result = validate_tree(
                continuation, problem, solver, path_probability * probability,
            )
            control_expected += probability * result["expected_capital"]
            control_probability_sum += result["probability"]
            control_nodes += result["decision_nodes"]
            control_terminal_paths += result["terminal_paths"]
        if control_probability_sum != path_probability:
            raise AssertionError(f"terminal path probabilities do not sum to parent probability at stage {stage}")
        outcomes.append(control_expected)
        if choice_index == 0:
            selected_metrics = (control_nodes, control_terminal_paths, control_probability_sum)

    if any(outcome != value for outcome in outcomes):
        raise AssertionError(f"optimal controls disagree with Bellman value at stage {stage}")
    if value != max(outcomes):
        raise AssertionError(f"Bellman value mismatch at stage {stage}")

    # All stored optimal controls are checked against the same value. The
    # strategy tree is conditional on the policy choice and scenario path.
    chosen_expected = outcomes[0]
    assert selected_metrics is not None
    return {
        "decision_nodes": selected_metrics[0],
        "terminal_paths": selected_metrics[1],
        "probability": selected_metrics[2],
        "expected_capital": chosen_expected,
    }


def main() -> int:
    for output_path in (STRATEGY_PATH, SUMMARY_PATH, ROOT / "results" / "full_solution_run.log"):
        if output_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing result: {output_path}")

    problem = load_problem(DATA_PATH)
    solver = DPSolver(
        problem,
        precision=PRECISION,
        max_stage3_cache_entries=FINAL_STAGE_CACHE_ENTRIES,
    )
    start_utc = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    stop_progress = Event()

    def report_progress() -> None:
        while not stop_progress.wait(30):
            elapsed = perf_counter() - started
            print(
                f"Расчёт продолжается: {elapsed:.0f} с; "
                f"начато состояний Беллмана: {solver._states_started}.",
                flush=True,
            )

    progress_thread = Thread(target=report_progress, daemon=True)
    progress_thread.start()
    print("Полный расчёт запущен.", flush=True)
    try:
        expected_capital = solver.solve()
        solve_seconds = perf_counter() - started
        first_controls = solver.optimal_controls(1, problem.initial_state)
        solve_stats = asdict(solver.stats)

        print(f"Расчёт завершён за {solve_seconds:.3f} с; формирую дерево стратегии.", flush=True)
        strategy = solver.strategy()
        strategy_seconds = perf_counter() - started
        validation = validate_tree(strategy, problem, solver)
    finally:
        stop_progress.set()
        progress_thread.join()
    if validation["expected_capital"] != expected_capital:
        raise AssertionError("strategy expectation differs from full Bellman value")
    if validation["probability"] != Decimal("1"):
        raise AssertionError("terminal path probabilities do not sum to 1")

    STRATEGY_PATH.parent.mkdir(parents=True, exist_ok=True)
    STRATEGY_PATH.write_text(
        json.dumps(strategy, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    strategy_sha256 = hashlib.sha256(STRATEGY_PATH.read_bytes()).hexdigest()
    current_working_set, peak_working_set = working_set_bytes()
    summary = {
        "status": "completed_and_validated",
        "started_utc": start_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "data_file": str(DATA_PATH.relative_to(ROOT)),
        "precision": PRECISION,
        "max_stage3_cache_entries": FINAL_STAGE_CACHE_ENTRIES,
        "expected_terminal_capital": str(expected_capital),
        "expected_income": str(expected_capital - sum(problem.initial_state, ZERO)),
        "initial_controls": [list(control) for control in first_controls],
        "solve_seconds": solve_seconds,
        "solve_and_strategy_seconds": strategy_seconds,
        "decision_nodes": validation["decision_nodes"],
        "terminal_paths": validation["terminal_paths"],
        "terminal_path_probability_sum": str(validation["probability"]),
        "tree_expected_terminal_capital": str(validation["expected_capital"]),
        "strategy_file": str(STRATEGY_PATH.relative_to(ROOT)),
        "strategy_bytes": STRATEGY_PATH.stat().st_size,
        "strategy_sha256": strategy_sha256,
        "run_log": "results/full_solution_run.log",
        "working_set_bytes": current_working_set,
        "peak_working_set_bytes": peak_working_set,
        "solver_stats_at_end_of_solve": solve_stats,
        "solver_stats_after_strategy_validation": asdict(solver.stats),
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Ожидаемый конечный капитал: {expected_capital}")
    print(f"Ожидаемый доход: {summary['expected_income']}")
    print(f"Оптимальные управления этапа 1: {first_controls}")
    print(f"Узлы решений: {validation['decision_nodes']}; конечные пути: {validation['terminal_paths']}")
    print(f"Сумма вероятностей конечных путей: {validation['probability']}")
    print(f"Время вместе со стратегией: {strategy_seconds:.3f} с")
    print(f"Peak Working Set: {peak_working_set / (1024 ** 2):.2f} MiB")
    print(f"Стратегия: {STRATEGY_PATH}")
    print(f"Сводка: {SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
