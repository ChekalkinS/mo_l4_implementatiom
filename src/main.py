"""Command-line runner and profiler for the investment DP solver."""

from __future__ import annotations

import argparse
from decimal import Decimal
from pathlib import Path
import sys
import tracemalloc

from src.dp_solver import ComputationLimitExceeded, DPSolver
from src.model import load_problem

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Solve the investment portfolio with dynamic programming")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "variant.json")
    parser.add_argument(
        "--max-states", type=int, default=50,
        help="diagnostic stop after this many distinct states (0 means unlimited)",
    )
    parser.add_argument(
        "--strategy-output", type=Path,
        default=ROOT / "results" / "optimal_strategy.json",
    )
    args = parser.parse_args(argv)
    if args.max_states < 0:
        parser.error("--max-states must be nonnegative")

    problem = load_problem(args.data)
    solver = DPSolver(problem, max_states=args.max_states or None)
    tracemalloc.start()
    completed = False
    interrupted = False
    try:
        expected_capital = solver.solve()
        completed = True
        initial_capital = sum(problem.initial_state, Decimal("0"))
        first_controls = solver.optimal_controls(1, problem.initial_state)
        strategy_path = solver.save_strategy(args.strategy_output)
        print(f"Ожидаемый конечный капитал: {expected_capital:f}")
        print(f"Ожидаемый доход относительно 1900: {expected_capital - initial_capital:f}")
        print(f"Оптимальное управление первого этапа: {first_controls}")
        print(f"Стратегия сохранена: {strategy_path}")
    except ComputationLimitExceeded as exc:
        print(f"РАСЧЁТ ПРЕРВАН: {exc}; частичный результат не является оптимумом.", file=sys.stderr)
    except KeyboardInterrupt:
        interrupted = True
        print("РАСЧЁТ ОСТАНОВЛЕН ПОЛЬЗОВАТЕЛЕМ; частичный результат не является оптимумом.", file=sys.stderr)
    finally:
        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    stats = solver.stats
    print("Статистика вычислений:")
    print(f"  завершённых состояний Беллмана: {stats.computed_states}")
    print(f"  начатых состояний Беллмана: {stats.states_started}")
    print(f"  кешированные состояния по этапам: {stats.states_by_stage}")
    print(f"  записей в кеше: {stats.cache_entries}")
    print(f"  вызовов функции: {stats.calls}")
    print(f"  попаданий в кеш: {stats.cache_hits}")
    print(f"  просмотрено управлений: {stats.controls_examined}")
    print(f"  сценарных переходов: {stats.scenario_transitions}")
    print(f"  текущий этап при остановке: {stats.current_stage}")
    print(f"  время: {stats.elapsed_seconds:.3f} с")
    print(f"  оценка памяти кеша (shallow): {solver.estimated_cache_bytes() / (1024 ** 2):.2f} MiB")
    print(f"  tracemalloc current/peak: {current_bytes / (1024 ** 2):.2f} / {peak_bytes / (1024 ** 2):.2f} MiB")
    return 130 if interrupted else (0 if completed else 2)


if __name__ == "__main__":
    raise SystemExit(main())
