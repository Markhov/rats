"""Unified command-line interface for the `rats` package."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from rats import __version__
from rats.breeding import (
    BreedingConfig,
    CrossoverStrategy,
    PopulationModel,
    SelectionStrategy,
    parameter_sweep,
    run_monte_carlo,
    run_simulation,
)
from rats.crackers import (
    DEFAULT_SAFE_COMBO,
    DIGITS,
    CrackerAlgorithm,
    benchmark_crackers,
    crack,
)
from rats.display import (
    export_history_csv,
    export_json,
    format_benchmark_table,
    format_crack_report,
    format_monte_carlo_table,
    format_simulation_report,
)

_SWEEP_PARAM_PARSERS: dict[str, Any] = {
    "goal": int,
    "num_rats": int,
    "initial_min_wt": int,
    "initial_max_wt": int,
    "initial_mode_wt": int,
    "mutate_odds": float,
    "mutate_min": float,
    "mutate_max": float,
    "litter_size": int,
    "litters_per_year": int,
    "generation_limit": int,
    "tournament_size": int,
    "blx_alpha": float,
    "selection": SelectionStrategy,
    "crossover": CrossoverStrategy,
    "population_model": PopulationModel,
}


def _add_breeding_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--goal", type=int, default=50_000, help="Target mean weight in grams (default: 50000)"
    )
    parser.add_argument(
        "--num-rats",
        type=int,
        default=20,
        help="Adult breeders retained each generation (default: 20)",
    )
    parser.add_argument(
        "--min-wt", type=int, default=200, help="Initial minimum weight in grams (default: 200)"
    )
    parser.add_argument(
        "--max-wt", type=int, default=600, help="Initial maximum weight in grams (default: 600)"
    )
    parser.add_argument(
        "--mode-wt", type=int, default=300, help="Initial modal weight in grams (default: 300)"
    )
    parser.add_argument(
        "--mutate-odds",
        type=float,
        default=0.01,
        help="Mutation probability per pup (default: 0.01)",
    )
    parser.add_argument(
        "--mutate-min", type=float, default=0.5, help="Minimum mutation multiplier (default: 0.5)"
    )
    parser.add_argument(
        "--mutate-max", type=float, default=1.2, help="Maximum mutation multiplier (default: 1.2)"
    )
    parser.add_argument(
        "--litter-size", type=int, default=8, help="Pups per breeding pair per litter (default: 8)"
    )
    parser.add_argument(
        "--litters-per-year",
        type=int,
        default=10,
        help="Generations per simulated year (default: 10)",
    )
    parser.add_argument(
        "--generation-limit",
        type=int,
        default=500,
        help="Maximum generations to simulate (default: 500)",
    )
    parser.add_argument(
        "--selection",
        choices=[s.value for s in SelectionStrategy],
        default=SelectionStrategy.TRUNCATION.value,
        help="Parent selection strategy (default: truncation)",
    )
    parser.add_argument(
        "--crossover",
        choices=[c.value for c in CrossoverStrategy],
        default=CrossoverStrategy.UNIFORM.value,
        help="Genetic crossover operator (default: uniform)",
    )
    parser.add_argument(
        "--model",
        choices=[m.value for m in PopulationModel],
        default=PopulationModel.SEX_TRACKED.value,
        help="Sex modeling strategy (default: sex_tracked)",
    )
    parser.add_argument(
        "--no-retain-parents",
        action="store_true",
        help="Replace parents entirely with offspring each generation",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducible runs")


def _config_from_args(args: argparse.Namespace) -> BreedingConfig:
    return BreedingConfig(
        goal=args.goal,
        num_rats=args.num_rats,
        initial_min_wt=args.min_wt,
        initial_max_wt=args.max_wt,
        initial_mode_wt=args.mode_wt,
        mutate_odds=args.mutate_odds,
        mutate_min=args.mutate_min,
        mutate_max=args.mutate_max,
        litter_size=args.litter_size,
        litters_per_year=args.litters_per_year,
        generation_limit=args.generation_limit,
        retain_parents=not args.no_retain_parents,
        selection=SelectionStrategy(args.selection),
        crossover=CrossoverStrategy(args.crossover),
        population_model=PopulationModel(args.model),
        seed=args.seed,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level `rats` argument parser."""
    parser = argparse.ArgumentParser(
        prog="rats",
        description="Evolutionary algorithms playground: Super Rats genetic breeding and multi-algorithm lock crackers.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # `rats breed`
    breed_parser = subparsers.add_parser(
        "breed", help="Run a Super Rats genetic algorithm simulation"
    )
    _add_breeding_args(breed_parser)
    breed_parser.add_argument("--no-chart", action="store_true", help="Suppress ASCII growth chart")
    breed_parser.add_argument(
        "--verbose", action="store_true", help="Print per-generation metrics table"
    )
    breed_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="Emit JSON output to stdout"
    )
    breed_parser.add_argument(
        "--export-json", type=str, default=None, help="Save full result JSON to file"
    )
    breed_parser.add_argument(
        "--export-csv", type=str, default=None, help="Save generation history CSV to file"
    )

    # `rats sweep`
    sweep_parser = subparsers.add_parser(
        "sweep", help="Run Monte Carlo trials or sweep a breeding parameter"
    )
    _add_breeding_args(sweep_parser)
    sweep_parser.add_argument(
        "--trials", type=int, default=20, help="Trials per configuration (default: 20)"
    )
    sweep_parser.add_argument(
        "--param",
        choices=sorted(_SWEEP_PARAM_PARSERS.keys()),
        default=None,
        help="Optional BreedingConfig parameter to sweep",
    )
    sweep_parser.add_argument(
        "--values",
        nargs="+",
        default=None,
        help="Space-separated values for --param (e.g. --param mutate_odds --values 0.005 0.01 0.05)",
    )
    sweep_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="Emit JSON output to stdout"
    )
    sweep_parser.add_argument(
        "--export-json", type=str, default=None, help="Save sweep results JSON to file"
    )

    # `rats crack`
    crack_parser = subparsers.add_parser(
        "crack", help="Crack a lock combination with a chosen search algorithm"
    )
    crack_parser.add_argument(
        "--combo",
        type=str,
        default=DEFAULT_SAFE_COMBO,
        help=f"Target combination string (default: {DEFAULT_SAFE_COMBO})",
    )
    crack_parser.add_argument(
        "--algorithm",
        "-a",
        choices=[a.value for a in CrackerAlgorithm],
        default=CrackerAlgorithm.HILL_CLIMBING.value,
        help="Search algorithm (default: hill-climb)",
    )
    crack_parser.add_argument(
        "--alphabet", type=str, default=DIGITS, help="Allowed symbol alphabet (default: 0-9)"
    )
    crack_parser.add_argument(
        "--max-attempts", type=int, default=200_000, help="Maximum attempts before stopping"
    )
    crack_parser.add_argument(
        "--seed", type=int, default=None, help="Random seed for reproducible runs"
    )
    crack_parser.add_argument(
        "--trace", action="store_true", help="Display step-by-step attempt trace"
    )
    crack_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="Emit JSON output to stdout"
    )
    crack_parser.add_argument(
        "--export-json", type=str, default=None, help="Save result JSON to file"
    )

    # `rats benchmark`
    bench_parser = subparsers.add_parser(
        "benchmark", help="Benchmark multiple lock-cracking algorithms side-by-side"
    )
    bench_parser.add_argument(
        "--combo",
        type=str,
        default="99765",
        help="Target combination string (default: 99765)",
    )
    bench_parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=[a.value for a in CrackerAlgorithm],
        default=None,
        help="Algorithms to include (default: all feasible for search space)",
    )
    bench_parser.add_argument(
        "--alphabet", type=str, default=DIGITS, help="Allowed symbol alphabet (default: 0-9)"
    )
    bench_parser.add_argument(
        "--trials", type=int, default=10, help="Trials per stochastic algorithm (default: 10)"
    )
    bench_parser.add_argument(
        "--max-attempts", type=int, default=200_000, help="Maximum attempts per run"
    )
    bench_parser.add_argument("--seed", type=int, default=42, help="Base random seed (default: 42)")
    bench_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="Emit JSON output to stdout"
    )
    bench_parser.add_argument(
        "--export-json", type=str, default=None, help="Save benchmark JSON to file"
    )

    return parser


def _handle_breed(args: argparse.Namespace) -> int:
    cfg = _config_from_args(args)
    result = run_simulation(cfg)

    if args.export_json:
        export_json(result.to_dict(), args.export_json)
    if args.export_csv:
        export_history_csv(result.history, args.export_csv)

    if args.as_json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(
            format_simulation_report(
                result,
                show_chart=not args.no_chart,
                verbose=args.verbose,
            )
        )
    return 0


def _handle_sweep(args: argparse.Namespace) -> int:
    cfg = _config_from_args(args)
    if args.param:
        if not args.values:
            raise ValueError("--values is required when --param is specified")
        parser_fn = _SWEEP_PARAM_PARSERS[args.param]
        parsed_values = [parser_fn(v) for v in args.values]
        summaries = parameter_sweep(cfg, args.param, parsed_values, trials=args.trials)
    else:
        summaries = [run_monte_carlo(cfg, trials=args.trials, label="baseline")]

    payload = [s.to_dict() for s in summaries]
    if args.export_json:
        export_json(payload, args.export_json)

    if args.as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(format_monte_carlo_table(summaries))
    return 0


def _handle_crack(args: argparse.Namespace) -> int:
    result = crack(
        args.combo,
        args.algorithm,
        alphabet=args.alphabet,
        max_attempts=args.max_attempts,
        seed=args.seed,
        record_trace=args.trace,
    )

    if args.export_json:
        export_json(result.to_dict(), args.export_json)

    if args.as_json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(format_crack_report(result, show_trace=args.trace))
    return 0 if result.cracked else 1


def _handle_benchmark(args: argparse.Namespace) -> int:
    rows = benchmark_crackers(
        args.combo,
        algorithms=args.algorithms,
        alphabet=args.alphabet,
        trials=args.trials,
        max_attempts=args.max_attempts,
        seed=args.seed,
    )
    payload = [r.to_dict() for r in rows]

    if args.export_json:
        export_json(payload, args.export_json)

    if args.as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(format_benchmark_table(rows, args.combo))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning a POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "breed":
            return _handle_breed(args)
        if args.command == "sweep":
            return _handle_sweep(args)
        if args.command == "crack":
            return _handle_crack(args)
        if args.command == "benchmark":
            return _handle_benchmark(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
