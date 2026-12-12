"""Terminal visualization, tables, and JSON/CSV export utilities."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rats.breeding import GenerationStats, MonteCarloSummary, SimulationResult
from rats.crackers import CrackerBenchmarkRow, CrackResult


def render_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    right_align: set[int] | None = None,
) -> str:
    """Render a clean ASCII table with automatic column sizing."""
    align_right = right_align or set()
    str_rows = [[str(cell) for cell in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in str_rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def _fmt_row(cells: Sequence[str]) -> str:
        parts = []
        for idx, cell in enumerate(cells):
            if idx in align_right:
                parts.append(cell.rjust(widths[idx]))
            else:
                parts.append(cell.ljust(widths[idx]))
        return "| " + " | ".join(parts) + " |"

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    lines = [sep, _fmt_row(headers), sep]
    for row in str_rows:
        lines.append(_fmt_row(row))
    lines.append(sep)
    return "\n".join(lines)


def render_ascii_chart(
    values: Sequence[float],
    *,
    width: int = 60,
    height: int = 12,
    title: str = "",
    goal_line: float | None = None,
    unit: str = "",
) -> str:
    """Render a crisp, terminal-safe ASCII line plot for a numeric series."""
    if not values:
        return "(no data)"

    n = len(values)
    plot_w = max(10, min(width, n) if n > 10 else width)
    plot_h = max(4, height)

    # Downsample or stretch to plot_w columns
    sampled: list[float] = []
    if n == 1:
        sampled = [float(values[0])] * plot_w
    else:
        for col in range(plot_w):
            pos = col * (n - 1) / (plot_w - 1)
            lo_idx = int(pos)
            hi_idx = min(n - 1, lo_idx + 1)
            frac = pos - lo_idx
            sampled.append(values[lo_idx] * (1.0 - frac) + values[hi_idx] * frac)

    y_min = min(sampled)
    y_max = max(sampled)
    if goal_line is not None:
        y_max = max(y_max, goal_line)
        y_min = min(y_min, goal_line)
    if y_max == y_min:
        y_max = y_min + 1.0

    grid = [[" " for _ in range(plot_w)] for _ in range(plot_h)]

    if goal_line is not None:
        goal_row = plot_h - 1 - round((goal_line - y_min) / (y_max - y_min) * (plot_h - 1))
        goal_row = max(0, min(plot_h - 1, goal_row))
        for col in range(plot_w):
            grid[goal_row][col] = "-"

    for col, val in enumerate(sampled):
        row = plot_h - 1 - round((val - y_min) / (y_max - y_min) * (plot_h - 1))
        row = max(0, min(plot_h - 1, row))
        grid[row][col] = "*"
        for fill_row in range(row + 1, plot_h):
            if grid[fill_row][col] == " ":
                grid[fill_row][col] = "."

    def _fmt_y(v: float) -> str:
        if abs(v) >= 1000:
            return f"{v:,.0f}{unit}"
        return f"{v:.1f}{unit}"

    y_labels = [_fmt_y(y_max - (y_max - y_min) * r / (plot_h - 1)) for r in range(plot_h)]
    label_w = max(len(lbl) for lbl in y_labels)

    lines: list[str] = []
    if title:
        lines.append(title)
    for r in range(plot_h):
        lines.append(f"{y_labels[r].rjust(label_w)} | {''.join(grid[r])}")
    lines.append(" " * label_w + " +" + "-" * plot_w)

    x_left = "Gen 0"
    x_right = f"Gen {n - 1}"
    pad = max(1, plot_w - len(x_left) - len(x_right))
    lines.append(" " * (label_w + 2) + x_left + " " * pad + x_right)
    if goal_line is not None:
        lines.append(" " * (label_w + 2) + f"Legend: * mean weight   - goal ({_fmt_y(goal_line)})")
    return "\n".join(lines)


def format_simulation_report(
    result: SimulationResult,
    *,
    show_chart: bool = True,
    verbose: bool = False,
) -> str:
    """Format a human-readable summary report for a Super Rats run."""
    cfg = result.config
    status = "GOAL REACHED" if result.goal_reached else "GENERATION LIMIT REACHED"
    lines = [
        f"=== Super Rats Breeding Simulation ({status}) ===",
        f"Model       : {cfg.population_model.value} | Selection: {cfg.selection.value} | Crossover: {cfg.crossover.value}",
        f"Population  : {cfg.num_rats} breeders | Litter size: {cfg.litter_size} | Mutation odds: {cfg.mutate_odds:.2%}",
        f"Target Goal : {cfg.goal:,} g ({cfg.goal / 1000:.2f} kg)",
        f"Result      : {result.generations} generations ({result.years:.1f} years)",
        f"Final Mean  : {result.final_mean_weight:,.1f} g (fitness {result.final_fitness:.4f})",
        f"Heaviest Rat: {result.max_weight_achieved:,} g ({result.max_weight_achieved / 1000:.2f} kg)",
        f"Totals      : {result.total_rats_bred:,} rats bred | {result.total_mutations:,} mutations",
        f"Runtime     : {result.elapsed_seconds * 1000:.2f} ms",
    ]

    if verbose and result.history:
        lines.append("")
        rows = [
            [
                str(s.generation),
                f"{s.fitness:.4f}",
                f"{s.mean_weight:,.1f}",
                f"{s.median_weight:,.1f}",
                f"{s.min_weight:,}",
                f"{s.max_weight:,}",
                str(s.mutations_this_gen),
            ]
            for s in result.history
        ]
        lines.append(
            render_table(
                ["Gen", "Fitness", "Mean (g)", "Median (g)", "Min (g)", "Max (g)", "Mutations"],
                rows,
                right_align={0, 1, 2, 3, 4, 5, 6},
            )
        )

    if show_chart and len(result.history) > 1:
        lines.append("")
        mean_series = [s.mean_weight for s in result.history]
        lines.append(
            render_ascii_chart(
                mean_series,
                title="Mean Weight Growth Across Generations",
                goal_line=float(cfg.goal),
                unit="g",
            )
        )

    return "\n".join(lines)


def format_monte_carlo_table(summaries: Sequence[MonteCarloSummary]) -> str:
    """Format one or more Monte Carlo summaries as an aligned ASCII table."""
    rows = [
        [
            s.label,
            str(s.trials),
            f"{s.success_rate:.0%}",
            f"{s.mean_generations:.1f}",
            f"{s.median_generations:.1f}",
            f"{s.min_generations}-{s.max_generations}",
            f"{s.std_generations:.1f}",
            f"{s.mean_years:.1f}",
            f"{s.total_elapsed_seconds * 1000:.1f}",
        ]
        for s in summaries
    ]
    return render_table(
        [
            "Config",
            "Trials",
            "Success",
            "Mean Gen",
            "Median",
            "Range",
            "StdDev",
            "Mean Yrs",
            "Time (ms)",
        ],
        rows,
        right_align={1, 2, 3, 4, 5, 6, 7, 8},
    )


def format_crack_report(result: CrackResult, *, show_trace: bool = False) -> str:
    """Format a human-readable report for a single lock-cracking run."""
    status = "CRACKED" if result.cracked else "MAX ATTEMPTS REACHED"
    reduction = (
        result.search_space / result.attempts if result.attempts > 0 else float(result.search_space)
    )
    lines = [
        f"=== Safe Cracker ({result.algorithm.value}) - {status} ===",
        f"Target Combo : {result.combination}",
        f"Solution     : {result.solution} (fitness {result.best_fitness}/{len(result.combination)})",
        f"Attempts     : {result.attempts:,} (search space: {result.search_space:,}; {reduction:,.1f}x smaller)",
        f"Runtime      : {result.elapsed_seconds * 1000:.3f} ms",
    ]
    if show_trace and result.trace:
        lines.append("")
        limit = 50
        displayed = result.trace[:limit]
        rows = [[str(step), guess, str(score)] for step, guess, score in displayed]
        lines.append(render_table(["Attempt", "Candidate", "Fitness"], rows, right_align={0, 2}))
        if len(result.trace) > limit:
            lines.append(f"... ({len(result.trace) - limit} more trace entries omitted)")
    return "\n".join(lines)


def format_benchmark_table(rows: Sequence[CrackerBenchmarkRow], combination: str) -> str:
    """Format a multi-algorithm lock-cracker benchmark comparison table."""
    search_space = rows[0].search_space if rows else 0
    header = f"=== Lock Cracker Benchmark (combo={combination!r}, space={search_space:,}) ==="
    table_rows = [
        [
            r.algorithm.value,
            str(r.trials),
            f"{r.success_rate:.0%}",
            f"{r.mean_attempts:,.1f}",
            f"{r.median_attempts:,.1f}",
            f"{r.min_attempts:,}-{r.max_attempts:,}",
            f"{r.mean_elapsed_ms:.3f}",
        ]
        for r in rows
    ]
    table = render_table(
        ["Algorithm", "Trials", "Success", "Mean Tries", "Median", "Range", "Mean (ms)"],
        table_rows,
        right_align={1, 2, 3, 4, 5, 6},
    )
    return f"{header}\n{table}"


def export_json(payload: Any, path: str | Path) -> Path:
    """Write a JSON-serializable payload cleanly to disk."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return dest


def export_history_csv(history: Sequence[GenerationStats], path: str | Path) -> Path:
    """Write per-generation breeding telemetry to a CSV file."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "generation",
        "fitness",
        "mean_weight",
        "median_weight",
        "min_weight",
        "max_weight",
        "std_weight",
        "population_size",
        "mutations_this_gen",
    ]
    with dest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for entry in history:
            writer.writerow(entry.to_dict())
    return dest
