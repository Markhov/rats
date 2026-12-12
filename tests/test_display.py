"""Tests for display formatting, ASCII charts, and JSON/CSV export."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from rats.breeding import BreedingConfig, run_monte_carlo, run_simulation
from rats.crackers import benchmark_crackers, crack_hill_climbing
from rats.display import (
    export_history_csv,
    export_json,
    format_benchmark_table,
    format_crack_report,
    format_monte_carlo_table,
    format_simulation_report,
    render_ascii_chart,
    render_table,
)


def test_render_table_aligns_columns() -> None:
    out = render_table(["Name", "Val"], [["alpha", "1"], ["beta", "100"]], right_align={1})
    lines = out.splitlines()
    assert len(lines) == 6
    assert len({len(line) for line in lines}) == 1
    assert "| alpha |   1 |" in out
    assert "| beta  | 100 |" in out


def test_render_ascii_chart_handles_edge_cases() -> None:
    assert render_ascii_chart([]) == "(no data)"
    single = render_ascii_chart([100.0], title="Single")
    assert "Single" in single
    assert "*" in single

    series = render_ascii_chart([10.0, 20.0, 40.0, 80.0], goal_line=100.0, unit="g")
    assert "Legend:" in series
    assert "-" in series


def test_report_formatters_produce_readable_output() -> None:
    sim = run_simulation(BreedingConfig(goal=3_000, seed=5))
    report = format_simulation_report(sim, show_chart=True, verbose=True)
    assert "GOAL REACHED" in report
    assert "Mean Weight Growth Across Generations" in report

    mc = run_monte_carlo(BreedingConfig(goal=3_000, seed=5), trials=3, label="mc")
    mc_table = format_monte_carlo_table([mc])
    assert "mc" in mc_table

    cracked = crack_hill_climbing("1234", seed=2, record_trace=True)
    crack_report = format_crack_report(cracked, show_trace=True)
    assert "CRACKED" in crack_report
    assert "Attempt" in crack_report

    bench_rows = benchmark_crackers("012", trials=2, seed=2)
    bench_report = format_benchmark_table(bench_rows, "012")
    assert "Lock Cracker Benchmark" in bench_report


def test_export_json_and_csv(tmp_path: Path) -> None:
    sim = run_simulation(BreedingConfig(goal=2_000, seed=1))
    json_path = export_json(sim.to_dict(), tmp_path / "out" / "sim.json")
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["goal_reached"] is True
    assert loaded["generations"] == sim.generations

    csv_path = export_history_csv(sim.history, tmp_path / "out" / "history.csv")
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(sim.history)
    assert rows[0]["generation"] == "0"
