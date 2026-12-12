"""End-to-end tests for the `rats` CLI and legacy standalone wrappers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import brute_force_cracker
import safe_cracker
import super_rats
from rats.cli import main as cli_main


def test_cli_breed_json_and_exports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    json_out = tmp_path / "breed.json"
    csv_out = tmp_path / "breed.csv"
    code = cli_main(
        [
            "breed",
            "--goal",
            "3000",
            "--seed",
            "42",
            "--json",
            "--export-json",
            str(json_out),
            "--export-csv",
            str(csv_out),
        ]
    )
    assert code == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["goal_reached"] is True
    assert json_out.is_file()
    assert csv_out.is_file()


def test_cli_sweep_param_values(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli_main(
        [
            "sweep",
            "--goal",
            "2000",
            "--trials",
            "3",
            "--param",
            "selection",
            "--values",
            "truncation",
            "tournament",
            "--seed",
            "7",
            "--json",
        ]
    )
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data) == 2
    assert data[0]["label"] == "selection=truncation"
    assert data[1]["label"] == "selection=tournament"


def test_cli_crack_and_benchmark(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli_main(["crack", "--combo", "424242", "--algorithm", "coordinate", "--json"])
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["cracked"] is True
    assert data["solution"] == "424242"

    bench_code = cli_main(["benchmark", "--combo", "012", "--trials", "2", "--json"])
    assert bench_code == 0
    bench_data = json.loads(capsys.readouterr().out)
    assert len(bench_data) >= 4


def test_cli_returns_error_code_on_invalid_config(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = cli_main(["breed", "--goal", "-5"])
    assert code == 2
    assert "Error:" in capsys.readouterr().err


def test_legacy_wrappers_work_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    assert super_rats.main(["--goal", "2000", "--seed", "1", "--no-chart"]) == 0
    assert "Super Rats" in capsys.readouterr().out

    assert safe_cracker.main(["--combo", "1234", "--seed", "1"]) == 0
    assert "CRACKED" in capsys.readouterr().out

    assert brute_force_cracker.main(["--combo", "0009"]) == 0
    out = capsys.readouterr().out
    assert "CRACKED" in out
    assert "10" in out  # 0000..0009 => 10 attempts with early exit
