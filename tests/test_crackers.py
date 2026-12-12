"""Tests for the multi-algorithm lock-cracking engine."""

from __future__ import annotations

import pytest

from rats.crackers import (
    CrackerAlgorithm,
    benchmark_crackers,
    crack,
    crack_brute_force,
    crack_coordinate_ascent,
    crack_genetic,
    crack_hill_climbing,
    crack_simulated_annealing,
    fitness,
    normalize_combination,
)


class TestValidationAndFitness:
    def test_normalize_string_and_sequence(self) -> None:
        combo, alphabet = normalize_combination("1234", "0123456789")
        assert combo == ["1", "2", "3", "4"]
        assert len(alphabet) == 10

        combo_ints, _ = normalize_combination([9, 8, 7])
        assert combo_ints == ["9", "8", "7"]

    def test_normalize_rejects_invalid_inputs(self) -> None:
        with pytest.raises(ValueError):
            normalize_combination("", "0123456789")
        with pytest.raises(ValueError):
            normalize_combination("12a", "0123456789")
        with pytest.raises(ValueError):
            normalize_combination("000", "0")

    def test_fitness_counts_exact_matches(self) -> None:
        assert fitness("12345", "10305") == 3
        assert fitness([1, 2, 3], [4, 5, 6]) == 0
        assert fitness("999", "999") == 3


class TestCrackingAlgorithms:
    @pytest.mark.parametrize(
        "algorithm",
        [
            CrackerAlgorithm.HILL_CLIMBING,
            CrackerAlgorithm.COORDINATE_ASCENT,
            CrackerAlgorithm.GENETIC,
            CrackerAlgorithm.SIMULATED_ANNEALING,
        ],
    )
    def test_all_heuristic_algorithms_crack_10_digit_combo(
        self, algorithm: CrackerAlgorithm
    ) -> None:
        target = "6822858902"
        result = crack(target, algorithm, seed=42, max_attempts=50_000)
        assert result.cracked is True
        assert result.solution == target
        assert result.best_fitness == len(target)
        assert result.attempts > 0

    def test_brute_force_exits_early_on_match(self) -> None:
        """Regression test: original brute_force_cracker.py lacked `break`."""
        result = crack_brute_force("00005")
        assert result.cracked is True
        assert result.solution == "00005"
        # 00000, 00001, 00002, 00003, 00004, 00005 -> exactly 6 attempts
        assert result.attempts == 6

    def test_brute_force_respects_max_attempts(self) -> None:
        result = crack_brute_force("99999", max_attempts=50)
        assert result.cracked is False
        assert result.attempts == 50

    def test_coordinate_ascent_worst_case_bound(self) -> None:
        target = "9876543210"
        result = crack_coordinate_ascent(target)
        assert result.cracked is True
        assert result.solution == target
        # At most L * (|alphabet| - 1) = 10 * 9 = 90 attempts
        assert result.attempts <= 90

    def test_coordinate_ascent_handles_already_correct_first_symbol(self) -> None:
        target = "00050"
        result = crack_coordinate_ascent(target)
        assert result.cracked is True
        assert result.solution == target

    def test_custom_hex_alphabet(self) -> None:
        target = "deadbeef"
        alphabet = "0123456789abcdef"
        result = crack_hill_climbing(target, alphabet=alphabet, seed=7)
        assert result.cracked is True
        assert result.solution == target
        assert result.search_space == 16**8

    def test_trace_recording(self) -> None:
        result = crack_hill_climbing("1234", seed=1, record_trace=True)
        assert result.cracked is True
        assert len(result.trace) == result.attempts
        assert result.trace[-1][1] == "1234"
        assert result.trace[-1][2] == 4

    def test_genetic_and_annealing_determinism(self) -> None:
        g1 = crack_genetic("543210", seed=101)
        g2 = crack_genetic("543210", seed=101)
        assert g1.attempts == g2.attempts
        assert g1.solution == g2.solution

        a1 = crack_simulated_annealing("543210", seed=101)
        a2 = crack_simulated_annealing("543210", seed=101)
        assert a1.attempts == a2.attempts
        assert a1.solution == a2.solution

    def test_benchmark_crackers_runs_and_ranks(self) -> None:
        rows = benchmark_crackers("0123", trials=3, seed=42)
        algos = {row.algorithm for row in rows}
        assert CrackerAlgorithm.COORDINATE_ASCENT in algos
        assert CrackerAlgorithm.HILL_CLIMBING in algos
        assert CrackerAlgorithm.BRUTE_FORCE in algos
        assert all(row.success_rate == 1.0 for row in rows)
        # Sorted by mean attempts ascending
        means = [row.mean_attempts for row in rows]
        assert means == sorted(means)
