"""Multi-algorithm combination lock cracking engines.

Implements and benchmarks five approaches against exact-match tumbler feedback:
- Stochastic hill climbing (upgraded classic safe_cracker)
- Coordinate ascent (deterministic per-tumbler search)
- Genetic algorithm (population evolution with crossover & mutation)
- Simulated annealing (probabilistic exploration with cooling schedule)
- Brute force (exhaustive Cartesian product with proper early exit)
"""

from __future__ import annotations

import math
import random
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from itertools import product
from typing import Any

DIGITS = "0123456789"
DEFAULT_SAFE_COMBO = "6822858902"
DEFAULT_BRUTE_FORCE_COMBO = "99765"


class CrackerAlgorithm(str, Enum):
    """Available lock-cracking search strategies."""

    HILL_CLIMBING = "hill-climb"
    COORDINATE_ASCENT = "coordinate"
    GENETIC = "genetic"
    SIMULATED_ANNEALING = "annealing"
    BRUTE_FORCE = "brute-force"


@dataclass(slots=True)
class CrackResult:
    """Outcome and telemetry from a lock-cracking run."""

    algorithm: CrackerAlgorithm
    combination: str
    solution: str
    cracked: bool
    attempts: int
    elapsed_seconds: float
    search_space: int
    best_fitness: int
    fitness_history: list[int] = field(default_factory=list)
    trace: list[tuple[int, str, int]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["algorithm"] = self.algorithm.value
        data["elapsed_seconds"] = round(self.elapsed_seconds, 6)
        return data


@dataclass(slots=True)
class CrackerBenchmarkRow:
    """Aggregated benchmark performance for one algorithm over N trials."""

    algorithm: CrackerAlgorithm
    trials: int
    success_rate: float
    mean_attempts: float
    median_attempts: float
    min_attempts: int
    max_attempts: int
    mean_elapsed_ms: float
    search_space: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm.value,
            "trials": self.trials,
            "success_rate": round(self.success_rate, 4),
            "mean_attempts": round(self.mean_attempts, 2),
            "median_attempts": round(self.median_attempts, 2),
            "min_attempts": self.min_attempts,
            "max_attempts": self.max_attempts,
            "mean_elapsed_ms": round(self.mean_elapsed_ms, 4),
            "search_space": self.search_space,
        }


def normalize_combination(
    combination: str | Sequence[int | str],
    alphabet: str = DIGITS,
) -> tuple[list[str], tuple[str, ...]]:
    """Validate and normalize a combination and its unique symbol alphabet."""
    if not alphabet:
        raise ValueError("alphabet must not be empty")
    unique_alphabet = tuple(dict.fromkeys(alphabet))
    if len(unique_alphabet) < 2:
        raise ValueError("alphabet must contain at least 2 distinct symbols")

    if isinstance(combination, str):
        combo = list(combination)
    else:
        combo = [str(item) for item in combination]

    if not combo:
        raise ValueError("combination must not be empty")

    allowed = set(unique_alphabet)
    invalid = [ch for ch in combo if ch not in allowed]
    if invalid:
        raise ValueError(f"combination contains symbols not in alphabet: {invalid!r}")

    return combo, unique_alphabet


def fitness(combo: Sequence[Any], attempt: Sequence[Any]) -> int:
    """Count the number of positions where attempt matches combo exactly."""
    return sum(1 for a, b in zip(combo, attempt, strict=False) if a == b)


def crack_hill_climbing(
    combination: str | Sequence[int | str],
    *,
    alphabet: str = DIGITS,
    max_attempts: int = 100_000,
    seed: int | None = None,
    record_trace: bool = False,
) -> CrackResult:
    """Crack a combination using stochastic hill climbing.

    Avoids wasted no-op mutations by always choosing a new symbol for the
    mutated tumbler wheel.
    """
    combo, symbols = normalize_combination(combination, alphabet)
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    rng = random.Random(seed)
    n = len(combo)
    search_space = len(symbols) ** n
    start = time.perf_counter()

    best_attempt = [symbols[0]] * n
    best_grade = fitness(combo, best_attempt)
    history = [best_grade]
    trace: list[tuple[int, str, int]] = []
    attempts = 0

    while best_grade < n and attempts < max_attempts:
        attempts += 1
        candidate = best_attempt.copy()
        wheel = rng.randrange(n)
        current_symbol = candidate[wheel]
        # Pick a genuinely different symbol to avoid wasted iterations.
        new_symbol = rng.choice(symbols)
        while new_symbol == current_symbol:
            new_symbol = rng.choice(symbols)
        candidate[wheel] = new_symbol

        grade = fitness(combo, candidate)
        if grade > best_grade:
            best_attempt = candidate
            best_grade = grade
            history.append(best_grade)

        if record_trace:
            trace.append((attempts, "".join(candidate), grade))

    elapsed = time.perf_counter() - start
    return CrackResult(
        algorithm=CrackerAlgorithm.HILL_CLIMBING,
        combination="".join(combo),
        solution="".join(best_attempt),
        cracked=best_grade == n,
        attempts=attempts,
        elapsed_seconds=elapsed,
        search_space=search_space,
        best_fitness=best_grade,
        fitness_history=history,
        trace=trace,
    )


def crack_coordinate_ascent(
    combination: str | Sequence[int | str],
    *,
    alphabet: str = DIGITS,
    max_attempts: int = 100_000,
    record_trace: bool = False,
) -> CrackResult:
    """Deterministically crack a combination one tumbler wheel at a time.

    Guarantees cracking any length-L combination in at most L * (|alphabet| - 1)
    tries whenever exact-match feedback is available.
    """
    combo, symbols = normalize_combination(combination, alphabet)
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    n = len(combo)
    search_space = len(symbols) ** n
    start = time.perf_counter()

    best_attempt = [symbols[0]] * n
    best_grade = fitness(combo, best_attempt)
    history = [best_grade]
    trace: list[tuple[int, str, int]] = []
    attempts = 0

    for wheel in range(n):
        if best_grade == n or attempts >= max_attempts:
            break
        initial_symbol = best_attempt[wheel]
        for sym in symbols:
            if sym == initial_symbol:
                continue
            if attempts >= max_attempts:
                break
            attempts += 1
            candidate = best_attempt.copy()
            candidate[wheel] = sym
            grade = fitness(combo, candidate)
            if record_trace:
                trace.append((attempts, "".join(candidate), grade))
            if grade > best_grade:
                best_attempt = candidate
                best_grade = grade
                history.append(best_grade)
                break
            if grade < best_grade:
                # Moving away from initial_symbol lowered fitness => initial_symbol was already right!
                break

    elapsed = time.perf_counter() - start
    return CrackResult(
        algorithm=CrackerAlgorithm.COORDINATE_ASCENT,
        combination="".join(combo),
        solution="".join(best_attempt),
        cracked=best_grade == n,
        attempts=attempts,
        elapsed_seconds=elapsed,
        search_space=search_space,
        best_fitness=best_grade,
        fitness_history=history,
        trace=trace,
    )


def crack_genetic(
    combination: str | Sequence[int | str],
    *,
    alphabet: str = DIGITS,
    population_size: int = 40,
    mutation_rate: float | None = None,
    elitism: int = 4,
    max_attempts: int = 100_000,
    seed: int | None = None,
    record_trace: bool = False,
) -> CrackResult:
    """Crack a combination using a genetic algorithm with tournament selection and crossover."""
    combo, symbols = normalize_combination(combination, alphabet)
    if population_size < 4:
        raise ValueError("population_size must be at least 4")
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    rng = random.Random(seed)
    n = len(combo)
    search_space = len(symbols) ** n
    mut_rate = (1.0 / n) if mutation_rate is None else mutation_rate
    elite_count = max(1, min(elitism, population_size // 2))
    start = time.perf_counter()

    population = [[rng.choice(symbols) for _ in range(n)] for _ in range(population_size)]
    scores = [fitness(combo, ind) for ind in population]
    attempts = len(population)

    best_idx = max(range(population_size), key=lambda i: scores[i])
    best_attempt = population[best_idx].copy()
    best_grade = scores[best_idx]
    history = [best_grade]
    trace: list[tuple[int, str, int]] = []

    if record_trace:
        trace.append((attempts, "".join(best_attempt), best_grade))

    while best_grade < n and attempts < max_attempts:
        ranked_indices = sorted(range(population_size), key=lambda i: scores[i], reverse=True)
        next_pop = [population[i].copy() for i in ranked_indices[:elite_count]]

        while len(next_pop) < population_size:
            # Tournament selection (size 3)
            t1 = max(
                rng.sample(range(population_size), min(3, population_size)), key=lambda i: scores[i]
            )
            t2 = max(
                rng.sample(range(population_size), min(3, population_size)), key=lambda i: scores[i]
            )
            p1, p2 = population[t1], population[t2]

            # Uniform crossover + per-gene mutation
            child = [p1[j] if rng.random() < 0.5 else p2[j] for j in range(n)]
            for j in range(n):
                if rng.random() < mut_rate:
                    child[j] = rng.choice(symbols)
            next_pop.append(child)

        population = next_pop
        scores = []
        for ind in population:
            if attempts >= max_attempts:
                scores.append(0)
                continue
            attempts += 1
            sc = fitness(combo, ind)
            scores.append(sc)
            if sc > best_grade:
                best_grade = sc
                best_attempt = ind.copy()
                history.append(best_grade)
                if record_trace:
                    trace.append((attempts, "".join(best_attempt), best_grade))
                if best_grade == n:
                    break

    elapsed = time.perf_counter() - start
    return CrackResult(
        algorithm=CrackerAlgorithm.GENETIC,
        combination="".join(combo),
        solution="".join(best_attempt),
        cracked=best_grade == n,
        attempts=attempts,
        elapsed_seconds=elapsed,
        search_space=search_space,
        best_fitness=best_grade,
        fitness_history=history,
        trace=trace,
    )


def crack_simulated_annealing(
    combination: str | Sequence[int | str],
    *,
    alphabet: str = DIGITS,
    initial_temp: float = 1.5,
    cooling_rate: float = 0.995,
    min_temp: float = 0.01,
    max_attempts: int = 100_000,
    seed: int | None = None,
    record_trace: bool = False,
) -> CrackResult:
    """Crack a combination using simulated annealing with geometric cooling."""
    combo, symbols = normalize_combination(combination, alphabet)
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    if initial_temp <= 0 or not (0 < cooling_rate < 1):
        raise ValueError("initial_temp must be > 0 and cooling_rate must be in (0, 1)")

    rng = random.Random(seed)
    n = len(combo)
    search_space = len(symbols) ** n
    start = time.perf_counter()

    current = [rng.choice(symbols) for _ in range(n)]
    current_grade = fitness(combo, current)
    best_attempt = current.copy()
    best_grade = current_grade
    history = [best_grade]
    trace: list[tuple[int, str, int]] = []
    temp = initial_temp
    attempts = 0

    while best_grade < n and attempts < max_attempts:
        attempts += 1
        candidate = current.copy()
        wheel = rng.randrange(n)
        old_sym = candidate[wheel]
        new_sym = rng.choice(symbols)
        while new_sym == old_sym:
            new_sym = rng.choice(symbols)
        candidate[wheel] = new_sym

        grade = fitness(combo, candidate)
        delta = grade - current_grade
        if delta >= 0 or rng.random() < math.exp(delta / max(temp, min_temp)):
            current = candidate
            current_grade = grade
            if current_grade > best_grade:
                best_attempt = current.copy()
                best_grade = current_grade
                history.append(best_grade)

        if record_trace:
            trace.append((attempts, "".join(candidate), grade))

        temp = max(min_temp, temp * cooling_rate)

    elapsed = time.perf_counter() - start
    return CrackResult(
        algorithm=CrackerAlgorithm.SIMULATED_ANNEALING,
        combination="".join(combo),
        solution="".join(best_attempt),
        cracked=best_grade == n,
        attempts=attempts,
        elapsed_seconds=elapsed,
        search_space=search_space,
        best_fitness=best_grade,
        fitness_history=history,
        trace=trace,
    )


def crack_brute_force(
    combination: str | Sequence[int | str],
    *,
    alphabet: str = DIGITS,
    max_attempts: int | None = 1_000_000,
    record_trace: bool = False,
) -> CrackResult:
    """Crack a combination exhaustively via Cartesian product, exiting immediately on match."""
    combo, symbols = normalize_combination(combination, alphabet)
    if max_attempts is not None and max_attempts < 1:
        raise ValueError("max_attempts must be at least 1 when specified")

    target = tuple(combo)
    n = len(combo)
    search_space = len(symbols) ** n
    start = time.perf_counter()

    attempts = 0
    best_attempt: tuple[str, ...] = (symbols[0],) * n
    best_grade = 0
    cracked = False
    trace: list[tuple[int, str, int]] = []

    for perm in product(symbols, repeat=n):
        attempts += 1
        if perm == target:
            best_attempt = perm
            best_grade = n
            cracked = True
            if record_trace:
                trace.append((attempts, "".join(perm), n))
            break
        if record_trace:
            trace.append((attempts, "".join(perm), fitness(target, perm)))
        if max_attempts is not None and attempts >= max_attempts:
            best_attempt = perm
            best_grade = fitness(target, perm)
            break

    elapsed = time.perf_counter() - start
    history = [0, best_grade] if cracked else [best_grade]
    return CrackResult(
        algorithm=CrackerAlgorithm.BRUTE_FORCE,
        combination="".join(combo),
        solution="".join(best_attempt),
        cracked=cracked,
        attempts=attempts,
        elapsed_seconds=elapsed,
        search_space=search_space,
        best_fitness=best_grade,
        fitness_history=history,
        trace=trace,
    )


def crack(
    combination: str | Sequence[int | str],
    algorithm: CrackerAlgorithm | str = CrackerAlgorithm.HILL_CLIMBING,
    *,
    alphabet: str = DIGITS,
    max_attempts: int = 100_000,
    seed: int | None = None,
    record_trace: bool = False,
) -> CrackResult:
    """Dispatch to the requested lock-cracking algorithm."""
    algo = CrackerAlgorithm(algorithm) if isinstance(algorithm, str) else algorithm

    if algo is CrackerAlgorithm.HILL_CLIMBING:
        return crack_hill_climbing(
            combination,
            alphabet=alphabet,
            max_attempts=max_attempts,
            seed=seed,
            record_trace=record_trace,
        )
    if algo is CrackerAlgorithm.COORDINATE_ASCENT:
        return crack_coordinate_ascent(
            combination,
            alphabet=alphabet,
            max_attempts=max_attempts,
            record_trace=record_trace,
        )
    if algo is CrackerAlgorithm.GENETIC:
        return crack_genetic(
            combination,
            alphabet=alphabet,
            max_attempts=max_attempts,
            seed=seed,
            record_trace=record_trace,
        )
    if algo is CrackerAlgorithm.SIMULATED_ANNEALING:
        return crack_simulated_annealing(
            combination,
            alphabet=alphabet,
            max_attempts=max_attempts,
            seed=seed,
            record_trace=record_trace,
        )
    if algo is CrackerAlgorithm.BRUTE_FORCE:
        return crack_brute_force(
            combination,
            alphabet=alphabet,
            max_attempts=max_attempts,
            record_trace=record_trace,
        )

    raise ValueError(f"Unsupported algorithm: {algorithm}")


def benchmark_crackers(
    combination: str | Sequence[int | str],
    *,
    algorithms: Sequence[CrackerAlgorithm | str] | None = None,
    alphabet: str = DIGITS,
    trials: int = 10,
    max_attempts: int = 200_000,
    seed: int | None = 42,
) -> list[CrackerBenchmarkRow]:
    """Benchmark multiple cracking algorithms side-by-side on the same combination."""
    if trials < 1:
        raise ValueError("trials must be at least 1")

    combo, symbols = normalize_combination(combination, alphabet)
    combo_str = "".join(combo)
    search_space = len(symbols) ** len(combo)

    if algorithms is None:
        selected = [
            CrackerAlgorithm.COORDINATE_ASCENT,
            CrackerAlgorithm.HILL_CLIMBING,
            CrackerAlgorithm.SIMULATED_ANNEALING,
            CrackerAlgorithm.GENETIC,
        ]
        if search_space <= max_attempts:
            selected.append(CrackerAlgorithm.BRUTE_FORCE)
    else:
        selected = [CrackerAlgorithm(a) if isinstance(a, str) else a for a in algorithms]

    rows: list[CrackerBenchmarkRow] = []
    for algo in selected:
        # Deterministic algorithms only need 1 trial unless user compares timing variance
        algo_trials = 1 if algo in (CrackerAlgorithm.BRUTE_FORCE,) else trials
        results: list[CrackResult] = []
        for idx in range(algo_trials):
            trial_seed = None if seed is None else seed + idx
            results.append(
                crack(
                    combo_str,
                    algo,
                    alphabet=alphabet,
                    max_attempts=max_attempts,
                    seed=trial_seed,
                )
            )
        attempts_list = [r.attempts for r in results]
        success_rate = sum(1 for r in results if r.cracked) / len(results)
        rows.append(
            CrackerBenchmarkRow(
                algorithm=algo,
                trials=len(results),
                success_rate=success_rate,
                mean_attempts=statistics.mean(attempts_list),
                median_attempts=float(statistics.median(attempts_list)),
                min_attempts=min(attempts_list),
                max_attempts=max(attempts_list),
                mean_elapsed_ms=statistics.mean(r.elapsed_seconds * 1000.0 for r in results),
                search_space=search_space,
            )
        )

    rows.sort(key=lambda r: (r.success_rate != 1.0, r.mean_attempts))
    return rows
