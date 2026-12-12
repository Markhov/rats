"""Genetic algorithm simulation for breeding a race of giant "super rats".

Provides both a faithful classic model (weight-split sexes) and a biologically
grounded sex-tracked model, along with configurable selection strategies,
crossover operators, reproducible RNG seeding, detailed per-generation metrics,
and Monte Carlo parameter sweeps.
"""

from __future__ import annotations

import math
import random
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Sex(str, Enum):
    """Biological sex of a rat in the simulation."""

    FEMALE = "F"
    MALE = "M"


class SelectionStrategy(str, Enum):
    """Parent selection strategy applied each generation."""

    TRUNCATION = "truncation"
    TOURNAMENT = "tournament"
    ROULETTE = "roulette"


class CrossoverStrategy(str, Enum):
    """Genetic crossover operator used when breeding parent pairs."""

    UNIFORM = "uniform"
    BLX_ALPHA = "blx"
    GAUSSIAN = "gaussian"


class PopulationModel(str, Enum):
    """How sexes are modeled across generations."""

    SEX_TRACKED = "sex_tracked"
    CLASSIC_SPLIT = "classic"


@dataclass(frozen=True, slots=True)
class Rat:
    """An individual rat in the breeding population."""

    weight: int
    sex: Sex
    generation: int = 0
    mutations: int = 0


@dataclass(slots=True)
class BreedingConfig:
    """Configuration for a Super Rats genetic algorithm run.

    All weights are in grams.
    """

    goal: int = 50_000
    num_rats: int = 20
    initial_min_wt: int = 200
    initial_max_wt: int = 600
    initial_mode_wt: int = 300
    initial_female_mode_wt: int | None = None
    initial_male_mode_wt: int | None = None
    mutate_odds: float = 0.01
    mutate_min: float = 0.5
    mutate_max: float = 1.2
    litter_size: int = 8
    litters_per_year: int = 10
    generation_limit: int = 500
    retain_parents: bool = True
    selection: SelectionStrategy = SelectionStrategy.TRUNCATION
    tournament_size: int = 3
    crossover: CrossoverStrategy = CrossoverStrategy.UNIFORM
    blx_alpha: float = 0.1
    population_model: PopulationModel = PopulationModel.SEX_TRACKED
    seed: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.selection, str):
            self.selection = SelectionStrategy(self.selection)
        if isinstance(self.crossover, str):
            self.crossover = CrossoverStrategy(self.crossover)
        if isinstance(self.population_model, str):
            self.population_model = PopulationModel(self.population_model)

        if self.goal <= 0:
            raise ValueError("goal must be positive")
        if self.num_rats < 2:
            raise ValueError("num_rats must be at least 2")
        if self.num_rats % 2 != 0:
            self.num_rats += 1
        if self.initial_min_wt <= 0:
            raise ValueError("initial_min_wt must be positive")
        if self.initial_max_wt < self.initial_min_wt:
            raise ValueError("initial_max_wt must be >= initial_min_wt")
        if not (self.initial_min_wt <= self.initial_mode_wt <= self.initial_max_wt):
            raise ValueError("initial_mode_wt must be within [initial_min_wt, initial_max_wt]")
        for name, val in (
            ("initial_female_mode_wt", self.initial_female_mode_wt),
            ("initial_male_mode_wt", self.initial_male_mode_wt),
        ):
            if val is not None and not (self.initial_min_wt <= val <= self.initial_max_wt):
                raise ValueError(f"{name} must be within [initial_min_wt, initial_max_wt]")
        if not (0.0 <= self.mutate_odds <= 1.0):
            raise ValueError("mutate_odds must be between 0.0 and 1.0")
        if self.mutate_min <= 0 or self.mutate_max < self.mutate_min:
            raise ValueError("mutate_min must be > 0 and <= mutate_max")
        if self.litter_size < 1:
            raise ValueError("litter_size must be at least 1")
        if self.litters_per_year < 1:
            raise ValueError("litters_per_year must be at least 1")
        if self.generation_limit < 1:
            raise ValueError("generation_limit must be at least 1")
        if self.tournament_size < 2:
            raise ValueError("tournament_size must be at least 2")
        if self.blx_alpha < 0.0:
            raise ValueError("blx_alpha must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-friendly dictionary."""
        data = asdict(self)
        data["selection"] = self.selection.value
        data["crossover"] = self.crossover.value
        data["population_model"] = self.population_model.value
        return data


@dataclass(frozen=True, slots=True)
class GenerationStats:
    """Summary statistics captured at the end of each generation."""

    generation: int
    fitness: float
    mean_weight: float
    median_weight: float
    min_weight: int
    max_weight: int
    std_weight: float
    population_size: int
    mutations_this_gen: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SimulationResult:
    """Complete output of a single Super Rats simulation."""

    config: BreedingConfig
    goal_reached: bool
    generations: int
    years: float
    final_fitness: float
    final_mean_weight: float
    max_weight_achieved: int
    total_rats_bred: int
    total_mutations: int
    elapsed_seconds: float
    history: list[GenerationStats] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "goal_reached": self.goal_reached,
            "generations": self.generations,
            "years": round(self.years, 2),
            "final_fitness": round(self.final_fitness, 6),
            "final_mean_weight": round(self.final_mean_weight, 2),
            "max_weight_achieved": self.max_weight_achieved,
            "total_rats_bred": self.total_rats_bred,
            "total_mutations": self.total_mutations,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "history": [entry.to_dict() for entry in self.history],
        }


@dataclass(slots=True)
class MonteCarloSummary:
    """Aggregated metrics across multiple independent simulation trials."""

    label: str
    config: BreedingConfig
    trials: int
    successes: int
    success_rate: float
    mean_generations: float
    median_generations: float
    min_generations: int
    max_generations: int
    std_generations: float
    mean_years: float
    mean_final_weight: float
    total_elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "trials": self.trials,
            "successes": self.successes,
            "success_rate": round(self.success_rate, 4),
            "mean_generations": round(self.mean_generations, 2),
            "median_generations": round(self.median_generations, 2),
            "min_generations": self.min_generations,
            "max_generations": self.max_generations,
            "std_generations": round(self.std_generations, 2),
            "mean_years": round(self.mean_years, 2),
            "mean_final_weight": round(self.mean_final_weight, 2),
            "total_elapsed_seconds": round(self.total_elapsed_seconds, 6),
            "config": self.config.to_dict(),
        }


def populate(
    num_rats: int,
    min_wt: int,
    max_wt: int,
    mode_wt: int,
    *,
    female_mode_wt: int | None = None,
    male_mode_wt: int | None = None,
    rng: random.Random | None = None,
) -> list[Rat]:
    """Initialize an evenly sex-balanced population with triangular weight distribution."""
    gen = rng or random.Random()
    if num_rats < 2:
        raise ValueError("num_rats must be at least 2")
    if num_rats % 2 != 0:
        num_rats += 1

    half = num_rats // 2
    f_mode = mode_wt if female_mode_wt is None else female_mode_wt
    m_mode = mode_wt if male_mode_wt is None else male_mode_wt

    females = [
        Rat(weight=max(1, round(gen.triangular(min_wt, max_wt, f_mode))), sex=Sex.FEMALE)
        for _ in range(half)
    ]
    males = [
        Rat(weight=max(1, round(gen.triangular(min_wt, max_wt, m_mode))), sex=Sex.MALE)
        for _ in range(half)
    ]
    return females + males


def fitness(population: Sequence[Rat | int], goal: int) -> float:
    """Measure population fitness as the ratio of mean weight to target goal."""
    if not population:
        raise ValueError("population cannot be empty")
    if goal <= 0:
        raise ValueError("goal must be positive")
    weights = [r.weight if isinstance(r, Rat) else r for r in population]
    return statistics.mean(weights) / goal


def _select_from_group(
    group: Sequence[Rat],
    count: int,
    strategy: SelectionStrategy,
    tournament_size: int,
    rng: random.Random,
) -> list[Rat]:
    """Select `count` rats from a single-sex candidate group."""
    if not group or count <= 0:
        return []

    if strategy is SelectionStrategy.TRUNCATION:
        ranked = sorted(group, key=lambda r: r.weight)
        return ranked[-count:]

    if strategy is SelectionStrategy.TOURNAMENT:
        k = min(tournament_size, len(group))
        selected: list[Rat] = []
        for _ in range(count):
            contenders = rng.sample(list(group), k)
            selected.append(max(contenders, key=lambda r: r.weight))
        return selected

    if strategy is SelectionStrategy.ROULETTE:
        weights = [max(1, r.weight) for r in group]
        return rng.choices(list(group), weights=weights, k=count)

    raise ValueError(f"Unsupported selection strategy: {strategy}")


def select(
    population: Sequence[Rat],
    to_retain: int,
    *,
    strategy: SelectionStrategy = SelectionStrategy.TRUNCATION,
    population_model: PopulationModel = PopulationModel.SEX_TRACKED,
    tournament_size: int = 3,
    rng: random.Random | None = None,
) -> tuple[list[Rat], list[Rat]]:
    """Select breeding males and females from the population without mutating input."""
    gen = rng or random.Random()
    if to_retain < 2:
        raise ValueError("to_retain must be at least 2")
    to_retain_by_sex = to_retain // 2

    if population_model is PopulationModel.CLASSIC_SPLIT:
        sorted_pop = sorted(population, key=lambda r: r.weight)
        midpoint = len(sorted_pop) // 2
        females_pool = sorted_pop[:midpoint]
        males_pool = sorted_pop[midpoint:]
    else:
        females_pool = [r for r in population if r.sex is Sex.FEMALE]
        males_pool = [r for r in population if r.sex is Sex.MALE]
        if not females_pool or not males_pool:
            # Degenerate fallback if one sex vanished (e.g., tiny population without parent retention)
            sorted_pop = sorted(population, key=lambda r: r.weight)
            midpoint = max(1, len(sorted_pop) // 2)
            females_pool = sorted_pop[:midpoint]
            males_pool = sorted_pop[midpoint:] or sorted_pop[:1]

    selected_females = _select_from_group(
        females_pool, to_retain_by_sex, strategy, tournament_size, gen
    )
    selected_males = _select_from_group(
        males_pool, to_retain_by_sex, strategy, tournament_size, gen
    )
    return selected_males, selected_females


def _crossover_weight(
    w1: int,
    w2: int,
    strategy: CrossoverStrategy,
    blx_alpha: float,
    rng: random.Random,
) -> int:
    """Compute an offspring weight from two parent weights safely."""
    lo, hi = (w1, w2) if w1 <= w2 else (w2, w1)

    if strategy is CrossoverStrategy.UNIFORM:
        return rng.randint(lo, hi)

    if strategy is CrossoverStrategy.BLX_ALPHA:
        span = hi - lo
        ext = span * blx_alpha
        low_bound = max(1.0, lo - ext)
        high_bound = hi + ext
        return max(1, round(rng.uniform(low_bound, high_bound)))

    if strategy is CrossoverStrategy.GAUSSIAN:
        midpoint = (lo + hi) / 2.0
        sigma = max(1.0, (hi - lo) / 2.0)
        return max(1, round(rng.gauss(midpoint, sigma)))

    raise ValueError(f"Unsupported crossover strategy: {strategy}")


def breed(
    males: Sequence[Rat],
    females: Sequence[Rat],
    litter_size: int,
    *,
    generation: int = 1,
    crossover: CrossoverStrategy = CrossoverStrategy.UNIFORM,
    blx_alpha: float = 0.1,
    rng: random.Random | None = None,
) -> list[Rat]:
    """Randomly pair males and females and produce offspring without mutating inputs."""
    gen = rng or random.Random()
    shuffled_males = list(males)
    shuffled_females = list(females)
    gen.shuffle(shuffled_males)
    gen.shuffle(shuffled_females)

    children: list[Rat] = []
    for male, female in zip(shuffled_males, shuffled_females, strict=False):
        for _ in range(litter_size):
            child_weight = _crossover_weight(female.weight, male.weight, crossover, blx_alpha, gen)
            child_sex = Sex.FEMALE if gen.random() < 0.5 else Sex.MALE
            children.append(Rat(weight=child_weight, sex=child_sex, generation=generation))
    return children


def mutate(
    children: Sequence[Rat],
    mutate_odds: float,
    mutate_min: float,
    mutate_max: float,
    *,
    rng: random.Random | None = None,
) -> tuple[list[Rat], int]:
    """Return a new list of rats with random multiplicative weight mutations applied."""
    gen = rng or random.Random()
    mutated: list[Rat] = []
    mutation_count = 0

    for rat in children:
        if mutate_odds > 0.0 and gen.random() <= mutate_odds:
            factor = gen.uniform(mutate_min, mutate_max)
            new_weight = max(1, round(rat.weight * factor))
            mutated.append(
                Rat(
                    weight=new_weight,
                    sex=rat.sex,
                    generation=rat.generation,
                    mutations=rat.mutations + 1,
                )
            )
            mutation_count += 1
        else:
            mutated.append(rat)

    return mutated, mutation_count


def _capture_stats(
    population: Sequence[Rat],
    generation: int,
    goal: int,
    mutations_this_gen: int,
) -> GenerationStats:
    """Compute summary metrics for the current generation."""
    weights = [r.weight for r in population]
    mean_wt = statistics.mean(weights)
    return GenerationStats(
        generation=generation,
        fitness=mean_wt / goal,
        mean_weight=mean_wt,
        median_weight=float(statistics.median(weights)),
        min_weight=min(weights),
        max_weight=max(weights),
        std_weight=statistics.pstdev(weights) if len(weights) > 1 else 0.0,
        population_size=len(weights),
        mutations_this_gen=mutations_this_gen,
    )


def run_simulation(config: BreedingConfig | None = None) -> SimulationResult:
    """Run a full Super Rats genetic algorithm simulation."""
    cfg = config or BreedingConfig()
    rng = random.Random(cfg.seed)
    start = time.perf_counter()

    population = populate(
        cfg.num_rats,
        cfg.initial_min_wt,
        cfg.initial_max_wt,
        cfg.initial_mode_wt,
        female_mode_wt=cfg.initial_female_mode_wt,
        male_mode_wt=cfg.initial_male_mode_wt,
        rng=rng,
    )

    history: list[GenerationStats] = [_capture_stats(population, 0, cfg.goal, 0)]
    popl_fitness = history[0].fitness
    generations = 0
    total_rats_bred = 0
    total_mutations = 0
    max_weight_achieved = history[0].max_weight

    while popl_fitness < 1.0 and generations < cfg.generation_limit:
        generations += 1
        selected_males, selected_females = select(
            population,
            cfg.num_rats,
            strategy=cfg.selection,
            population_model=cfg.population_model,
            tournament_size=cfg.tournament_size,
            rng=rng,
        )
        children = breed(
            selected_males,
            selected_females,
            cfg.litter_size,
            generation=generations,
            crossover=cfg.crossover,
            blx_alpha=cfg.blx_alpha,
            rng=rng,
        )
        children, gen_mutations = mutate(
            children,
            cfg.mutate_odds,
            cfg.mutate_min,
            cfg.mutate_max,
            rng=rng,
        )
        total_rats_bred += len(children)
        total_mutations += gen_mutations

        if cfg.retain_parents:
            population = selected_males + selected_females + children
        else:
            population = children

        stats = _capture_stats(population, generations, cfg.goal, gen_mutations)
        history.append(stats)
        popl_fitness = stats.fitness
        if stats.max_weight > max_weight_achieved:
            max_weight_achieved = stats.max_weight

    elapsed = time.perf_counter() - start
    final_stats = history[-1]

    return SimulationResult(
        config=cfg,
        goal_reached=popl_fitness >= 1.0,
        generations=generations,
        years=generations / cfg.litters_per_year,
        final_fitness=final_stats.fitness,
        final_mean_weight=final_stats.mean_weight,
        max_weight_achieved=max_weight_achieved,
        total_rats_bred=total_rats_bred,
        total_mutations=total_mutations,
        elapsed_seconds=elapsed,
        history=history,
    )


def run_monte_carlo(
    config: BreedingConfig,
    trials: int = 20,
    *,
    label: str = "default",
) -> MonteCarloSummary:
    """Run multiple independent simulation trials and aggregate convergence stats."""
    if trials < 1:
        raise ValueError("trials must be at least 1")

    start = time.perf_counter()
    results: list[SimulationResult] = []
    base_seed = config.seed

    for idx in range(trials):
        trial_seed = None if base_seed is None else base_seed + idx
        trial_cfg = BreedingConfig(
            goal=config.goal,
            num_rats=config.num_rats,
            initial_min_wt=config.initial_min_wt,
            initial_max_wt=config.initial_max_wt,
            initial_mode_wt=config.initial_mode_wt,
            initial_female_mode_wt=config.initial_female_mode_wt,
            initial_male_mode_wt=config.initial_male_mode_wt,
            mutate_odds=config.mutate_odds,
            mutate_min=config.mutate_min,
            mutate_max=config.mutate_max,
            litter_size=config.litter_size,
            litters_per_year=config.litters_per_year,
            generation_limit=config.generation_limit,
            retain_parents=config.retain_parents,
            selection=config.selection,
            tournament_size=config.tournament_size,
            crossover=config.crossover,
            blx_alpha=config.blx_alpha,
            population_model=config.population_model,
            seed=trial_seed,
        )
        results.append(run_simulation(trial_cfg))

    elapsed = time.perf_counter() - start
    gens = [r.generations for r in results]
    successes = sum(1 for r in results if r.goal_reached)

    return MonteCarloSummary(
        label=label,
        config=config,
        trials=trials,
        successes=successes,
        success_rate=successes / trials,
        mean_generations=statistics.mean(gens),
        median_generations=float(statistics.median(gens)),
        min_generations=min(gens),
        max_generations=max(gens),
        std_generations=statistics.stdev(gens) if len(gens) > 1 else 0.0,
        mean_years=statistics.mean(r.years for r in results),
        mean_final_weight=statistics.mean(r.final_mean_weight for r in results),
        total_elapsed_seconds=elapsed,
    )


def parameter_sweep(
    base_config: BreedingConfig,
    param_name: str,
    values: Sequence[Any],
    *,
    trials: int = 10,
) -> list[MonteCarloSummary]:
    """Sweep one BreedingConfig field across multiple values via Monte Carlo trials."""
    if not hasattr(base_config, param_name):
        raise ValueError(f"Unknown BreedingConfig parameter: {param_name!r}")
    if not values:
        raise ValueError("values must not be empty")

    summaries: list[MonteCarloSummary] = []
    for val in values:
        cfg_kwargs = {f: getattr(base_config, f) for f in BreedingConfig.__dataclass_fields__}
        cfg_kwargs[param_name] = val
        cfg = BreedingConfig(**cfg_kwargs)
        label = f"{param_name}={val.value if isinstance(val, Enum) else val}"
        summaries.append(run_monte_carlo(cfg, trials=trials, label=label))

    return summaries


def estimate_generations_bounds(config: BreedingConfig) -> tuple[float, float]:
    """Rough theoretical minimum generations required under pure mutation growth."""
    if config.mutate_max <= 1.0:
        return (math.inf, math.inf)
    start_wt = max(1, config.initial_max_wt)
    if start_wt >= config.goal:
        return (0.0, 0.0)
    min_gens = math.log(config.goal / start_wt) / math.log(config.mutate_max)
    return (min_gens, float(config.generation_limit))
