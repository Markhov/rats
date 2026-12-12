"""Tests for the Super Rats genetic algorithm engine."""

from __future__ import annotations

import math
import random

import pytest

from rats.breeding import (
    BreedingConfig,
    CrossoverStrategy,
    PopulationModel,
    Rat,
    SelectionStrategy,
    Sex,
    breed,
    estimate_generations_bounds,
    fitness,
    mutate,
    parameter_sweep,
    populate,
    run_monte_carlo,
    run_simulation,
    select,
)


class TestBreedingConfig:
    def test_odd_num_rats_is_rounded_up_to_even(self) -> None:
        cfg = BreedingConfig(num_rats=21)
        assert cfg.num_rats == 22

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"goal": 0},
            {"num_rats": 1},
            {"initial_min_wt": 0},
            {"initial_min_wt": 500, "initial_max_wt": 400},
            {"initial_min_wt": 200, "initial_max_wt": 600, "initial_mode_wt": 700},
            {"initial_female_mode_wt": 999},
            {"mutate_odds": -0.1},
            {"mutate_odds": 1.5},
            {"mutate_min": 0.0},
            {"mutate_min": 1.5, "mutate_max": 1.2},
            {"litter_size": 0},
            {"litters_per_year": 0},
            {"generation_limit": 0},
            {"tournament_size": 1},
            {"blx_alpha": -0.5},
        ],
    )
    def test_invalid_configs_raise_value_error(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            BreedingConfig(**kwargs)

    def test_string_enum_coercion(self) -> None:
        cfg = BreedingConfig(
            selection="tournament",  # type: ignore[arg-type]
            crossover="blx",  # type: ignore[arg-type]
            population_model="classic",  # type: ignore[arg-type]
        )
        assert cfg.selection is SelectionStrategy.TOURNAMENT
        assert cfg.crossover is CrossoverStrategy.BLX_ALPHA
        assert cfg.population_model is PopulationModel.CLASSIC_SPLIT


class TestCoreOperators:
    def test_populate_balanced_sexes_and_bounds(self) -> None:
        pop = populate(20, 200, 600, 300, rng=random.Random(7))
        assert len(pop) == 20
        females = [r for r in pop if r.sex is Sex.FEMALE]
        males = [r for r in pop if r.sex is Sex.MALE]
        assert len(females) == 10
        assert len(males) == 10
        assert all(200 <= r.weight <= 600 for r in pop)

    def test_fitness_accepts_rats_and_ints(self) -> None:
        rats = [Rat(250, Sex.FEMALE), Rat(750, Sex.MALE)]
        assert fitness(rats, 1000) == pytest.approx(0.5)
        assert fitness([250, 750], 1000) == pytest.approx(0.5)

    def test_fitness_rejects_empty_or_non_positive_goal(self) -> None:
        with pytest.raises(ValueError):
            fitness([], 1000)
        with pytest.raises(ValueError):
            fitness([100], 0)

    def test_breed_handles_heavier_female_than_male_safely(self) -> None:
        """Regression test: original super_rats.py crashed if female > male."""
        males = [Rat(200, Sex.MALE)]
        females = [Rat(800, Sex.FEMALE)]
        children = breed(males, females, litter_size=12, rng=random.Random(1))
        assert len(children) == 12
        assert all(200 <= c.weight <= 800 for c in children)

    def test_breed_does_not_mutate_parent_lists(self) -> None:
        males = [Rat(300, Sex.MALE), Rat(400, Sex.MALE), Rat(500, Sex.MALE)]
        females = [Rat(250, Sex.FEMALE), Rat(350, Sex.FEMALE), Rat(450, Sex.FEMALE)]
        males_before = list(males)
        females_before = list(females)
        breed(males, females, litter_size=4, rng=random.Random(42))
        assert males == males_before
        assert females == females_before

    @pytest.mark.parametrize("strategy", list(CrossoverStrategy))
    def test_all_crossover_strategies_produce_positive_weights(
        self, strategy: CrossoverStrategy
    ) -> None:
        males = [Rat(100, Sex.MALE), Rat(300, Sex.MALE)]
        females = [Rat(120, Sex.FEMALE), Rat(280, Sex.FEMALE)]
        children = breed(males, females, litter_size=10, crossover=strategy, rng=random.Random(9))
        assert len(children) == 20
        assert all(c.weight >= 1 for c in children)

    @pytest.mark.parametrize("strategy", list(SelectionStrategy))
    @pytest.mark.parametrize("model", list(PopulationModel))
    def test_select_all_strategies_and_models(
        self, strategy: SelectionStrategy, model: PopulationModel
    ) -> None:
        pop = populate(40, 200, 600, 300, rng=random.Random(11))
        males, females = select(
            pop, 12, strategy=strategy, population_model=model, rng=random.Random(12)
        )
        assert len(males) == 6
        assert len(females) == 6

    def test_mutate_does_not_modify_input_and_clamps_to_at_least_one(self) -> None:
        original = [Rat(1, Sex.FEMALE), Rat(100, Sex.MALE)]
        mutated, count = mutate(
            original,
            mutate_odds=1.0,
            mutate_min=0.01,
            mutate_max=0.02,
            rng=random.Random(3),
        )
        assert count == 2
        assert original[0].weight == 1
        assert original[1].weight == 100
        assert all(r.weight >= 1 for r in mutated)
        assert all(r.mutations == 1 for r in mutated)


class TestSimulationAndSweeps:
    def test_deterministic_with_seed(self) -> None:
        cfg = BreedingConfig(goal=5_000, generation_limit=300, seed=12345)
        r1 = run_simulation(cfg)
        r2 = run_simulation(cfg)
        assert r1.generations == r2.generations
        assert r1.final_mean_weight == r2.final_mean_weight
        assert r1.history == r2.history

    def test_default_simulation_reaches_50kg_goal(self) -> None:
        cfg = BreedingConfig(seed=42)
        result = run_simulation(cfg)
        assert result.goal_reached is True
        assert result.final_fitness >= 1.0
        assert result.final_mean_weight >= cfg.goal
        assert result.generations <= cfg.generation_limit
        assert len(result.history) == result.generations + 1

    def test_classic_split_model_reaches_goal(self) -> None:
        cfg = BreedingConfig(
            goal=10_000,
            population_model=PopulationModel.CLASSIC_SPLIT,
            seed=99,
        )
        result = run_simulation(cfg)
        assert result.goal_reached is True
        assert result.final_mean_weight >= 10_000

    def test_no_retain_parents_runs_cleanly(self) -> None:
        cfg = BreedingConfig(
            goal=5_000,
            retain_parents=False,
            mutate_odds=0.05,
            seed=7,
        )
        result = run_simulation(cfg)
        assert result.goal_reached is True

    def test_generation_limit_enforced(self) -> None:
        cfg = BreedingConfig(goal=10_000_000, generation_limit=5, seed=1)
        result = run_simulation(cfg)
        assert result.goal_reached is False
        assert result.generations == 5

    def test_monte_carlo_and_parameter_sweep(self) -> None:
        base = BreedingConfig(goal=3_000, generation_limit=200, seed=10)
        summary = run_monte_carlo(base, trials=5, label="test")
        assert summary.trials == 5
        assert summary.success_rate == 1.0
        assert summary.min_generations <= summary.mean_generations <= summary.max_generations

        sweeps = parameter_sweep(base, "mutate_odds", [0.01, 0.05], trials=4)
        assert len(sweeps) == 2
        assert sweeps[0].label == "mutate_odds=0.01"
        assert sweeps[1].label == "mutate_odds=0.05"

        with pytest.raises(ValueError):
            parameter_sweep(base, "nonexistent_param", [1, 2], trials=2)

    def test_estimate_generations_bounds(self) -> None:
        lo, hi = estimate_generations_bounds(BreedingConfig(goal=50_000))
        assert 0 < lo < hi
        lo_inf, _ = estimate_generations_bounds(BreedingConfig(mutate_min=0.5, mutate_max=1.0))
        assert math.isinf(lo_inf)
