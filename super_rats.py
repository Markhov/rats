"""Super Rats genetic algorithm CLI wrapper.

Preserves backward compatibility with the original standalone `super_rats.py`
script while delegating to the upgraded `rats.breeding` package.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from rats.breeding import (  # noqa: E402
    BreedingConfig,
    breed,
    fitness,
    mutate,
    populate,
    run_simulation,
    select,
)
from rats.cli import main as _cli_main  # noqa: E402

# Default simulation constants (weights in grams)
GOAL = 50_000
NUM_RATS = 20
INITIAL_MIN_WT = 200
INITIAL_MAX_WT = 600
INITIAL_MODE_WT = 300
MUTATE_ODDS = 0.01
MUTATE_MIN = 0.5
MUTATE_MAX = 1.2
LITTER_SIZE = 8
LITTERS_PER_YEAR = 10
GENERATION_LIMIT = 500

__all__ = [
    "GENERATION_LIMIT",
    "GOAL",
    "INITIAL_MAX_WT",
    "INITIAL_MIN_WT",
    "INITIAL_MODE_WT",
    "LITTERS_PER_YEAR",
    "LITTER_SIZE",
    "MUTATE_MAX",
    "MUTATE_MIN",
    "MUTATE_ODDS",
    "NUM_RATS",
    "BreedingConfig",
    "breed",
    "fitness",
    "main",
    "mutate",
    "populate",
    "run_simulation",
    "select",
]


def main(argv: list[str] | None = None) -> int:
    """Run the Super Rats simulation via the unified CLI."""
    args = sys.argv[1:] if argv is None else argv
    return _cli_main(["breed", *args])


if __name__ == "__main__":
    raise SystemExit(main())
