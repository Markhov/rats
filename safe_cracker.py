"""Safe cracker CLI wrapper (hill climbing & evolutionary solvers).

Preserves backward compatibility with the original standalone `safe_cracker.py`
script while delegating to the upgraded `rats.crackers` package.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from rats.cli import main as _cli_main  # noqa: E402
from rats.crackers import (  # noqa: E402
    DEFAULT_SAFE_COMBO,
    crack_hill_climbing,
    fitness,
)

__all__ = ["DEFAULT_SAFE_COMBO", "crack_hill_climbing", "fitness", "main"]


def main(argv: list[str] | None = None) -> int:
    """Run the safe cracker via the unified CLI (defaults to hill-climb)."""
    args = sys.argv[1:] if argv is None else argv
    return _cli_main(["crack", *args])


if __name__ == "__main__":
    raise SystemExit(main())
