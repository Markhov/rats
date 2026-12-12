"""Brute-force lock cracker CLI wrapper.

Fixes the original script's missing early-exit bug and module-level side effects
by delegating to `rats.crackers.crack_brute_force`.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from rats.cli import main as _cli_main  # noqa: E402
from rats.crackers import DEFAULT_BRUTE_FORCE_COMBO, crack_brute_force  # noqa: E402

__all__ = ["DEFAULT_BRUTE_FORCE_COMBO", "crack_brute_force", "main"]


def main(argv: list[str] | None = None) -> int:
    """Run the brute-force lock cracker via the unified CLI."""
    args = sys.argv[1:] if argv is None else argv
    has_combo = any(a == "--combo" or a.startswith("--combo=") for a in args)
    has_algo = any(a in ("-a", "--algorithm") or a.startswith("--algorithm=") for a in args)

    forwarded: list[str] = ["crack"]
    if not has_algo:
        forwarded.extend(["--algorithm", "brute-force"])
    if not has_combo:
        forwarded.extend(["--combo", DEFAULT_BRUTE_FORCE_COMBO])
    forwarded.extend(args)
    return _cli_main(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
