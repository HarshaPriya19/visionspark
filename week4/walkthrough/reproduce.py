"""Reproduce the walkthrough on the supplied 12-row pass/fail table."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tree_eval import run_walkthrough

if __name__ == "__main__":
    run_walkthrough()
