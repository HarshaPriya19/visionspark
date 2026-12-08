"""Reproduce the walkthrough on the supplied study-hour and quiz-mark inputs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from study_stats import run_walkthrough

if __name__ == "__main__":
    run_walkthrough()
