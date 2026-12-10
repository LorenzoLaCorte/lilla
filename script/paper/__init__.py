"""Reproduction scripts for the Lilla manuscript."""

from pathlib import Path

REFERENCE = Path(__file__).resolve().parent / "reference"
RUNS = REFERENCE.parents[2] / "results" / "paper"
FIGURES = RUNS / "figures"
