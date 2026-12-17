"""Reproduction scripts for the Lilla manuscript, one package per experiment."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "paper"      # archived inputs for the manuscript figures and tables
RUNS = ROOT / "results" / "paper"   # fresh output, ignored by Git
FIGURES = RUNS / "figures"
