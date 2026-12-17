"""Small helper for the per-experiment verify scripts."""
import math
import sys


class Report:
    def __init__(self, title):
        self.title, self.failed = title, 0
        print(title)

    def check(self, name, condition, detail=""):
        self.failed += not condition
        print(f"  [{'ok' if condition else 'FAIL'}] {name}{f'  ({detail})' if detail else ''}")

    def close(self, name, value, expected, *, rel=5e-4, abs_tol=0.0):
        """Compare a recomputed or archived value with the number quoted in the manuscript."""
        self.check(name, math.isclose(value, expected, rel_tol=rel, abs_tol=abs_tol), f"{value:.6g} vs {expected:g}")

    def finish(self):
        print(f"{self.title}: {'all checks passed' if not self.failed else f'{self.failed} check(s) FAILED'}")
        sys.exit(bool(self.failed))
