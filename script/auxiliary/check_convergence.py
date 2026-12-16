"""Audit existing evaluation JSON files without running the simulator."""
import argparse
from collections import Counter
import json
from pathlib import Path

from src.optimization.gp_asymmetric_x_state import NumericalPolicy, metrics_converged


def audit(root):
    counts = Counter()
    minimum = 1.
    maximum = 0
    policies = {}
    for path in root.rglob("evaluations/*.json"):
        record = json.loads(path.read_text())
        status = record["status"]
        if status == "complete":
            settings = path.parent.parent / "settings.json"
            if settings not in policies:
                config = json.loads(settings.read_text())
                coverage = config["numerical_policy"]["coverage"]
                if coverage not in (.99, .999):
                    raise ValueError(f"Unexpected coverage policy in {settings}")
                policies[settings] = NumericalPolicy(coverage=coverage)
            policy = policies[settings]
            previous, current = record["attempts"][-2:]
            pair = previous["metrics"], current["metrics"]
            if (not metrics_converged(*pair, policy)
                    or any(m.get("omitted_elementary_mass", 0) > 1e-18 for m in pair)
                    or current["horizon"] != 2 * previous["horizon"]):
                raise ValueError(f"Failed stability check in {path}")
            minimum = min(minimum, *(m["coverage"] for m in pair))
            maximum = max(maximum, current["horizon"])
        counts[status] += 1
    if not counts:
        raise ValueError(f"No evaluation files under {root}")
    print(root, dict(counts), "minimum accepted coverage", minimum,
          "maximum accepted horizon", maximum, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    for directory in parser.parse_args().directories:
        audit(directory)
