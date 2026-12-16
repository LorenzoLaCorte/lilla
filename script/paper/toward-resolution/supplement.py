"""Archive original proposal order and export per-setting optimization results."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

from script.paper import RUNS
from src.optimization.gp_asymmetric_x_state import stable_id
from src.scripts.run_interplay import write_csv
from .replay import verified_rows

METRICS = {"metropolitan": "key_rate_bps", "ion-calibrated": "negativity_per_second"}
ARCHIVE = Path(__file__).with_name("proposals.csv.gz")


def key(row):
    return (row["fidelity_in"], int(row["speed"]), float(row["memory_multiplier"]),
            tuple(json.loads(row["protocol"])), row["cutoff_bins"])


def grid(name, root=None):
    rows = {}
    for file in ("memory/sweep.csv", "sweep.csv"):
        if root is None:
            panel = verified_rows(name, file)
        else:
            with (root / name / file).open(newline="") as stream:
                panel = list(csv.DictReader(stream))
        for row in panel:
            k = key(row)
            if k in rows and any(rows[k][f] != row[f] for f in ("status", METRICS[name], "horizon")):
                raise ValueError(f"Inconsistent shared setting {k}")
            rows[k] = row
    return rows


def archive(roots):
    """One-time extraction from original GP checkpoints, independent of retries."""
    proposals = []
    for name, root in zip(METRICS, roots):
        points = defaultdict(dict)
        for k, row in grid(name).items():
            points[k[:3]][k[3:]] = row
        for (f, speed, memory), candidates in points.items():
            label = f"F{f}-x{speed}"
            if memory != 1:
                label += f"-memory{memory}"
            if name == "ion-calibrated":
                label += "-0.005s"
            folder = root / (label + "-storageTrue")
            settings = json.loads((folder / "settings.json").read_text())
            history = json.loads((folder / "gp_history.json").read_text())
            if len(history) != 300:
                raise ValueError(folder)
            ids = {stable_id([settings["fingerprint"], tree, None if c == "none" else int(c)]): row
                   for (tree, c), row in candidates.items()}
            for index, step in enumerate(history, 1):
                finite, baseline = (ids[step[task]] for task in ("finite_task", "baseline_task"))
                if (finite["protocol"] != baseline["protocol"] or baseline["cutoff_bins"] != "none"
                        or finite["cutoff_bins"] == "none" or step.get("kind", "proposal") != "proposal"):
                    raise ValueError((folder, index))
                value = step["objective"]
                if value is not None and -value != float(finite[METRICS[name]]):
                    raise ValueError((folder, index, "objective mismatch"))
                proposals.append(dict(study=name, fidelity_in=f, speed=speed, memory_multiplier=memory,
                                      seed=settings["seed"], proposal=index, point=json.dumps(step["point"]),
                                      protocol=finite["protocol"], cutoff_bins=finite["cutoff_bins"],
                                      observed_rate=None if value is None else -value))
    with gzip.open(ARCHIVE, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=proposals[0])
        writer.writeheader()
        writer.writerows(proposals)


def export(root):
    with gzip.open(ARCHIVE, "rt", newline="") as stream:
        proposals = list(csv.DictReader(stream))
    for name, metric in METRICS.items():
        original, current = grid(name), grid(name, root)
        if original.keys() != current.keys():
            raise ValueError(f"Incomplete grid for {name}")
        traces = defaultdict(list)
        for step in proposals:
            if step["study"] != name:
                continue
            k = key(step)
            trace = traces[k[:3]]
            if int(step["proposal"]) != len(trace) + 1:
                raise ValueError("Invalid proposal order")
            row = current[k]
            entry = dict(step, metric=metric, alpha=row.get("alpha", ""), p_gen=row["p_gen"],
                         bin_ms=row["bin_ms"], cutoff_ms=row["cutoff_ms"])
            for prefix, task in (("finite", k), ("unrestricted", (*k[:-1], "none"))):
                candidate = current[task]
                for field in ("rate_upper", "witness_lower", "witness_tree", "witness_cutoff_bins"):
                    entry[prefix + "_" + field] = candidate.get(field, "")
                entry[prefix + "_original_status"] = original[task]["status"]
                entry[prefix + "_original_rate"] = original[task][metric]
                for field in ("status", "horizon", "coverage", "mean_seconds", "fidelity", metric):
                    entry[prefix + "_" + field] = candidate[field]
            for field in ("observed_rate", "finite_" + metric):
                best = "best_so_far_" + field
                values = [entry[field], trace[-1][best] if trace else ""]
                entry[best] = max((float(v) for v in values if v != ""), default="")
            trace.append(entry)
        if set(traces) != {k[:3] for k in original} or any(len(t) != 300 for t in traces.values()):
            raise ValueError(f"Incomplete histories for {name}")
        dest = root / name / "supplement"
        dest.mkdir(exist_ok=True)
        summaries = []
        for (f, speed, memory), trace in traces.items():
            filename = f"F{f}-speed{speed}-memory{memory:g}.csv"
            write_csv(dest / filename, trace)
            last = trace[-1]
            summaries.append(dict(file=filename, fidelity_in=f, alpha=last["alpha"], speed=speed,
                                  memory_multiplier=memory, metric=metric, proposals=len(trace),
                                  distinct_finite=len({key(t) for t in trace}),
                                  original_observations=sum(t["observed_rate"] != "" for t in trace),
                                  excluded_proposals=sum(t["finite_status"] == "excluded" for t in trace),
                                  resolved_proposals=sum(t["finite_status"] == "complete" for t in trace),
                                  original_best=last["best_so_far_observed_rate"],
                                  rescored_best=last["best_so_far_finite_" + metric]))
        write_csv(dest / "index.csv", summaries)
        print(name, len(traces), "settings,", sum(map(len, traces.values())), "proposals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-from", type=Path, nargs=2, metavar=("METRO", "ION"))
    parser.add_argument("--coverage", choices=("0.99", "0.999"), default="0.99")
    args = parser.parse_args()
    if args.archive_from:
        archive(args.archive_from)
    root = RUNS / "toward-resolution"
    export(root / "coverage-99" if args.coverage == "0.99" else root)
