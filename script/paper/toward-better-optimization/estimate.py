"""Estimate idle sws02 time from work done by the four local pilot searches."""
import argparse
import csv
import heapq
import json
import math
from pathlib import Path

from .run import DEFAULT, NAMES, grid

# Median seconds per internal operation from the 24-worker sws02 resolution run.
# Each of those timings covered two horizons (16,384 then 32,768 bins).
ANCHORS = {"metropolitan": .2416, "ion-calibrated": .2997}


def cell_seconds(folder, anchor):
    records = [json.loads(f.read_text()) for f in (folder/"evaluations").glob("*.json")]
    # Approximate FFT cost by H log2 H. Reserve 2 ms per internal operation
    # per attempt for setup, and 30 s per search for GP and filesystem costs.
    def work(h):
        return h * math.log2(h)

    scale = (anchor - .004)/(work(16384) + work(32768))
    return 30 + sum((len(r["protocol"])-1) * sum(
        .002 + scale*work(a["horizon"]) for a in r["attempts"]) for r in records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, default=DEFAULT/"pilot")
    args = parser.parse_args()
    jobs = []
    for name in NAMES:
        base = args.pilot_dir/name
        with (base/"index.csv").open(newline="") as stream:
            samples = list(csv.DictReader(stream))
        if len(samples) != 2 or any(int(s["proposals"]) != 1000 for s in samples):
            parser.error("Run the full 1,000-shot pilot first")
        times = {int(s["speed"]): cell_seconds(base/s["folder"], ANCHORS[name]) for s in samples}
        total = 0
        for point in grid(name):
            # The eight fidelities at each speed share the pilot estimate.
            # Use inverse-speed interpolation for unmeasured speeds.
            weight = (1/point.speed - 1/max(times))/(1 - 1/max(times))
            seconds = weight*times[1] + (1-weight)*times[max(times)]
            total += seconds
            jobs.append((point.speed, point.memory_multiplier, point.fidelity, name, seconds))
        print(f"{name}: {total/3600:.1f} worker-hours")
    workers = [0.] * 24
    for *_, seconds in sorted(jobs):
        heapq.heapreplace(workers, workers[0] + seconds)
    print(f"Projected wall time for 24 workers: {max(workers)/3600:.2f} h")


if __name__ == "__main__":
    main()
