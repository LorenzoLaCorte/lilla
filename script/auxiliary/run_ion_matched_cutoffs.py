"""Compare two acceptance schedules on a fixed balanced tree at 10% excitation."""

from script.paper import RUNS
from script.auxiliary.run_ion_joint_postselection import POINT
from script.paper.postselection.measured import ALL, evaluate_schedule
from src.scripts.run_interplay import write_csv


def main():
    output = RUNS / "ion-matched-cutoffs"
    tree = ("s0", "s2", "s1")
    rows = []
    for accepted in (ALL, "phi_pair"):
        job = (POINT, (accepted,) * 3, [tree], (*range(3, 12), None), output, 2**18)
        rows.extend(evaluate_schedule(job))
    write_csv(output / "matched.csv", rows)


if __name__ == "__main__":
    main()
