# Lilla

Code and data for the paper *Efficient evaluation of quantum repeater chains under amplitude damping noise*.

Lilla computes the delivery-time distribution and the average delivered state of a repeater protocol built from entanglement generation, swapping, DEJMPS distillation and cutoffs. Links are real X states, so memories can have amplitude damping as well as Pauli noise. Nodes and links can differ, and classical signalling delays are included. The evaluator builds on the algorithm of [Li, Coopmans and Elkouss](https://doi.org/10.1109/TQE.2021.3099003) and the protocol search on [La Corte et al.](https://doi.org/10.1109/QCNC64685.2025.00029)

## Install

Python 3.10 is required.

```sh
python3.10 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the paper

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md). It lists, for each figure and table, the command that reruns the calculation, the command that redraws the figure from the saved data, and the command that checks the saved data against the numbers in the paper.

To check everything at once (about a minute):

```sh
for e in validation scalability damping heterogeneity optimization postselection; do
  python -m script.paper.$e.verify || break
done
```

## Contents

| Path | Contents |
| --- | --- |
| `src/core/` | Evaluator, state representations and the retry solver |
| `src/optimization/` | Bayesian search over swap order, distillation placement and cutoff |
| `script/paper/` | One folder per experiment in the paper |
| `data/paper/` | Saved results for each experiment |
| `docs/gp_x_state.md` | How to run the search on other chains |
| `tutorial.ipynb` | Introduction to the evaluator |

Run the tests with `python -m pytest src/tests`.

## License

Apache License 2.0. See [LICENSE](LICENSE).
