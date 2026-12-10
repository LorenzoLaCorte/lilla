"""Sweep source fidelity against generation rate or memory lifetime in repeater chains."""

import argparse
import csv
import json
import logging
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np

from src.core.pauli_adc.state import RealXState
from src.core.pauli_adc.swap_join_sequential_efficient import _link_exponential_matrices
from src.optimization.gp_asymmetric_x_state import NO_CUTOFF, ROOT, NumericalPolicy, Scenario, cutoff_grid, pooled_metrics
from src.scripts.gp_trapped_ion import ion_reference, liu_single_photon_reference
from src.scripts.gp_trapped_ion_negativity import LiuNegativityEvaluator, NegativityScenario, negativity
from src.scripts.gp_x_state import metropolitan_cases

BASELINE_CUTOFFS = (None, 48, (48, 20), 178, 543, 2584, 12295)
BASELINE_T_COH = 1_400_000
SHORT_BASELINE_T_COH = BASELINE_T_COH // 10
SHORT_BASELINE_GRID = (0.15625, 0.3125, 0.625, 1, 1.25, 10)
SHORT_BASELINE_CUTOFFS = (512, 1024, 2048, 4096, 8192, 16384, 32768)
ION_CUTOFFS_MS = (None, 135, 500, (135, 55))
BASELINE_ANCHORS = ((0.955, 1, True), (0.964, 1, True), (0.964, 1, False), (0.9165, 64, True))
SWAP = ("s0", "s2", "s1")
DISTILL_ALL = ("d0", "d1", "d2", "d3", *SWAP)
ION_DISTILL_ALL = ("d0", "d1", "s0", "d2", "d3", "s2", "s1")
METRO_REFERENCE = next(case for case in metropolitan_cases() if case.label == "metro_5km_f97_uniform")
METRO_CUTOFFS = cutoff_grid(round(0.5 / METRO_REFERENCE.scenario.p_gen),
                            round(32 / METRO_REFERENCE.scenario.p_gen), 9)
DISTILL_SIX = ("d0", "d1", "s0", "d2", "d3", "s2", "d1", "d3", "s1")
FIXED_CHECKPOINTS = {
    "baseline": "baseline-hw-interplay",
    "trapped-ion": "error-sources",
    "metropolitan": "metropolitan-interplay",
}
ANALYSIS_FOLDERS = {
    "baseline": "baseline-hw-interplay",
    "trapped-ion": "trapped-ion-interplay",
    "metropolitan": "metropolitan-skr/interplay",
}
DEFAULT_OBJECTIVES = {"baseline": "skr", "trapped-ion": "negativity", "metropolitan": "skr"}


@dataclass(frozen=True)
class SlotScenario(Scenario):
    bin_seconds: float = 1.0

    def parameters(self):
        # Both slot-based presets charge one slot per elementary span.
        return dict(super().parameters(), bin_seconds=self.bin_seconds, span_signal_seconds=self.bin_seconds,
                    swap_bell_fidelity=1.0)


class LiuSinglePhotonEvaluator(LiuNegativityEvaluator):
    def _input_distribution(self, spans, protocol, cutoff, horizon):
        """Rebase a homogeneous subchain while retaining its full elementary states."""
        params = dict(self.parameters, protocol=protocol, mt_cut=cutoff, t_trunc=horizon)
        for key in ("p_gen", "real_x_coordinates"):
            params[key] = params[key][:spans]
        for key in ("amplitude_damping_rate", "pauli_mode_decay_rates"):
            params[key] = params[key][:spans + 1]
        return self.simulator.asymmetric_heterogeneous_protocol(params, spans)


class KeyRateEvaluator(LiuNegativityEvaluator):
    # The terminal renewal evaluator reports SKR in this field for either
    # hardware. Retain its separate negativity rate when optimizing SKR.
    score_field = "key_rate_bps"

    def evaluate_metrics(self, params):
        metrics = super().evaluate_metrics(params)
        if metrics["mean_time"] is not None:
            metrics["negativity_per_second"] = (
                metrics["negativity"] / (metrics["mean_time"] * params["bin_seconds"])
            )
        return metrics


@dataclass(frozen=True)
class Point:
    fidelity: float
    speed: int
    storage: bool = True
    bin_ms: int = 5
    memory_multiplier: float = 1.0


@dataclass(frozen=True)
class Study:
    hardware: str
    checkpoints: Path
    search: str = "fixed"
    objective: str = "both"
    shots: int = 100
    max_dists: int = 1
    max_horizon: int | None = None
    axis: str = "rate"
    short_baseline_memory: bool = False
    liu_single_photon: bool = False

    @property
    def baseline_t_coh(self):
        return SHORT_BASELINE_T_COH if self.short_baseline_memory else BASELINE_T_COH

    @property
    def ions(self):
        return self.hardware == "trapped-ion"

    def reference(self, bin_ms=5):
        if self.ions:
            if self.liu_single_photon:
                return liu_single_photon_reference(bin_ms / 1000)
            return NegativityScenario(**vars(ion_reference(bin_ms / 1000)))
        if self.hardware == "metropolitan":
            ref = METRO_REFERENCE.scenario
            # This preset has the same damping and dephasing at every node.
            return SlotScenario(**dict(vars(ref), pauli_mode_decay_rates=ref.pauli_mode_decay_rates[0],
                                       amplitude_damping_rate=ref.amplitude_damping_rate[0]),
                                bin_seconds=METRO_REFERENCE.hardware["slot_seconds"])
        scale = 1 / self.baseline_t_coh
        return SlotScenario(pauli_mode_decay_rates=(scale, scale, scale / 2))

    def evaluator(self, point, directory, nodes=5):
        reference = self.reference(point.bin_ms)
        lifetime = point.memory_multiplier if point.storage else math.inf
        scenario = replace(reference, nodes=nodes, fidelity=point.fidelity,
                           p_gen=reference.p_gen * point.speed,
                           amplitude_damping_rate=reference.amplitude_damping_rate / lifetime,
                           pauli_mode_decay_rates=tuple(rate / lifetime for rate in reference.pauli_mode_decay_rates))
        if self.ions:
            cutoffs = tuple(round(value / point.bin_ms) for value in (135, 500))
            fixed_horizon = 2**21
            upper = round(10_000 / point.bin_ms)
        elif self.hardware == "metropolitan":
            cutoffs = METRO_CUTOFFS
            fixed_horizon = 2**20
            upper = cutoffs[-1]
        else:
            cutoffs = SHORT_BASELINE_CUTOFFS if self.short_baseline_memory else (48, 178, 543, 2584, 12295)
            fixed_horizon = 2**21 + 2**18
            upper = 34783
        bayesian = self.search == "bayesian"
        evaluator = KeyRateEvaluator if bayesian and self.objective == "skr" else LiuNegativityEvaluator
        if self.liu_single_photon:
            evaluator = LiuSinglePhotonEvaluator
        horizon = 2**18 if bayesian else fixed_horizon
        return evaluator(
            scenario, NumericalPolicy(), directory, cutoffs=cutoffs,
            max_horizon=self.max_horizon or horizon, max_dists=self.max_dists if bayesian else 1,
            free_cutoff_bounds=(1, upper) if bayesian else None,
        )

    def fixed_cutoffs(self, point):
        if self.hardware == "metropolitan":
            return (None, *METRO_CUTOFFS)
        if not self.ions:
            return BASELINE_CUTOFFS

        def bins(duration):
            return round(duration / point.bin_ms)

        return tuple(tuple(map(bins, value)) if isinstance(value, tuple)
                     else None if value is None else bins(value) for value in ION_CUTOFFS_MS)


def cutoff_label(cutoff, scale=1):
    if cutoff is None:
        return "none"
    values = cutoff if isinstance(cutoff, (tuple, list)) else (cutoff,)
    return "/".join(f"{value * scale:g}" for value in values)


def describe_point(study, point):
    reference = study.reference(point.bin_ms)
    result = dict(hardware=study.hardware, sweep_axis=study.axis, fidelity_in=point.fidelity,
                  speed=point.speed, memory_multiplier=point.memory_multiplier, storage=point.storage,
                  p_gen=reference.p_gen * point.speed)
    if study.liu_single_photon:
        result["alpha"] = round(1 - point.fidelity, 12)
    if study.hardware != "baseline":
        result["bin_ms"] = reference.bin_seconds * 1000
    else:
        result["reference_t_coh_bins"] = study.baseline_t_coh
    return result


def summarize_record(study, point, record, schedule):
    cutoff = record["cutoff"]
    metrics = record.get("metrics", {})
    row = dict(
        **describe_point(study, point), schedule=schedule, protocol=json.dumps(record["protocol"]),
        cutoff_bins=cutoff_label(cutoff), status=record["status"], horizon=record.get("horizon"),
        error=record.get("error"), coverage=metrics.get("coverage"),
    )
    if "bin_ms" in row:
        row["cutoff_ms"] = cutoff_label(cutoff, row["bin_ms"])
    if record["status"] == "complete":
        row.update({key: metrics[key] for key in ("fidelity", "secret_fraction", "negativity")})
        mean = metrics["mean_time"]
        if "bin_ms" in row:
            row.update(mean_seconds=mean * row["bin_ms"] / 1000, key_rate_bps=metrics["key_rate_bps"],
                       negativity_per_second=metrics["negativity_per_second"])
        else:
            row.update(mean_bins=mean, key_bits_per_bin=metrics["key_rate"],
                       negativity_per_bin=metrics["negativity_per_second"])
    return row


def fixed_rows(study, point, run, schedules):
    rows = []
    for cutoff in study.fixed_cutoffs(point):
        for name, protocol in schedules:
            rows.append(summarize_record(study, point, run.evaluate(protocol, cutoff), name))
        # The baseline mixed policy reuses the preceding 48-bin inner cutoff.
        if cutoff != 48 or study.ions:
            run.input_distribution.cache_clear()
    return rows


def optimized_rows(study, point, run):
    run.run_gp(study.shots)
    sampled = dict.fromkeys(
        step[key] for step in run.history for key in ("finite_task", "baseline_task")
    )
    # Compare the search against the same predeclared schedules at every point.
    # Only uniform cutoffs belong to the Bayesian search space.
    protocols = (SWAP, ("d1", *SWAP), DISTILL_ALL) if study.max_dists else (SWAP,)
    if (study.hardware == "metropolitan" or study.short_baseline_memory) and study.max_dists:
        protocols += (DISTILL_SIX,)
    references = {}
    for cutoff in (None, *run.cutoffs):
        for protocol in protocols:
            record = run.evaluate(protocol, cutoff)
            references[record["task_id"]] = None
    rows = []
    for task_id in sampled | references:
        record = run.records[task_id]
        schedule = "distill_search" if any(step.startswith("d") for step in record["protocol"]) else "swap"
        row = summarize_record(study, point, record, schedule)
        row["candidate_source"] = "bayesian"
        if task_id in references:
            row["candidate_source"] = "both" if task_id in sampled else "reference"
        rows.append(row)
    summary = run.summarize("gp", study.shots)
    return rows, summary["completed_gp_proposals"]


def sweep(job):
    study, point = job
    logging.getLogger().setLevel(logging.ERROR)
    label = f"F{point.fidelity}-x{point.speed}"
    if point.memory_multiplier != 1:
        label += f"-memory{point.memory_multiplier}"
    if study.ions:
        label += f"-{point.bin_ms / 1000:g}s"
    run = study.evaluator(point, study.checkpoints / f"{label}-storage{point.storage}")
    if study.search == "bayesian":
        rows, proposals = optimized_rows(study, point, run)
        for row in rows:
            row.update(search_objective=study.objective, gp_proposals=proposals)
    else:
        protocol = ("d1", *SWAP) if study.ions else DISTILL_ALL
        name = "distill" if study.ions else "distill_all"
        rows = fixed_rows(study, point, run, (("swap", SWAP), (name, protocol)))
        proposals = 0
    run.input_distribution.cache_clear()
    complete = sum(row["status"] == "complete" for row in rows)
    print(f"{study.hardware} {label} storage={point.storage}: {complete}/{len(rows)} converged"
          + (f" after {proposals} BO proposals" if proposals else ""), flush=True)
    return rows


def input_at_gate(run, cutoff):
    """Pool one input over attempts reaching an elementary DEJMPS gate."""
    p = run.parameters["p_gen"][0]
    source = run.simulator._real_x_generation_state(run.parameters, index=0).coordinates
    rates = run.parameters["pauli_mode_decay_rates"]
    damping = run.parameters["amplitude_damping_rate"]
    dt = run.parameters["bin_seconds"]
    communication = math.ceil(run.parameters["span_signal_seconds"] / dt)

    def positive_lags(log_ratio):
        ratio = math.exp(log_ratio)
        numerator = 1.0 if cutoff is None else -math.expm1(cutoff * log_ratio)
        return ratio * numerator / -math.expm1(log_ratio)

    # Either pair can arrive early. A labeled input waits the gap in one ordering.
    log_q = math.log1p(-p)
    mass = 1 + 2 * positive_lags(log_q)
    pooled = sum(
        math.exp(-rate * communication)
        * (1 + positive_lags(log_q) + positive_lags(log_q - rate))
        * (matrix @ source) / mass
        for rate, matrix in _link_exponential_matrices(rates, damping, (0, 1))
    )
    return source, pooled


def stage_trace(study):
    rows = []
    cases = ((.9165, 1), (.9165, 16), (.85, 64), (.97, 64)) if study.ions else (
        (.964, 1), (.964, 16), (.85, 64), (.97, 64),
    )
    if study.liu_single_photon:
        cases = ((study.reference().fidelity, 1),)
    cutoffs = (None, 27) if study.ions else (None, 48, 543)
    distilled_inputs = ("d1", "s0") if study.ions else ("d0", "d1", "s0")
    for fidelity, speed in cases:
        point = Point(fidelity, speed)
        runs = {
            nodes: study.evaluator(point, study.checkpoints / "trace"
                                    / f"F{fidelity}-x{speed}-n{nodes}", nodes=nodes)
            for nodes in (2, 3)
        }
        for cutoff in cutoffs:
            source, before = input_at_gate(runs[2], cutoff)
            for stage, state in (("fresh pair", source), ("DEJMPS input", before)):
                metrics = pooled_metrics(state, 1, 1)
                rows.append(dict(
                    **describe_point(study, point), stage=stage, status="analytic",
                    cutoff_bins=cutoff_label(cutoff), cutoff_ms=cutoff_label(cutoff, point.bin_ms)
                    if study.ions else None, negativity=negativity(state),
                    fidelity=metrics["fidelity"], secret_fraction=metrics["secret_fraction"],
                ))
            for stage, nodes, protocol in (
                ("DEJMPS output", 2, ("d0",)),
                ("next swap with DEJMPS", 3, distilled_inputs),
                ("next swap without DEJMPS", 3, ("s0",)),
            ):
                rows.append(dict(stage=stage, **summarize_record(
                    study, point, runs[nodes].evaluate(protocol, cutoff), stage,
                )))
        for run in runs.values():
            run.input_distribution.cache_clear()
    return rows


def ion_placement_controls(study, fidelities):
    rows = []
    points = [Point(f, speed) for f, speed in product(fidelities, (64, 256))]
    points.append(Point(.85, 256, bin_ms=1))
    for point in points:
        label = f"F{point.fidelity}-x{point.speed}-{point.bin_ms / 1000:g}s"
        run = study.evaluator(point, study.checkpoints / "placement" / label)
        rows.extend(fixed_rows(study, point, run, (("distill_all", ION_DISTILL_ALL),)))
    return rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def metric_specs(study):
    specs = {
        "skr": ("key_rate_bps", "BB84 secret key rate (bits/s)") if study.hardware != "baseline"
        else ("key_bits_per_bin", "BB84 secret key rate (bits/bin)"),
        "negativity": ("negativity_per_second", "Pooled negativity rate (1/s)") if study.hardware != "baseline"
        else ("negativity_per_bin", "Pooled negativity rate (1/bin)"),
    }
    objectives = ("skr", "negativity") if study.objective == "both" else (study.objective,)
    return [(objective, *specs[objective]) for objective in objectives]


def read_sweep(path, study):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        if row.get("sweep_axis", "rate") != study.axis or row.get("hardware", study.hardware) != study.hardware:
            raise ValueError("saved sweep axis or hardware differs from the requested figure")
        if study.hardware == "baseline" and int(row.get("reference_t_coh_bins") or BASELINE_T_COH) != study.baseline_t_coh:
            raise ValueError("saved sweep uses a different baseline coherence time")
        row["fidelity_in"] = float(row["fidelity_in"])
        row["speed"] = int(row["speed"])
        row["memory_multiplier"] = float(row["memory_multiplier"]) if study.axis == "memory" else 1.0
        row["storage"] = row["storage"] == "True"
        if study.ions:
            row["bin_ms"] = float(row["bin_ms"])
            # The old ion CSV stored only cutoff_ms. Plotting needs only to
            # distinguish the finite policies from the no-cutoff policy.
            if "cutoff_bins" not in row:
                row["cutoff_bins"] = row["cutoff_ms"]
        if row["status"] == "complete":
            for _, metric, _ in metric_specs(study):
                row[metric] = float(row[metric])
    return rows


def grid_cells(study, rows):
    cells = {}
    for row in rows:
        if row["storage"] and (not study.ions or row["bin_ms"] == 5):
            multiplier = row["memory_multiplier"] if study.axis == "memory" else row["speed"]
            cells.setdefault((row["fidelity_in"], multiplier), []).append(row)
    return cells


def select_winner(rows, metric, prefer_no_cutoff):
    converged = [row for row in rows if row["status"] == "complete"]
    best = max(
        converged,
        key=lambda row: (row[metric], row["cutoff_bins"] == "none", row["schedule"] == "swap"),
        default=None,
    )
    if prefer_no_cutoff and best and best[metric] > 0:
        # Retain the fixed plots' 0.5% tolerance for ranking cutoff gains.
        return next((row for row in converged if row["cutoff_bins"] == "none"
                     and row[metric] >= best[metric] * .995), best)
    return best


def write_winners(path, study, rows):
    winners = []
    for cell in grid_cells(study, rows).values():
        for objective, metric, _ in metric_specs(study):
            winner = select_winner(cell, metric, study.search == "fixed")
            scores = winner if winner else dict(
                {key: cell[0][key] for key in ("hardware", "sweep_axis", "fidelity_in", "speed", "memory_multiplier")},
                status="unresolved")
            winners.append(dict(objective=objective, candidates=len(cell),
                                converged=sum(row["status"] == "complete" for row in cell),
                                **scores))
    write_csv(path, winners)


def plot_sweep(path, study, rows, rate_rows=None):
    import matplotlib as mpl
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch, Rectangle

    datasets = [(study, grid_cells(study, rows))]
    if rate_rows is not None:
        rate = replace(study, axis="rate")
        datasets.append((rate, grid_cells(rate, rate_rows)))
    if any(not cells for _, cells in datasets):
        raise ValueError("no main-grid rows in the saved sweep")
    metrics = metric_specs(study)
    hatches = ("..", "", chr(92) * 2, "//", "xx")
    labels = ("Zero score", "Swaps", "Swaps + cutoff", "DEJMPS", "DEJMPS + cutoff")
    ink = "#263741"
    palette = LinearSegmentedColormap.from_list(
        "rates", mpl.colormaps["YlGnBu"](np.linspace(.14, .65, 200)))
    fidelities = sorted({f for _, cells in datasets for f, _ in cells})
    cols = len(datasets)
    with mpl.rc_context({"font.size": 8, "pdf.fonttype": 42, "hatch.linewidth": .45}):
        figure = Figure(figsize=(max(4.8, 3 * cols), len(metrics) * (1.6 + .28 * len(fidelities))),
                        layout="constrained")
        grid = figure.add_gridspec(2 * len(metrics) + 1, cols,
                                   height_ratios=[14, 1] * len(metrics) + [2.6])
        missing = False
        for i, (_, metric, title) in enumerate(metrics):
            panels = []
            for panel_study, cells in datasets:
                panels.append({point: select_winner(cell, metric, panel_study.search == "fixed")
                               for point, cell in cells.items()})
            positive = [row[metric] for panel in panels for row in panel.values()
                        if row and row[metric] > 0]
            low = math.floor(math.log10(min(positive))) if positive else 0
            high = max(low + 1, math.ceil(math.log10(max(positive)))) if positive else 1
            norm = LogNorm(10.0**low, 10.0**high)
            for j, ((panel_study, cells), panel) in enumerate(zip(datasets, panels)):
                axis = figure.add_subplot(grid[2*i, j])
                multiples = sorted({v for _, v in cells})
                for y, f in enumerate(fidelities):
                    for x, v in enumerate(multiples):
                        row = panel.get((f, v))
                        regime = count = 0
                        color = "#f3f3f3"
                        if row is None:
                            color = "#c7cbd1"
                            missing = True
                        elif row[metric] > 0:
                            if row.get("protocol"):
                                count = sum(op.startswith("d") for op in json.loads(row["protocol"]))
                            else:
                                count = {"swap": 0, "distill": 1, "distill_all": 4}[row["schedule"]]
                            regime = 1 + 2 * bool(count) + (row["cutoff_bins"] != "none")
                            color = palette(norm(row[metric]))
                        axis.add_patch(Rectangle((x-.5, y-.5), 1, 1, facecolor=color,
                                                 edgecolor=ink, lw=.3, hatch=hatches[regime] if row else ""))
                        if count:
                            axis.text(x, y, str(count), ha="center", va="center",
                                      bbox=dict(boxstyle="round,pad=.07", fc="white", ec="none", alpha=.9))
                memory = panel_study.axis == "memory"
                heading = "Fixed generation probability" if memory else "Fixed memory lifetimes"
                if panel_study.short_baseline_memory:
                    heading = "QCNC C · reference coherence time 140,000 bins"
                letter = chr(97 + i*cols + j) + "   " if len(metrics)*cols > 1 else ""
                axis.set_title(letter + heading, fontsize=9, loc="left")
                axis.set(xlim=(-.5, len(multiples)-.5), ylim=(-.5, len(fidelities)-.5),
                         xticks=range(len(multiples)), xticklabels=[f"{v:g}×" for v in multiples],
                         yticks=range(len(fidelities)), yticklabels=[f"{f:g}" for f in fidelities] if j == 0 else [],
                         xlabel=("Memory lifetime" if memory else "Generation probability") + " multiplier")
                if j == 0:
                    axis.set_ylabel("Elementary Bell fidelity")
            if positive:
                figure.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=palette),
                                cax=figure.add_subplot(grid[2*i+1, :]), orientation="horizontal", label=title)
            else:
                figure.text(.5, 1-(i+.5)/len(metrics), title, ha="center", va="bottom")
        handles = [Patch(facecolor="#b8e2d6" if i else "#f3f3f3", edgecolor=ink, hatch=h,
                         label=label) for i, (h, label) in enumerate(zip(hatches, labels))]
        if missing:
            handles.append(Patch(facecolor="#c7cbd1", label="No converged score"))
        legend = figure.add_subplot(grid[-1, :])
        legend.axis("off")
        legend.legend(handles=handles, loc="center", ncols=len(handles) if cols == 2 else 3,
                      frameon=False, fontsize=7, columnspacing=1)
        figure.savefig(path)


def run_study(study, output, fidelities, multipliers, workers, main_grid_only, *, plot_results=True):
    points = [Point(f, 1, memory_multiplier=float(value)) if study.axis == "memory" else Point(f, value)
              for value, f in product(multipliers, fidelities)]
    anchors = []
    include_controls = study.search == "fixed" and not main_grid_only
    historical_controls = include_controls and study.axis == "rate" and study.hardware != "metropolitan"
    if include_controls:
        control_fidelities = (.85, .9165, .97, .999) if historical_controls and study.ions else fidelities
        points += [Point(f, 1, storage=False) for f in control_fidelities]
    if historical_controls:
        if study.ions:
            points += [Point(f, speed, bin_ms=1)
                       for f, speed in ((.9165, 16), (.85, 256), (.999, 256))]
        else:
            anchors = [Point(f, speed, storage) for f, speed, storage in BASELINE_ANCHORS]
    # Keep the off-grid anchor export and the sweep independent while running
    # each checkpoint directory at most once, even on custom grids.
    jobs = dict.fromkeys(points + anchors)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = dict(zip(jobs, pool.map(sweep, ((study, point) for point in jobs))))
    rows = [row for point in points for row in results[point]]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "sweep.csv", rows)
    write_winners(output / "winners.csv", study, rows)
    if plot_results:
        plot_sweep(output / "matched-sweep.pdf", study, rows)
    if historical_controls:
        if anchors:
            write_csv(output / "anchor-cases.csv", [row for point in anchors for row in results[point]])
        write_csv(output / "stage-trace.csv", stage_trace(study))
        placements = ion_placement_controls(study, fidelities) if study.ions else [
            row for row in rows if row["storage"] and row["speed"] in (64, 256)
            and row["schedule"] == "distill_all"
        ]
        if placements:
            write_csv(output / "placement-controls.csv", placements)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", required=True, choices=(*ANALYSIS_FOLDERS, "both", "all"),
                        help="'both' runs baseline and trapped-ion; 'all' also includes metropolitan")
    parser.add_argument("--sweep-axis", choices=("rate", "memory"), default="rate",
                        help="vary generation rate or jointly scale memory lifetimes at reference generation")
    parser.add_argument("--memory-multipliers", type=float, nargs="+",
                        help="positive lifetime factors for --sweep-axis memory (default: 1 4 16 64 256)")
    parser.add_argument("--short-baseline-memory", action="store_true",
                        help="use the revised QCNC C coherence time of 140,000 bins and a crossover-focused grid")
    parser.add_argument("--search", choices=("fixed", "bayesian"), default="fixed",
                        help="compare the fixed protocols or jointly optimize the protocol and cutoff")
    parser.add_argument("--objective", choices=("skr", "negativity", "both"),
                        help="default: SKR for baseline and metropolitan, negativity for trapped-ion")
    parser.add_argument("--gp-shots", type=int, default=100,
                        help="total Bayesian proposals per point, including saved proposals")
    parser.add_argument("--max-dists", type=int, default=1,
                        help="maximum DEJMPS rounds per tree vertex in Bayesian search")
    parser.add_argument("--max-horizon", type=int,
                        help="input horizon cap in bins (Bayesian default: 262144)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--output-dir", type=Path,
                        help="output root (multiple hardware runs add hardware names; memory runs add memory/)")
    parser.add_argument("--fidelity-step", type=float, choices=(0.01, 0.02),
                        help="uniform fidelity grid on 0.85 through 0.99 (default: 0.02)")
    parser.add_argument("--fidelities", type=float, nargs="+", help="explicit fidelity grid")
    parser.add_argument("--dense-rates", action="store_true",
                        help="use 1×, 2×, 4×, …, 256× instead of 1×, 4×, …, 256×")
    parser.add_argument("--speeds", type=int, nargs="+", help="explicit generation multipliers")
    parser.add_argument("--main-grid-only", action="store_true",
                        help="skip the optional controls in fixed mode")
    parser.add_argument("--plots-only", action="store_true",
                        help="redraw the figure from sweep.csv without simulations")
    parser.add_argument("--paired-plots", action="store_true",
                        help="plot the saved memory and rate grids together on a common scale")
    args = parser.parse_args(argv)

    if min(args.gp_shots, args.workers) < 1 or args.max_dists < 0:
        parser.error("workers and gp-shots must be positive and max-dists nonnegative")
    if args.max_horizon is not None and not 2 <= args.max_horizon < NO_CUTOFF:
        parser.error("max-horizon must be at least 2 and smaller than the no-cutoff sentinel")
    if args.search == "bayesian" and args.objective == "both" and not args.plots_only:
        parser.error("Bayesian search requires a single objective per hardware")
    if args.fidelities and (args.fidelity_step or not all(0 <= f <= 1 for f in args.fidelities)):
        parser.error("fidelities must be in [0, 1] and cannot be combined with fidelity-step")
    if args.speeds and (args.dense_rates or min(args.speeds) < 1):
        parser.error("speeds must be positive and cannot be combined with dense-rates")
    if args.sweep_axis == "memory" and (args.speeds or args.dense_rates):
        parser.error("use --memory-multipliers to set the memory axis; generation stays at 1×")
    if args.memory_multipliers and (args.sweep_axis != "memory" or
                                    any(not math.isfinite(m) or m <= 0 for m in args.memory_multipliers)):
        parser.error("--memory-multipliers requires --sweep-axis memory and finite, positive factors")
    if args.short_baseline_memory and (
        args.hardware != "baseline" or args.sweep_axis != "memory" or
        args.search != "bayesian" or args.paired_plots
    ):
        parser.error("--short-baseline-memory requires a baseline Bayesian memory sweep")

    logging.getLogger().setLevel(logging.ERROR)
    hardware_names = {"all": tuple(ANALYSIS_FOLDERS), "both": ("baseline", "trapped-ion")}.get(
        args.hardware, (args.hardware,))
    grid = args.memory_multipliers if args.sweep_axis == "memory" else args.speeds
    if grid is None and args.short_baseline_memory:
        grid = SHORT_BASELINE_GRID
    multipliers = sorted(set(grid or (2**e for e in range(0, 9, 1 if args.dense_rates else 2))))
    for hardware in hardware_names:
        objective = args.objective or DEFAULT_OBJECTIVES[hardware]
        if args.output_dir:
            output = args.output_dir / hardware if len(hardware_names) > 1 else args.output_dir
        else:
            subfolder = "bayesian" if args.search == "bayesian" else (
                "four-link" if hardware == "baseline" else "fixed"
            )
            output = ROOT / "backup" / "analyses" / ANALYSIS_FOLDERS[hardware] / subfolder
            if args.short_baseline_memory:
                output /= "short-coherence"
        if args.sweep_axis == "memory":
            output /= "memory"
        checkpoints = args.checkpoints or ROOT / "results" / "x_state_gp"
        if args.checkpoints and len(hardware_names) > 1:
            checkpoints /= hardware
        elif not args.checkpoints:
            checkpoints /= FIXED_CHECKPOINTS[hardware]
        if args.search == "bayesian":
            checkpoints = checkpoints / "bayesian" / objective
        if args.short_baseline_memory:
            checkpoints /= "short-coherence"

        study = Study(hardware, checkpoints, args.search, objective,
                      args.gp_shots, args.max_dists, args.max_horizon, args.sweep_axis,
                      short_baseline_memory=args.short_baseline_memory)
        if args.paired_plots:
            root = output.parent if study.axis == "memory" else output
            memory, rate = replace(study, axis="memory"), replace(study, axis="rate")
            try:
                plot_sweep(root / "paired-sweep.pdf", memory, read_sweep(root / "memory/sweep.csv", memory),
                           read_sweep(root / "sweep.csv", rate))
            except (OSError, KeyError, ValueError) as error:
                parser.error(f"cannot plot paired sweeps in {root}: {error}")
            continue
        if args.plots_only:
            try:
                plot_sweep(output / "matched-sweep.pdf", study, read_sweep(output / "sweep.csv", study))
            except (OSError, KeyError, ValueError) as error:
                parser.error(f"cannot plot {output / 'sweep.csv'}: {error}")
            continue

        if study.axis == "rate" and study.reference().p_gen * max(multipliers) >= 1:
            parser.error(f"generation probability must be below one for {hardware}")
        if args.fidelities:
            fidelities = sorted(set(args.fidelities))
        else:
            step = round(100 * (args.fidelity_step or .02))
            fidelities = [percent / 100 for percent in range(85, 100, step)]
        run_study(study, output, fidelities, multipliers, args.workers, args.main_grid_only)


if __name__ == "__main__":
    main()
