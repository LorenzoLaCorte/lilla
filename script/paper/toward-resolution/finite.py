"""Exact cutoff failures for late partners, extending the swap-only calculation."""
from functools import lru_cache

from script.paper.run_ion_stage_a_star import with_survival_bin
from src.core.pauli_adc.state import RealXState
from src.optimization.gp_asymmetric_x_state import NO_CUTOFF
from src.scripts.gp_trapped_ion import IonRepeater


class PrefixRepeater(IonRepeater):
    def compute_unit(self, parameters, pmf1, sf1, pmf2=None, sf2=None,
                     unit_kind="swap", step_size=1, t_c=1):
        # For either operation, a success involving bin H-1 is delayed to
        # at least H. Only earlier cutoff failures can affect the prefix.
        if parameters["mt_cut"] != NO_CUTOFF:
            if t_c < 1 or parameters["span_signal_seconds"] <= 0:
                raise ValueError("Positive signalling delay required")
            pmf1, sf1 = with_survival_bin(pmf1, sf1)
            if pmf2 is not None:
                pmf2, sf2 = with_survival_bin(pmf2, sf2)
        return super().compute_unit(parameters, pmf1, sf1, pmf2, sf2, unit_kind, step_size, t_c)


class FiniteInputs:
    """Mixin for the two homogeneous four-link evaluators."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.simulator = PrefixRepeater(state_type=RealXState, efficient=True,
                                        use_fft=True, classical_communication=True)
        self.input_distribution = lru_cache(maxsize=2)(self._input_distribution)

    def _segment_input(self, start, spans, protocol, cutoff, horizon):
        pmf, states = super()._segment_input(start, spans, protocol, cutoff, horizon)
        if self.elementary_side is None:
            return pmf, states
        if spans == 3:
            return with_survival_bin(pmf, states)
        # The other side is a bare elementary link. For t <= H-2-C
        # every partner at or beyond H-1 necessarily triggers an abort.
        pmf = pmf.copy()
        pmf[horizon - 1 - cutoff:] = 0
        return pmf, states

    def evaluate_metrics(self, params):
        *prefix, last = params["protocol"]
        cutoff = params["mt_cut"]
        self.elementary_side = {"s0": "d0", "s2": "d3"}.get(last)
        if cutoff == NO_CUTOFF or self.elementary_side in prefix:
            self.elementary_side = None
        if self.elementary_side is not None:
            n = params["t_trunc"] - 2 - cutoff
            if n <= 0 or (1 - min(params["p_gen"])) ** n > 1e-18:
                return dict(coverage=0., mean_time=None, key_rate=None, negativity_per_second=None)
        return super().evaluate_metrics(params)
