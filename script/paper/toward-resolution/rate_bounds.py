"""Conservative bounds for homogeneous four-span, all-outcome grid protocols."""
from fractions import Fraction as Q
from functools import lru_cache
import json
from math import ceil, floor, inf, nextafter

# Enclose the stored hardware inputs before doing rational arithmetic.
SCALE = 10**12


def down(x):
    return Q(floor(Q(x) * SCALE), SCALE)


def up(x):
    return -down(-Q(x))


def expand(tree):
    """Return expanded generation count and homogeneous levels, if symmetric."""
    segments = {i: (1, ()) for i in range(4)}
    for op in tree:
        i = int(op[1:])
        n, levels = segments[i]
        if op[0] == 'd':
            segments[i] = (2*n, levels + ('d',) if levels is not None else None)
        elif op[0] == 's':
            j = min(k for k in segments if k > i)
            m, other = segments[j]
            del segments[i]
            symmetric = levels is not None and levels == other
            segments[j] = (n+m, levels + ('s',) if symmetric else None)
        else:
            raise ValueError(op)
    if list(segments) != [3]:
        raise ValueError(tree)
    return segments[3]


def upper(n, cutoff, p, dt, ions):
    # Repeat completed protocols indefinitely. A delivery at a fixed bin
    # needs one of at most (2C+1)^(n-1) successful leaf-time assignments.
    # The elementary renewal theorem transfers this bound to 1/E[T].
    per_bin = min(Q(1), up(p)**n * (2*cutoff + 1)**(n-1))
    return per_bin / down(dt) / (2 if ions else 1)


@lru_cache(None)
def entropy_upper(k):
    # 1000 h2(k/1000) is log2 of this rational. Bound with integer arithmetic.
    ratio = 1000**1000 // (k**k * (1000-k)**(1000-k))
    return min(Q(1), Q(ratio.bit_length(), 1000))


def witness(params, levels, cutoff, ions):
    """Lower rate for a symmetric tree using worst-case admitted waits."""
    if not levels:
        return Q(0)
    p = down(params['p_gen'][0])
    dt = up(params['bin_seconds'])
    gamma = up(params['amplitude_damping_rate'][0])
    transverse = up(params['pauli_mode_decay_rates'][0][0]) + gamma/2
    correction = down((4*Q(params['swap_bell_fidelity'])-1)/3)
    if ions:
        _, iz, zi, zz, xx, yy = params['real_x_coordinates'][0]
        bias = max(up(-iz), up(-zi), 0)
        z, x, y, ymax = down(zz), down(xx), down(-yy), up(-yy)
    else:
        weights = params['lambdas'][0]
        w = Q(weights[0])-Q(weights[1])
        z = x = y = down(w)
        ymax, bias = up(w), Q(0)
    mean = 1/p
    spans = 1
    for operation in levels:
        delay = ceil(spans * params['span_signal_seconds'] / params['bin_seconds'])
        t = cutoff + delay
        # E[T_child] <= mean. Both independent children fall in the same
        # width C+1 bucket with probability >= 1/(4B) by Markov and Cauchy.
        buckets = ceil(2*mean/(cutoff+1))
        mean = (2*mean + delay) * 4*buckets
        if gamma*t >= 1 or transverse*t >= 1:
            return Q(0)
        # h=1-exp(-gamma*t), since Gamma_z=0. Both Z marginals >= -bias.
        z = down((1-gamma*t)**2*z - 2*gamma*t*bias)
        decay = (1-transverse*t)**2
        x, y = down(x*decay), down(y*decay)
        if min(x, y, z) <= 0:
            return Q(0)
        if operation == 's':
            z, x, y = (down(correction*v*v) for v in (z, x, y))
            ymax = up(ymax*ymax)
            spans *= 2
        else:
            # DEJMPS succeeds with probability >= (1+y^2)/2.
            mean = ceil(mean*2/(1+y*y))
            denom = 1+ymax*ymax
            z, x, y = down(2*y/(1+y*y)), down((x*x+z*z)/denom), down(2*x*z/denom)
            ymax, bias = Q(1), Q(0)
    if ions:
        # Negativity >= overlap with Phi+ minus 1/2.
        reward = (x+y+z-1)/4
    else:
        reward = 1-entropy_upper(ceil(500*(1-x)))-entropy_upper(ceil(500*(1-z)))
    return max(Q(0), reward)/(mean*dt)


def best_witness(params, candidates, ions):
    if (params['p_swap'] != 1 or params['p_distillation'] != 1
            or params['bell_outcomes'] != 'all_corrected'
            or params['distillation_strategy'] != 'dejmps'
            or params['cut_type'] != 'memory_time'):
        raise ValueError("Unsupported operation model")
    for field in ('p_gen', 'amplitude_damping_rate', 'pauli_mode_decay_rates',
                  'real_x_coordinates' if ions else 'lambdas'):
        if any(v != params[field][0] for v in params[field]):
            raise ValueError("Rate certificates require homogeneous hardware")
    gx, gy, gz = params['pauli_mode_decay_rates'][0]
    if gx != gy or gz != 0:
        raise ValueError("Unsupported storage channel")
    if not ions and len(set(params['lambdas'][0][1:])) != 1:
        raise ValueError("Expected Werner elementary links")
    best, chosen = Q(0), None
    for tree, cutoff in candidates:
        _, levels = expand(tree)
        bound = witness(params, levels, cutoff, ions)
        if bound > best:
            best, chosen = bound, (tree, cutoff)
    return best, chosen


def certificate(params, key, ions, reference):
    lower, chosen = reference
    tree, cutoff = key
    if not chosen or cutoff is None or key == chosen:
        return None
    n, _ = expand(tree)
    bound = upper(n, cutoff, params['p_gen'][0], params['bin_seconds'], ions)
    # Keep the 0.1% display tie window. Compare exact fractions.
    if bound * 1000 >= lower * 999:
        return None
    return dict(rate_upper=nextafter(float(bound), inf),
                witness_lower=nextafter(float(lower), -inf),
                witness_tree=json.dumps(chosen[0]), witness_cutoff_bins=chosen[1],
                expanded_leaves=n, max_excluded_cutoff_bins=cutoff)


class RatePruner:
    """One hardware setting and objective. Scores never enter the comparison."""

    def __init__(self, params, ions, controls=()):
        self.params = params
        self.ions = ions
        self.reference = best_witness(params, sorted(controls), ions)

    def consider(self, key):
        tree, cutoff = key
        if cutoff is None:
            return
        _, levels = expand(tree)
        lower = witness(self.params, levels, cutoff, self.ions)
        best, chosen = self.reference
        # Deterministic final witness even if workers finish in a different order.
        if lower > best or (lower == best and chosen and key < chosen):
            self.reference = lower, key

    def proof(self, key):
        if not self.reference[1]:
            return None
        return certificate(self.params, key, self.ions, self.reference)
