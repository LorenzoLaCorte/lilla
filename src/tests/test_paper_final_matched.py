"""The two interventions are removed independently, never reoptimized."""
from importlib import import_module

matched = import_module("script.paper.toward-final.matched")


def test_preserve_order_and_zero_cutoff():
    tree = ("d1", "s2", "d3", "s1", "s0")
    swaps = ("s2", "s1", "s0")
    assert matched.variants(dict(best_protocol='["d1","s2","d3","s1","s0"]',
                                 best_cutoff_bins="0")) == {
        "R00": (swaps, None), "R01": (swaps, 0), "R10": (tree, None), "R11": (tree, 0)}


def test_absent_mechanisms():
    cases = matched.variants(dict(best_protocol='["s0","s2","s1"]', best_cutoff_bins="none"))
    assert len(set(cases.values())) == 1
    assert matched.effects(dict.fromkeys(cases, 2)) == dict(delta_D=0, delta_C=0, interaction=0)


def test_signed_effects_and_missing_values():
    rates = dict(R00=1, R01=4, R10=3, R11=5)
    assert matched.effects(rates) == dict(delta_D=1, delta_C=2, interaction=-1)
    rates["R01"] = None
    assert matched.effects(rates) == dict(delta_D=None, delta_C=2, interaction=None)
