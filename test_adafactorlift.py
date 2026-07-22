"""Tests for Adafactor as the contingency independence model of the squared gradients."""
import torch

from discrepancy import oversteps_submarginal, step_ratio
from factored import factored_estimate, lift
from infoloss import g_statistic, i_divergence, marginal_defect

torch.set_default_dtype(torch.float64)


def _V(seed=1, m=20, n=14):
    torch.manual_seed(seed)
    return torch.rand(m, n) + 0.05


def _rank1(seed=1, m=20, n=14):
    torch.manual_seed(seed)
    return (torch.rand(m, 1) + 0.1) @ (torch.rand(1, n) + 0.1)


def test_estimate_is_independence_model():
    V = _V()
    r, c, s = V.sum(1), V.sum(0), V.sum()
    assert (factored_estimate(V) - torch.outer(r, c) / s).abs().max().item() < 1e-13


def test_exact_iff_separable():
    assert (factored_estimate(_rank1()) - _rank1()).abs().max().item() < 1e-12
    V = _V()
    assert (factored_estimate(V) - V).abs().max().item() > 0.05   # generic V is lossy


def test_lift_is_one_iff_separable():
    L = lift(_rank1())
    assert (L - 1).abs().max().item() < 1e-12                     # separable -> lift 1
    assert (lift(_V()) - 1).abs().max().item() > 0.1              # generic -> lift disperses


def test_marginals_preserved_and_d_equals_half_g():
    V = _V()
    assert abs(marginal_defect(V)) < 1e-11                        # marginals preserved
    assert abs(i_divergence(V) - g_statistic(V) / 2) < 1e-9       # D = G^2 / 2


def test_loss_blind_to_separability_not_magnitude():
    V0 = _rank1()
    torch.manual_seed(5)
    # additive noise breaks separability -> D grows quadratically
    d_small = i_divergence(V0 + 1e-3 * torch.rand(20, 14))
    d_big = i_divergence(V0 + 1e-2 * torch.rand(20, 14))
    assert d_big / d_small > 50                                   # ~quadratic (10x noise)
    # product-separable factor keeps it rank-1 -> D stays machine zero
    u = torch.rand(20, 1) + 0.1
    v = torch.rand(1, 14) + 0.1
    assert i_divergence(V0 * (u @ v)) < 1e-12


def test_step_ratio_is_one_over_sqrt_lift_with_direction():
    V = _V()
    assert (step_ratio(V) - 1.0 / lift(V).sqrt()).abs().max().item() < 1e-12
    assert oversteps_submarginal(V)                              # over-step sub, under-step super
    assert (step_ratio(_rank1()) - 1.0).abs().max().item() < 1e-6  # no mis-step if separable


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\nall {len(fns)} tests passed")
