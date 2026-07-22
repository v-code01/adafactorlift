"""Because Adafactor preserves the table's marginals, the I-divergence it minimizes is
exactly half the G-test statistic for row-column independence, and it is blind to
non-separability, not to magnitude.

Adafactor's estimate `V_hat = r c^T / s` preserves the marginals exactly:
`sum_ij V_hat = s = sum_ij V`. The generalized KL (I-divergence) it minimizes,
`D(V || V_hat) = sum_ij (V_ij log(V_ij/V_hat_ij) - V_ij + V_hat_ij)`, therefore loses its
`- V + V_hat` terms in the sum and collapses to a pure log term,

    D(V || V_hat) = sum_ij V_ij log(V_ij / V_hat_ij) = (1/2) G^2 ,

where `G^2 = 2 sum_ij V_ij log(V_ij / V_hat_ij)` is the G-test (log-likelihood-ratio)
statistic for row-column independence of the contingency table `V`. So Adafactor's per-step
information loss is exactly a computable, dimensionless independence diagnostic on the
squared-gradient matrix, available for free from the accumulator it already keeps.

The loss is blind to separability, not to magnitude. Breaking a rank-1 `V` with additive
noise makes `D` grow quadratically in the noise; multiplying it by any product-separable
factor `u v^T` keeps it rank-1 and `D` stays at machine zero. It is the row-column
dependence of the squared-gradient statistics, not their scale, that Adafactor cannot see.
"""
from __future__ import annotations

import torch

from factored import factored_estimate


def i_divergence(V):
    """The generalized KL D(V || V_hat) that Adafactor minimizes."""
    Vh = factored_estimate(V)
    return (V * torch.log(V / Vh) - V + Vh).sum().item()


def g_statistic(V):
    """The G-test independence statistic G^2 = 2 sum V log(V/V_hat); D = G^2 / 2."""
    Vh = factored_estimate(V)
    return 2.0 * (V * torch.log(V / Vh)).sum().item()


def marginal_defect(V):
    """sum(V_hat) - sum(V); exactly zero (Adafactor preserves the marginals)."""
    return (factored_estimate(V).sum() - V.sum()).item()


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(1)
    V = torch.rand(20, 14) + 0.05

    print("marginals are preserved, so the I-divergence is exactly half the G-statistic:")
    print(f"  sum(V_hat) - sum(V) = {marginal_defect(V):.1e}")
    print(f"  D(V || V_hat) = {i_divergence(V):.6f},  (1/2) G^2 = {g_statistic(V)/2:.6f}\n")

    print("the loss is blind to separability, not magnitude:")
    a = torch.rand(20, 1) + 0.1
    b = torch.rand(1, 14) + 0.1
    V0 = a @ b
    for eps in [1e-3, 1e-2, 1e-1]:
        print(f"  additive noise eps={eps}: D = {i_divergence(V0 + eps*torch.rand(20,14)):.2e}")
    u = torch.rand(20, 1) + 0.1
    v = torch.rand(1, 14) + 0.1
    print(f"  product-separable factor u v^T: D = {i_divergence(V0 * (u @ v)):.2e} (stays rank-1)")
