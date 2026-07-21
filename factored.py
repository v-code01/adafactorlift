"""Adafactor's factored second moment is exactly the contingency-table independence model
of the squared-gradient matrix, and the ratio it gets wrong is the observed-over-expected
lift.

Adam stores the full elementwise squared-gradient accumulator `V` (m x n, nonnegative).
Adafactor keeps only the row sums `r = V 1`, column sums `c = 1^T V`, and total
`s = 1^T V 1`, and reconstructs the rank-1 estimate

    V_hat = r c^T / s .

Read `V` as a contingency table whose cell counts are the squared gradients. Then `V_hat`
is identically the maximum-likelihood independence model, the expected cell counts under
row-column independence, `E_ij = r_i c_j / s`. The per-coordinate ratio Adafactor gets
wrong,

    lift_ij = V_ij / V_hat_ij = V_ij s / (r_i c_j) ,

is exactly the observed-over-expected lift, the standard statistic for a cell's departure
from row-column independence. The estimate is exact if and only if `V` is rank-1, that is
the squared-gradient second moment is row-column separable `V = a b^T`, in which case the
lift is identically 1.
"""
from __future__ import annotations

import torch


def factored_estimate(V):
    """Adafactor's V_hat = r c^T / s, the independence model of the table V."""
    r = V.sum(1, keepdim=True)
    c = V.sum(0, keepdim=True)
    return r @ c / V.sum()


def lift(V):
    """Observed-over-expected lift V_ij s / (r_i c_j); identically 1 iff V is separable."""
    return V / factored_estimate(V)


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)

    print("Adafactor V_hat is exactly the row-column independence model E_ij = r_i c_j / s:")
    V = torch.rand(20, 14) + 0.05
    r, c, s = V.sum(1), V.sum(0), V.sum()
    E = torch.outer(r, c) / s
    print(f"  max |V_hat - r_i c_j / s| = {(factored_estimate(V) - E).abs().max().item():.1e}\n")

    print("it is exact iff the squared-gradient second moment is separable (rank-1):")
    a = torch.rand(20, 1) + 0.1
    b = torch.rand(1, 14) + 0.1
    print(f"  rank-1 V = a b^T: max |V_hat - V| = "
          f"{(factored_estimate(a @ b) - a @ b).abs().max().item():.1e}, lift range "
          f"[{lift(a @ b).min().item():.4f}, {lift(a @ b).max().item():.4f}]")
    print(f"  generic V: max |V_hat - V| / max|V| = "
          f"{((factored_estimate(V) - V).abs().max() / V.abs().max()).item():.3f}, lift range "
          f"[{lift(V).min().item():.3f}, {lift(V).max().item():.3f}]")
