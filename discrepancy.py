"""Against full Adam, Adafactor mis-scales each coordinate's step by exactly 1/sqrt(lift):
it over-steps the cells that are quieter than row-column independence predicts and
under-steps the cells that are louder, and it is exact only when the second moment is
separable.

Adam's per-coordinate effective learning rate scales as `1 / sqrt(V_ij)`; Adafactor uses
`1 / sqrt(V_hat_ij)`. Their ratio is exactly

    Adafactor step / Adam step = sqrt(V_hat_ij / V_ij) = 1 / sqrt(lift_ij) ,

with `lift_ij = V_ij / V_hat_ij` the observed-over-expected lift from factored.py. So a
sub-marginal cell (lift < 1, quieter than independence predicts) is over-stepped, and a
super-marginal cell (lift > 1, louder than predicted) is under-stepped. Even when the
aggregate loss is modest, the per-coordinate mis-step spans orders of magnitude, and it is
identically 1 (no mis-step) exactly when `V` is separable.
"""
from __future__ import annotations

import torch

from factored import lift


def step_ratio(V):
    """Adafactor's per-coordinate step divided by Adam's: 1 / sqrt(lift)."""
    return 1.0 / lift(V).sqrt()


def oversteps_submarginal(V):
    """True if every sub-marginal cell (lift < 1) is over-stepped (ratio > 1)."""
    L = lift(V)
    R = step_ratio(V)
    return bool((R[L < 1] > 1).all()) and bool((R[L > 1] < 1).all())


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(1)
    V = torch.rand(20, 14) + 0.05

    R = step_ratio(V)
    L = lift(V)
    print("Adafactor mis-scales each coordinate's step by 1 / sqrt(lift):")
    print(f"  lift range [{L.min().item():.3f}, {L.max().item():.2f}],"
          f"  step ratio range [{R.min().item():.3f}, {R.max().item():.2f}]")
    print(f"  sub-marginal cells (lift<1) are over-stepped, super-marginal under-stepped: "
          f"{oversteps_submarginal(V)}\n")

    print("wider dispersion of the squared gradients gives a wider mis-step span:")
    torch.manual_seed(3)
    heavy = torch.rand(40, 30).pow(6) + 1e-4   # heavy-tailed squared gradients
    Rh = step_ratio(heavy)
    print(f"  heavy-tailed V: step ratio range [{Rh.min().item():.3f}, {Rh.max().item():.1f}]")

    print("\nno mis-step when the second moment is separable (rank-1):")
    a = torch.rand(20, 1) + 0.1
    b = torch.rand(1, 14) + 0.1
    Rs = step_ratio(a @ b)
    print(f"  rank-1 V: step ratio range [{Rs.min().item():.6f}, {Rs.max().item():.6f}]")
