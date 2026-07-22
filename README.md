# adafactorlift

Adafactor's factored second moment is exactly the contingency-table independence model of
the squared-gradient matrix. Its per-step information loss is exactly half the G-test
statistic for row-column independence, and against full Adam it mis-scales each
coordinate's step by exactly one over the square root of that cell's observed-over-expected
lift.

Adam stores the full elementwise squared-gradient accumulator `V` (m x n, nonnegative).
Adafactor keeps only the row sums `r = V 1`, column sums `c = 1^T V`, and total `s`, and
reconstructs `V_hat = r c^T / s`.

## V_hat is the independence model, and the lift is what it misses

Read `V` as a contingency table with cell counts the squared gradients. Then `V_hat` is
identically the expected-frequency independence model, `V_hat_ij = r_i c_j / s` (matched to
the direct computation at `0`). The per-coordinate ratio Adafactor gets wrong,

    lift_ij = V_ij / V_hat_ij = V_ij s / (r_i c_j) ,

is the observed-over-expected lift, the standard statistic for a cell's departure from
row-column independence. The estimate is exact if and only if `V` is rank-1, that is the
squared-gradient second moment is row-column separable, in which case the lift is
identically 1 (measured `[1.0000, 1.0000]` for a rank-1 `V`, `[0.10, 2.55]` for a generic
one).

## The information loss is half the G-statistic

Adafactor preserves the marginals, `sum V_hat = s = sum V`, so the generalized KL it
minimizes loses its `-V + V_hat` terms in the sum and collapses to a pure log term,

    D(V || V_hat) = sum_ij V_ij log(V_ij / V_hat_ij) = (1/2) G^2 ,

exactly half the G-test (log-likelihood-ratio) statistic for row-column independence
(measured `D = 19.364982`, `G^2 / 2 = 19.364982`). So the amount Adafactor is losing at a
given step is a computable, dimensionless independence diagnostic, available for free from
the `r` and `c` it already keeps. And it is blind to separability, not magnitude: additive
noise on a rank-1 `V` makes `D` grow quadratically, but multiplying by any product-separable
factor keeps `V` rank-1 and `D` stays at machine zero.

## The update mis-step is one over root lift

Adam's per-coordinate effective learning rate scales as `1 / sqrt(V_ij)`, Adafactor's as
`1 / sqrt(V_hat_ij)`, so their ratio is exactly

    Adafactor step / Adam step = 1 / sqrt(lift_ij) .

A sub-marginal cell (lift < 1, quieter than independence predicts) is over-stepped, a
super-marginal cell (lift > 1) under-stepped (both directions hold universally). The
mis-step spans orders of magnitude even when the aggregate loss is modest (measured
`[0.66, 3.12]` on a mild `V`, `[0.29, 53.5]` on a heavy-tailed one), and it is identically 1
exactly when the second moment is separable.

## Layout

- `factored.py`: the independence-model identity, the lift, and exactness iff separable.
- `infoloss.py`: marginal preservation, the `D = G^2 / 2` identity, and the
  separability-not-magnitude blindness.
- `discrepancy.py`: the `1 / sqrt(lift)` per-coordinate step ratio and its over/under-step
  direction.
- `test_adafactorlift.py`: the independence model, exactness iff separable, the lift, the
  half-G identity, the separability blindness, and the step ratio.

## Reproduce

```
python factored.py
python infoloss.py
python discrepancy.py
python test_adafactorlift.py
```

## Note

The Adafactor paper proves the min-I-divergence rank-1 solution is the outer product of
the marginals and notes exact recovery when `V` is rank-1. The pieces of machinery here,
that the I-divergence NMF minimizer is the contingency independence model and that the
I-divergence of a marginal-preserving fit is half the G-statistic, are textbook
(Csiszar; Lee and Seung). This repository claims neither. What is here is the reading of
Adafactor's factored accumulator as the contingency independence model of the
squared-gradient matrix: the exact `D = G^2 / 2` per-step independence diagnostic, the exact
`1 / sqrt(lift)` over/under-step against Adam with its sub/super-marginal direction, and the
lossless-iff-separable characterization with the measured separability-breaking law. None of
these appear in the paper. The named falsifier and open empirical question is whether real
training squared-gradient EMA matrices are near rank-1 (`sv1/sv0` small, `G^2` per degree of
freedom near 1), in which case the lift concentrates at 1 and the diagnostic is exact but
practically small; the natural extension is to measure the lift dispersion on genuine
backprop gradients from a small transformer layer.
