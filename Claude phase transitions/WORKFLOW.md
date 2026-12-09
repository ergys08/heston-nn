# Automated Heston state preparation on a fixed-depth circuit

This is the workflow that came out of the sigma/Delta experiments, with its
validation. Code: `heston_workflow.py`. Every number below is in
`workflow_numbers.json`, written by `workflow_analysis.py`.

![Validation figure](workflow_figure.png)

## Verdict

**Doable, with three layers.** The choice of `N` and `L` does not have to be
guessed or fitted to past calibrations: the encoding loss of any candidate
register can be computed exactly before a circuit exists, so the register is
chosen by calculation for the state at hand. What cannot be chosen away is
the error of the fixed-depth circuit itself, and that decides how many layers
the rigid topology needs:

- **One layer is not viable.** It is exactly a bond-dimension-2 state; gate
  optimisation gains nothing. Median end-to-end infidelity 3.8e-3 on ordinary
  calibrations, 1.3e-2 on amplified-crisis states.
- **Two layers** prepare ordinary states to better than 99.9 % fidelity but
  not the difficult ones.
- **Three layers**, with `N` chosen automatically, prepared every certifiable
  state tested, including the stress sets, to better than 99.9 %, and
  ordinary states to better than 99.99 %.

No finite test can cover every future Heston state. What the workflow does
guarantee is that it never returns an unverified answer: each run ends with a
certified error budget and a status, or an explicit failure.

## The workflow

Inputs: Heston parameters, maturity, the number of layers `D` (fixed), an
end-to-end infidelity target, and the largest register available (`N <= 14`
here).

1. **Density.** Fourier-invert, then re-invert at doubled resolution and at
   doubled domain. Accept only if bin probabilities, retained mass and
   encoding loss agree to `1e-9` and the moments match the exact ones.
   Otherwise: `status = failed`.
2. **Window.** For a given `N`, take the equal-tailed window
   `[q(t/2), q(1 - t/2)]` and choose the tail mass `t` that minimises the
   exact encoding loss (33 candidates from `1e-2` to `1e-10`). The window is
   therefore not `+/- L` about the mean: it follows the skew of the density.
3. **Qubits.** Take the smallest `N` whose best window has encoding loss
   within half the target. (With a rigid register, skip this and use step 2
   at that `N`.)
4. **Gates.** Start from the repository's greedy `D`-layer circuit and
   optimise every gate with L-BFGS (two-qubit gates stay in SO(4)).
5. **Certificate.** Report truncation, resolution, circuit and end-to-end
   infidelity for the gates actually returned. `status = ok` if the target is
   met; otherwise `target_missed` with the reason: more qubits needed
   (encoding) or more layers needed (circuit).

```python
from heston.distributions import HestonParameters
import heston_workflow as hw          # with this folder on sys.path

out = hw.prepare_heston_state(HestonParameters(v0, kappa, theta, xi, rho), maturity,
                              layers=3, total_target=1e-4)
out.status, out.n_qubits, (out.left, out.right), out.total, out.gates
```

```bash
python "Claude phase transitions/heston_workflow.py" --self-test
python "Claude phase transitions/heston_workflow.py" --v0 0.04 --kappa 2 --theta 0.04 \
    --xi 0.5 --rho -0.7 --maturity 1 --layers 3
```

## Why N and L can be decided in advance

End-to-end infidelity = encoding loss + circuit error (ratio 1.000 in every
tested row), and the encoding loss = truncation + resolution, both of which
depend only on the density and the register.

**Resolution follows one law for every state.** With bin width `Delta`,

    resolution loss = (Delta / w_F)**2 / 48,     w_F = 1 / sqrt( integral p'(x)**2 / p(x) dx )

`w_F` is the Fisher width of the density, the length scale of `sqrt(p)`. For
`N >= 10` the exact resolution loss is between 0.953 and 1.001 times this law
for all 437 certified states.

**This is why sigma was the wrong ruler for difficult states.** `w_F/sigma`
has median 0.85 for ordinary calibrations, 0.35 for heavy-tailed ones
(minimum 0.048), and 0.19 for amplified-crisis states (minimum 0.018). A
window sized in units of sigma under-resolves the core of exactly the states
that are hardest.

**A closed-form predictor for N** follows: fix the window from the tail
quantiles at half the encoding target, fix `Delta` from the law at the other
half, and `N = ceil(log2(width / Delta))`. It equals the exactly selected `N`
or exceeds it by one (385 and 46 of 431 states at a target of `1e-4`), never
less. The workflow uses the exact search; the formula is the explanation.

**Qubits needed for an encoding loss of 1e-4:** 8 to 10 for ordinary
calibrations and other maturities, 10 to 13 for heavy-tailed calibrations,
11 to 14 for amplified-crisis states (one of 60 does not reach it at 14; nor
do 5 of the 126 random-box states). Each extra qubit lowers the encoding loss
about 3.5-fold.

## What the fixed depth delivers

Optimised circuit infidelity on a rigid 12-qubit register (median / worst):

| Group | States | 1 layer | 2 layers | 3 layers |
|---|---|---|---|---|
| Calibrated, ordinary | 132 | 3.8e-3 / 1.5e-2 | 3.1e-5 / 2.3e-4 | 3.6e-6 / 4.3e-5 |
| Calibrated, heavy-tailed | 31 | 8.6e-3 / 1.6e-2 | 2.5e-4 / 1.3e-3 | 5.7e-5 / 1.5e-4 |
| Other maturities | 88 | 2.7e-3 / 1.5e-2 | 4.2e-5 / 2.7e-4 | 3.0e-6 / 2.3e-5 |
| Amplified crisis | 60 | 1.3e-2 / 2.1e-2 | 4.6e-4 / 1.9e-3 | 8.9e-5 / 3.6e-4 |
| Random box | 126 | 3.2e-3 / 2.2e-2 | 2.1e-5 / 1.8e-3 | 2.4e-6 / 6.5e-4 |

- The circuit error does not depend systematically on `N`: on 28 states also
  run at 10 and 14 qubits, the median ratio to the 12-qubit value is between
  0.77 and 1.03; individual states differ by up to a factor of about 5 at
  three layers.
- `w_F/sigma` predicts difficulty before any optimisation (rank correlation
  with the circuit error -0.68 for two layers, -0.83 for three). For
  `w_F/sigma > 0.6` the worst two-layer circuit error is 1.6e-4; below 0.3 it
  reaches 1.9e-3 with two layers and 6.5e-4 with three.
- All optimised two-qubit gates have determinant +1, so the repository's
  nominal two-CNOT count per real SO(4) gate still applies.

## The shipped function, end to end

`prepare_heston_state` with automatic `N` (at most 14) on 236 states: every
heavy-tailed calibration and every second other state.

**Three layers, target 1e-4**

| Group | States | Met 1e-4 | Within 3e-4 | Within 1e-3 | Worst | N (min-median-max) |
|---|---|---|---|---|---|---|
| Calibrated, ordinary | 67 | 100 % | 100 % | 100 % | 5.5e-5 | 8-9-10 |
| Calibrated, heavy-tailed | 31 | 74 % | 100 % | 100 % | 1.6e-4 | 10-11-13 |
| Other maturities | 44 | 100 % | 100 % | 100 % | 5.7e-5 | 8-9-10 |
| Amplified crisis | 30 | 37 % | 90 % | 100 % | 4.9e-4 | 11-12-14 |
| Random box | 62 certified of 64 | 82 % | 90 % | 100 % | 8.6e-4 | 8-8-14 |

**Two layers, target 1e-3**

| Group | States | Met 1e-3 | Worst | N (min-median-max) |
|---|---|---|---|---|
| Calibrated, ordinary | 67 | 100 % | 5.2e-4 | 7-7-8 |
| Calibrated, heavy-tailed | 31 | 94 % | 1.6e-3 | 8-9-11 |
| Other maturities | 44 | 100 % | 5.0e-4 | 6-7-8 |
| Amplified crisis | 30 | 70 % | 1.6e-3 | 9-10-13 |
| Random box | 62 certified of 64 | 84 % | 2.5e-3 | 6-7-14 |

Every miss in the two-layer table is a circuit miss: no choice of `N` or `L`
would have rescued it. Run time per state is 1 to 2 s for two layers and
about 5 s for three on ordinary states (up to about 40 s for the hardest
states at 14 qubits).

## Recommended configuration

Fix **three layers** and a register of **up to 14 qubits**, and call the
workflow with a target of `1e-4`. Ordinary states come back `ok` on 8 to 10
qubits. Difficult states come back on more qubits, either `ok` or
`target_missed` with a certified infidelity that stayed below `1e-3` for every
certifiable state tested.

## Limits

- **Sample, not census.** 439 states: every sixth ordinary calibration, all
  31 heavy-tailed calibrations (excess kurtosis above 15), 88
  other-maturity states, 60 amplified-crisis states and 128 random points in
  a box wider than every calibrated range (`workflow_validation.py` lists
  it). `--calibrated-stride 1` runs every calibration.
- **Two random-box points could not be certified** (vol-of-vol 3.5 and 5.3
  with very small variance). The workflow reports these as `failed`.
- **Three-layer figures are upper bounds.** The optimiser hit its budget in
  90 % of three-layer runs, and in a four-state check results varied by a
  factor 2 to 3 between starting points. Two-layer runs converged in 88 % of cases and are
  reproducible from perturbed starts.
- **Gate optimisation is classical** and uses a dense state vector, which is
  why `N` is capped at 14 here.
- "Prepared well" means fidelity with the continuous `sqrt(p)`, not pricing
  error.
- The earlier greedy-layer analysis (`ANALYSIS.md`) concluded that depth is
  the binding limit and that `L = 8*sigma` suffices. Both statements hold
  only for unoptimised gates and are superseded by this document.

## Reproduce

```bash
python "Claude phase transitions/workflow_validation.py"                  # about 18 min on 8 workers
python "Claude phase transitions/workflow_validation.py" --only-workflow  # about 5 min
python "Claude phase transitions/workflow_analysis.py"
```
