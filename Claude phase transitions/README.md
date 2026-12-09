# Sigma/Delta experiment: managing N and L under a fixed MPS depth

Data generation only. No analysis, plots or conclusions are included here.

## Question

For a Heston log-return density with standard deviation `sigma`, an `N`-qubit
register on the window `[c-L, c+L]` has bin width `Delta = 2L/2**N`.
`sigma` is never fixed: it is the exact standard deviation of each Heston
state (`regimes.states.moments`). Only `N` and `L` are managed.

1. How do bond dimension and preparation quality behave as `sigma/Delta` grows?
2. With a **fixed circuit** (a fixed number of greedy iterative MPS layers),
   is there a rule for `N` and `L` that keeps every Heston state at the same
   bond dimension while still preparing it well?

## Run

From the repository root (needs numpy and scipy):

```bash
python "Claude phase transitions/sigma_delta_experiment.py" --self-test
python "Claude phase transitions/sigma_delta_experiment.py"
python "Claude phase transitions/sigma_delta_experiment.py" --max-states 3 \
    --output-dir "Claude phase transitions/smoke"
```

The full run takes about 95 s on 8 workers and **overwrites** `results.csv.gz`,
`states.csv` and `run_summary.json` in this folder. `--help` lists every setting.

## Design

**States.** All calibrations in the three panels at maturity `T = 1`:
`option_2013` (250), `option_2020` (71) and `spx_returns_2019_2020` (505).
Every 10th calibration is repeated at `T = 1/52, 1/12, 1/4, 2`.
Total: 1,162 states.

**Windows.** The window is centred on the exact mean (asset drift 0), plus an
optional offset.

| `block` | States | Window | Rows |
|---|---|---|---|
| `main` | all 826 at `T = 1` | `L = k*sigma`, `k` in 2, 3, 4, 5, 6, 8, 12, 16 | 59,472 |
| `absolute` | all 826 at `T = 1` | fixed `L` = 1.0 and 2.5 | 14,868 |
| `alignment` | every 5th calibration at `T = 1` | `L = k*sigma`, centre shifted by 0.25 and 0.5 `sigma` | 23,904 |
| `maturity` | every 10th calibration, four other maturities | `L = k*sigma` | 24,192 |

`N` runs from 3 to 11 in every block. With `L = k*sigma`,
`sigma/Delta = 2**(N-1)/k` for every state; with a fixed `L` it varies with
`sigma`.

## What is measured

The target register state is `sqrt(P_i)`, with `P_i` the bin probabilities
conditional on the window.

**Representation (no circuit involved).** Fidelities are taken against the
continuous amplitude `sqrt(p(x))` on the whole real line, with the register
read as a piecewise-constant function.

- `domain_infid` = probability outside the window.
- `resolution_infid` = loss from replacing the density by bins, inside the window.
- `encoding_infid` = both together: `1 - (1 - domain_infid)(1 - resolution_infid)`.

**Bond dimension of the target.**

- `chi_schmidt_<eps>`: largest effective Schmidt rank over the `N-1` cuts at
  discarded weight `eps`. Lower bound for any MPS.
- `chi_tt_<eps>`: smallest TT-SVD bond dimension with infidelity `<= eps`
  (`MPS.mps_decomposition.decompose_state`). Constructive upper bound.
- `tt_infid_chi<m>`: TT-SVD infidelity at bond dimension `m` = 1..5.

**Fixed circuit.** `MPS.circuit.prepare_iterative_mps`, greedy and unoptimised.

- `layer_infid_D<d>`: infidelity with the target after `d` = 1..6 layers.
- `total_infid_D<d>`: infidelity of the prepared state with the continuous
  density, so it also charges for truncation and resolution.
- `total_infid_chi<m>`: the same end-to-end quantity for the TT-SVD state at
  bond dimension `m` = 2, 3, 4.

## Files

**`results.csv.gz`**: one row per (state, block, window, `N`); 122,436 rows.
Read with `pandas.read_csv`. Key columns: `state_id`, `block`, `n_qubits`,
`window_mode` (`scaled` or `absolute`), `k` (= `L/sigma`), `L`,
`offset_sigma`, `delta`, `sigma_over_delta`, `retained_mass`, the columns
above, `encoded_std_ratio` and `encoded_mean_shift_sigma` (moments of the
binned distribution relative to the exact ones), `entropy_max_bits` and
`entropy_max_cut`.

**`states.csv`**: one row per state: panel, date, maturity, the five Heston
parameters, `feller_ratio`, exact `mean` and `sigma`, `sigma_fft`,
`skewness`, `excess_kurtosis`, `sqrt_mean_integrated_variance`, block
membership, FFT settings and numerical checks, `status`.

**`run_summary.json`**: settings, counts and run time.

## Numerical checks

- Densities use the repository's `heston_pdf` with 2**17 points on a grid of
  at least 40 `sigma` half-width. Each state is re-inverted at doubled
  resolution and at doubled domain; a state is accepted only if bin
  probabilities, retained mass and encoding infidelity agree to `1e-9` and
  the numerical mean and standard deviation match the exact moments to
  `2e-4`. Otherwise the grid is refined, and a state that never passes is
  recorded as `failed` rather than approximated.
- In this run all 1,162 states passed at 2**17 points. Largest discrepancies:
  `7.3e-10` (resolution), `5.5e-11` (domain), `2.3e-5` (moments).
- Bin integrals of `p` and `sqrt(p)` use a fourth-order rule. The repository's
  `discretize_pdf` is second order; the two agree to a state infidelity of
  about `5e-14` in the self-test.
- `--self-test` checks eight identities, including "one layer equals the
  `chi = 2` truncation" and the end-to-end overlap against an explicitly
  prepared circuit state.

## Reading notes

- CSV values are written to six significant digits. For small losses use
  `domain_infid`, not `1 - retained_mass`.
- `total_infid_D<d>` can be slightly below `encoding_infid` on coarse grids
  (3,742 rows, all at `N` = 5 to 7). The histogram `sqrt(P_i)` is not the
  best piecewise-constant approximation of `sqrt(p)`, so a circuit output can
  land marginally closer to the continuous density.
- Bond dimension cannot exceed `2**(N//2)`; at small `N` the `chi` columns
  are capped by that.
- Layer results are for the greedy construction as implemented in
  `MPS/circuit.py`, with no variational optimisation afterwards.

## Follow-on work in this folder

- `ANALYSIS.md`, `analyse_results.py`: analysis of this experiment (greedy layers).
- `WORKFLOW.md`, `heston_workflow.py`: the automated state-preparation workflow
  with optimised gates that came out of it, with `workflow_validation.py` and
  `workflow_analysis.py` and their outputs (`workflow_*.csv`, `workflow_numbers.json`,
  `workflow_figure.png`).
