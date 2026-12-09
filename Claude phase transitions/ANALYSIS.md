# Sigma/Delta experiment: what the results show

> **Superseded in part.** This analysis covers greedy, unoptimised layers only. With optimised gates the
> conclusions about depth and about `L = 8*sigma` change; see `WORKFLOW.md`.

Analysis of `results.csv.gz` (run committed as `4c12eaa`). Every number below
is in `analysis_numbers.json` or `analysis_rule_by_depth.csv`, both written by

```bash
python "Claude phase transitions/analyse_results.py"
```

Unless stated otherwise, figures are medians over the 826 calibrations at
`T = 1` with the window `L = k*sigma` centred on the mean. "End-to-end
infidelity" is measured against the continuous `sqrt(p)` on the whole real
line, so it includes window truncation, bin resolution and circuit error.

![Summary figure](analysis_figure.png)

## Short answer

A rule for `N` and `L` exists and is simple: set `L = 8*sigma` and pick `N`
so that `sigma/Delta` is 8, 16 or 32 depending on the depth. It keeps almost
every state at the same bond dimension and works unchanged from one week to
two years. It does **not** raise what a fixed number of layers can prepare:
once the grid resolves the density, the circuit error is set by the depth
alone.

## Findings

**1. Bond dimension rises with `sigma/Delta`, then levels off.**
At tolerance `1e-6`, every state needs `chi = 2` for `sigma/Delta <= 0.3`,
and 75-90 % need `chi = 4` for `sigma/Delta > 2` (the rest need 3). The
largest value in the scan is 5, in 0.2 % of rows. At tolerance `1e-2`,
`chi = 2` suffices for at least 99.5 % of rows at any `sigma/Delta`.

**2. Scaling the window with `sigma` holds states at one bond dimension.**
With `L = 8*sigma` and `N` = 7 to 9, 99.4-99.5 % of states share `chi = 4` at
`1e-6`. Agreement is lower at intermediate tolerances (95 % at `1e-4`, about
86 % at `1e-5`). A fixed `L = 2.5` gives 96.4 % at `N = 8` and 86.4 % at
`N = 6`.

**3. At fixed depth, `N` and `L` control only the representation error.**

- Truncation, set by `k = L/sigma`: 2.2e-3 at `k = 4`, 1.1e-4 at `k = 6`,
  4.8e-6 at `k = 8` (worst state at `k = 8`: 2.4e-3).
- Resolution, set by `sigma/Delta`: about `0.029 / (sigma/Delta)**2`.
- Circuit error: flat in `N` once `sigma/Delta` is above about 8.

**4. Lowering `sigma/Delta` to reduce the bond dimension is counterproductive.**
With one layer and `L = 8*sigma`, the end-to-end infidelity is 2.9e-2 at
`sigma/Delta = 1`, 3.3e-3 at 4, 2.2e-3 at 8 and 1.9e-3 from 32 upwards.

**5. One setting works across maturities.**
At `N = 9`, `L = 8*sigma`, the one-layer end-to-end infidelity stays between
1.5e-3 and 2.1e-3 from one week to two years (84 calibrations per maturity),
and four layers give 3.0e-4 to 3.4e-4. With a fixed `L = 2.5` at 8 qubits the
one-week states would sit at `sigma/Delta` of about 0.87. That last figure is
computed from `sigma`; fixed windows were not run at the other maturities.

## Rule

`L = 8*sigma`, with `N` the smallest value whose median end-to-end infidelity
is within 25 % of the best in the scan.

| Layers | sigma/Delta | N | Median end-to-end | 95th percentile | Fixed L = 2.5, same N |
|---|---|---|---|---|---|
| 1 | 8 | 7 | 2.2e-3 | 6.1e-3 | 3.5e-3 |
| 2 | 16 | 8 | 7.2e-4 | 2.3e-3 | 1.2e-3 |
| 3 | 16 | 8 | 4.9e-4 | 1.9e-3 | 8.1e-4 |
| 4 | 16 | 8 | 3.7e-4 | 1.6e-3 | 7.0e-4 |
| 5 | 32 | 9 | 2.4e-4 | 1.3e-3 | 3.1e-4 |
| 6 | 32 | 9 | 1.8e-4 | 1.3e-3 | 2.7e-4 |

## Where the rule falls short

- **States are not prepared equally well.** Sharing a bond dimension does not
  equalise the circuit error. Its 95th-to-5th percentile ratio across states
  at `N = 9` is 3 to 6 with scaled windows and 3 to 5 with fixed windows.
- **Crisis-era option calibrations break it.** At `N = 9`, `L = 8*sigma` and
  one layer, 66 % of the `option_2020` states exceed 5e-3, against 1.2 % of
  `option_2013` and none of the SPX panel. The worst five are from 20 March
  to 2 April 2020, with excess kurtosis between 22 and 55. `sigma` is
  inflated by the tails there, so the core of the density is under-resolved:
  the resolution constant correlates with excess kurtosis (Spearman 0.91).
- **The window centre matters at shallow depth.** On the 166-state alignment
  subset at `N = 9`, `L = 8*sigma`, shifting the centre by `0.25*sigma`
  lowers the one-layer end-to-end infidelity from 1.87e-3 to 1.11e-3. With
  four layers the change is small (3.05e-4 to 2.83e-4). Only two shifts, both
  in the positive direction, were tested.
- **`k` = 6 and 12 are worse than 4, 8 and 16.** One-layer circuit error at
  `N = 9` is 3.0e-3 against about 1.85e-3.

## Caveats

- Layers are the greedy, unoptimised construction in `MPS/circuit.py`.
- "Prepared well" means fidelity with the continuous `sqrt(p)`, not pricing
  error.
- The `option_2020` panel includes its three dates flagged degenerate.
- The 25 % threshold that selects `N` in the rule is a choice, set by
  `RULE_TOLERANCE` in `analyse_results.py`.

## Suggested next steps

1. Test whether optimising the layers after the greedy step lowers the depth
   floor, which is now the binding limit.
2. Try a tail-robust width in place of `sigma` for heavy-tailed states.
3. Scan the window centre more finely and in both directions.
