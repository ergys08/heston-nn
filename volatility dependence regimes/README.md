# Volatility dependence regimes

Tests whether location dependence and accumulated-variance fluctuations organise the entanglement structure of standardised Heston terminal log-return amplitude states. This is a matched-coordinate experiment, not a claim that variance information is literally encoded in a separate qubit register.

## Coordinates

For deterministic initial variance Y(0)=c, J = integral of Y over s in [0,1], M = integral of sqrt(Y) dBv, and independent standard normal Z,

R = -sqrt(d) J/2 + rho M + sqrt(1-rho^2) sqrt(J) Z.

Here a=kappa*T, b=xi^2/(2*kappa*theta), c=v0/theta, d=theta*T.

- eta = Var(J)/E[J]^2 measures relative fluctuations in the conditional variance scale.
- C_loc = Var(E[R|Y(1),J])/Var(R) = 1-(1-rho^2)E[J]/Var(R) measures the fraction of return variance attributable to conditional mean shifts.
- Var(R)=E[J]+d Var(J)/4-sqrt(d) rho Cov(M,J).

All these moments are computed exactly by a finite linear moment system (matrix exponential). They describe the untruncated classical distribution. No path sampling is needed. eta is a relative scale-fluctuation measure, not mutual information or the amount of variance that can be inferred from a particular return. At |rho|=1 the independent conditional variance vanishes, although eta can still be large.

For fixed a,c,d the code chooses b to match each target eta, then solves a quadratic equation for rho to match C_loc. Both admissible roots are retained, including cases where both have positive sign. Lower/upper label numerical root order, NOT the sign. Unattainable points and points beyond the configured b cap are explicitly recorded. The same derived grid is repeated across a,c,d slices, so rank spread at identical derived coordinates tests whether these two quantities suffice.

## Run locally

From the repository root, in your usual Python environment (NumPy, SciPy, Matplotlib and the existing repo MPS dependencies):

    python "volatility dependence regimes/test_coordinates.py"
    python "volatility dependence regimes/run_experiment.py" --name smoke --a 1 --eta-points 3 --loc-points 4 --eps 1e-3 1e-6

The smoke command has 24 candidate rows including both branches; some are intentionally infeasible.

Default experiment (2,142 candidate rows, not all feasible):

    python "volatility dependence regimes/run_experiment.py" --name baseline

Default a = 0.1, 1, 10; c=1; d=0.04; 17 log-spaced eta values from 0.001 to 10, 21 linear C_loc values from 0 to 0.99, both roots, b<=1000 and |rho|<=0.999. Eight qubits, symmetric [-6,6] standardised log-return grid. To compare more slices:

    python "volatility dependence regimes/run_experiment.py" --name initial_variance --a 0.1 1 10 --c 0.1 1 10 --eta-points 13 --loc-points 15
    python "volatility dependence regimes/run_experiment.py" --name drift --a 1 --d 0.000001 0.04 0.25 1 --eta-points 21 --loc-points 21
    python "volatility dependence regimes/run_experiment.py" --name resolution10 --a 1 --qubits 10 --eta-points 13 --loc-points 15

The existing Fourier state generator requires positive d. Use a small positive d for near-drift-free experiments; exact d=0 is tested in the analytical coordinate calculations only. Numerical inversion can fail for extreme parameters. The code does not silently substitute an approximate result.

Each run has a unique name. Use --help for configurable FFT budget, eta and location ranges, qubit count, fidelity tolerances, b cap, max cases, and --save-states. Run with --no-plots to skip plotting, and regenerate figures with:

    python "volatility dependence regimes/plot_results.py" baseline

## Output

All files are in this folder under results/<name>/:
- config.json: run settings
- results.jsonl: one flushed record per candidate (including infeasible and failed rows)
- results.csv: coordinates, dependence diagnostics, convergence diagnostics, full natural-cut Schmidt spectra, all TT-SVD fidelities, effective ranks, bottlenecks and classifications
- summary.json: status counts and elapsed time
- figures/: six-panel regime diagrams per slice and epsilon, plus pooled min/max/spread, successful sample count and bond-two success fraction
- matched_cells.json and correlations.json: descriptive comparison of matched cells and correlations
- states.npz: optional probability vectors and case IDs

An effective Schmidt rank is a necessary lower bound on natural-order global MPS capacity, whereas the TT-SVD cap is a constructive upper bound. Agreement certifies the minimum within numerical accuracy. For bond dimension two, a successful TT-SVD (or sum of discarded tails <= epsilon) proves sufficiency; a maximum discarded tail > epsilon proves insufficiency; otherwise the classification is undetermined. All refer to the discretised state, not an exact continuum distribution. Unique bottleneck uses the largest discarded weight at one below the maximum effective rank; cut 0 means no bottleneck at rank one. Strength is its fraction of the sum of those discarded weights. Ties select the first cut.

Grey cells mean no successful result (consult status for the reason). Pooled cells compare samples rather than implying a universal phase boundary. The pooled minimum and maximum can use different numbers of available roots; consult sample count. Correlations are descriptive and do not establish causation. No joint mutual information or conditional-expectation coupling C_J/C_Y is estimated by this experiment; the focus is the two proposed regime coordinates.

Results are intentionally not ignored by this folder so they can be committed locally if desired. Do not commit large states.npz files unless you intend to.
