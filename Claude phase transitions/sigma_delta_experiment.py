"""Sigma/Delta experiment: joint choice of qubit number N and cutoff window L
for Heston sqrt-amplitude states prepared with a fixed number of MPS layers.

Run from the repository root:

    python "Claude phase transitions/sigma_delta_experiment.py" --self-test
    python "Claude phase transitions/sigma_delta_experiment.py"
    python "Claude phase transitions/sigma_delta_experiment.py" --max-states 3 \
        --output-dir "Claude phase transitions/smoke"

sigma is never fixed: it is the exact standard deviation of each Heston
log-return distribution (closed moment system in regimes.states.moments).
Only the register is managed: N qubits on the window [c-L, c+L], with bin
width Delta = 2L/2**N.  The control variable is sigma/Delta.

For every (state, N, L) the script records
  * how well the register can represent the density at all (window truncation
    and bin resolution, measured against the continuous sqrt-density),
  * the bond dimension the encoded state needs (Schmidt bound and TT-SVD),
  * what a FIXED circuit achieves: the repository's greedy iterative MPS
    construction with 1..D layers, both against the encoded target and
    end-to-end against the continuous density.

No analysis or plotting is done here.  Outputs (in --output-dir):
  results.csv.gz    one row per (state, N, window)
  states.csv        one row per Heston state, with numerical diagnostics
  run_summary.json  settings, counts and timing
"""
import argparse
import csv
import gzip
import json
import math
from multiprocessing import Pool
from pathlib import Path
import sys
import time

import numpy as np
from scipy.interpolate import CubicHermiteSpline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from heston.distributions import HestonParameters, heston_pdf, discretize_pdf
from heston.build_distributions import read_calibrations
from regimes.states import moments, distance
from MPS.mps_decomposition import decompose_state
from MPS.circuit import prepare_iterative_mps, apply_layer_adjoint

PANELS = {
    "option_2013": "heston/heston_params_2013.csv",
    "option_2020": "heston/heston_params_2020.csv",
    "spx_returns_2019_2020": "heston/SPX_generated_heston_params_2019_2020.csv",
}
EPS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)      # infidelity targets for chi(eps)
CHI_STORED = (1, 2, 3, 4, 5)              # TT-SVD infidelities written out
CHI_TOTAL = (2, 3, 4)                     # end-to-end infidelity written out


def tag(e):
    return format(e, ".12g")


# --------------------------------------------------------------------------
# Continuous density on a fine Fourier grid
# --------------------------------------------------------------------------
class Density:
    """Fourier-inverted density with cumulative integrals of p and sqrt(p)."""

    def __init__(self, p, maturity, n_fft, halfwidth):
        x, pdf, diag = heston_pdf(p, n_fft=n_fft, halfwidth=halfwidth,
                                  maturity=maturity, drift=0.0)
        dx = x[1] - x[0]
        total = float(pdf.sum() * dx)
        pdf = pdf / total
        # Same integrals as heston.discretize_pdf (periodic endpoint), but
        # fourth order instead of second: the trapezoid sum is corrected with
        # the end-point derivatives of each panel and evaluated between grid
        # points by cubic Hermite interpolation.  The end-to-end fidelity is
        # first-order sensitive to the sqrt(p) integrals, so the plain
        # trapezoid rule would leave an O(dx**2) bias there.
        self.xe = np.r_[x, x[-1] + dx]
        self.cdf = self._cumulative(pdf, dx)
        self.amp = self._cumulative(np.sqrt(pdf), dx)
        self.x, self.pdf, self.dx = x, pdf, dx
        self.n_fft, self.halfwidth, self.diag = n_fft, halfwidth, diag
        m = float(np.sum(x * self.pdf) * dx)
        v = float(np.sum((x - m) ** 2 * self.pdf) * dx)
        z = (x - m) / math.sqrt(v)
        self.mean, self.std = m, math.sqrt(v)
        self.skew = float(np.sum(z ** 3 * self.pdf) * dx)
        self.exkurt = float(np.sum(z ** 4 * self.pdf) * dx - 3)

    def _cumulative(self, f, dx):
        """Callable x -> integral of f from the left grid edge to x."""
        fe = np.r_[f, f[0]]
        slope = (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)   # periodic central difference
        se = np.r_[slope, slope[0]]
        panels = (fe[:-1] + fe[1:]) * dx / 2 - (se[1:] - se[:-1]) * dx ** 2 / 12
        return CubicHermiteSpline(self.xe, np.r_[0.0, np.cumsum(panels)], fe)

    def encode(self, n_qubits, left, right):
        """Bin probabilities and the continuous amplitude projected on the bins.

        prob[i] = P(bin i | window);  retained = P(window);
        s[i]    = integral over bin i of sqrt(p(x)) dx / sqrt(Delta).
        For any register state a (amplitudes on the 2**N bins, piecewise
        constant in x), |sum_i conj(a_i) s_i|**2 is its fidelity with the
        continuous sqrt-density on the whole real line.
        """
        if not (self.xe[0] < left < right < self.xe[-1]):
            raise ArithmeticError("Encoding window leaves the Fourier grid")
        edges = np.linspace(left, right, 2 ** n_qubits + 1)
        masses = np.maximum(np.diff(self.cdf(edges)), 0)
        retained = float(masses.sum())
        if not 0 < retained <= 1 + 1e-9:
            raise ArithmeticError("Invalid retained probability mass")
        delta = (right - left) / 2 ** n_qubits
        s = np.diff(self.amp(edges)) / math.sqrt(delta)
        return masses / retained, retained, s, edges


def build_density(p, maturity, mean, std, reach, args):
    """Invert with resolution and domain checks; fail explicitly if not met.

    reach = largest |x - mean| any encoding window needs.  The checks compare
    the finest-bin and the widest-window encodings between (n, w), (2n, w)
    and (2n, 2w): doubled resolution, then doubled domain at equal spacing.
    """
    n, width = args.n_fft, abs(mean) + max(args.fft_sigmas * std, 1.25 * reach)
    n_hi = args.qubits_max
    last = "No inversion attempted"
    while 2 * n <= args.max_fft:
        try:
            base = Density(p, maturity, n, width)
            fine = Density(p, maturity, 2 * n, width)
            wide = Density(p, maturity, 2 * n, 2 * width)
        except ArithmeticError as exc:
            last = str(exc)
            if "boundary" in last.lower():
                width *= 2
            n *= 2
            continue
        k_lo, k_hi = min(args.k), max(args.k)
        probes = [(mean - k_lo * std, mean + k_lo * std),
                  (mean - k_hi * std, mean + k_hi * std),
                  (mean - reach, mean + reach)]
        res = dom = 0.0
        for left, right in probes:
            pb, kb, sb, _ = base.encode(n_hi, left, right)
            pf, kf, sf, _ = fine.encode(n_hi, left, right)
            pw, kw, sw, _ = wide.encode(n_hi, left, right)
            eb, ef, ew = (1 - float(np.sqrt(q) @ t) ** 2
                          for q, t in ((pb, sb), (pf, sf), (pw, sw)))
            res = max(res, distance(pb, pf), abs(kb - kf), abs(eb - ef))
            dom = max(dom, distance(pb, pw), abs(kb - kw), abs(eb - ew))
        moment = max(abs(base.mean - mean) / std, abs(base.std / std - 1))
        if max(res, dom) <= args.numerical_tol and moment <= args.moment_tol:
            return base, dict(fft_points=n, fft_halfwidth=width,
                              fft_resolution_check=res, fft_domain_check=dom,
                              moment_error=moment)
        last = f"resolution={res:.3g}, domain={dom:.3g}, moment={moment:.3g}"
        if dom > args.numerical_tol or moment > args.moment_tol:
            width *= 2
        n *= 2
    raise ArithmeticError(f"FFT convergence budget exhausted: {last}")


# --------------------------------------------------------------------------
# Bond dimension and fixed-depth circuit diagnostics for one encoded state
# --------------------------------------------------------------------------
def analyse(prob, s, layers):
    psi = np.sqrt(prob)
    n = psi.size.bit_length() - 1
    max_rank = 1 << (n // 2)
    out = {}

    # Schmidt spectra at the n-1 contiguous cuts: lower bound on any MPS.
    tails = np.zeros((max_rank + 1, n - 1))
    entropy = np.zeros(n - 1)
    for k in range(1, n):
        lam = np.linalg.svd(psi.reshape(1 << k, -1), compute_uv=False) ** 2
        lam = lam / lam.sum()
        cs = np.r_[0.0, np.cumsum(lam)]
        for m in range(1, max_rank + 1):
            tails[m, k - 1] = max(0.0, 1.0 - cs[min(m, len(lam))])
        nz = lam[lam > 0]
        entropy[k - 1] = float(-(nz * np.log2(nz)).sum())
    lower = tails.max(axis=1)                     # lower[m]: best possible at chi=m
    out["entropy_max_bits"] = float(entropy.max())
    out["entropy_max_cut"] = int(entropy.argmax()) + 1

    # TT-SVD (constructive) infidelities and end-to-end fidelity at fixed chi.
    tt = {}
    def tt_run(m):
        if m not in tt:
            if m >= max_rank:
                tt[m] = (0.0, psi)
            else:
                d = decompose_state(psi, max_bond=m)
                tt[m] = (max(0.0, 1.0 - d.fidelity), d.to_statevector())
        return tt[m]
    for m in CHI_STORED:
        out[f"tt_infid_chi{m}"] = tt_run(m)[0]
    for m in CHI_TOTAL:
        vec = tt_run(m)[1]
        out[f"total_infid_chi{m}"] = max(0.0, 1.0 - abs(np.vdot(vec, s)) ** 2)
    for e in EPS:
        out[f"chi_schmidt_{tag(e)}"] = next(m for m in range(1, max_rank + 1) if lower[m] <= e)
        out[f"chi_tt_{tag(e)}"] = next(m for m in range(1, max_rank + 1) if tt_run(m)[0] <= e)

    # Fixed circuit: greedy iterative MPS layers (MPS.circuit).  The prepared
    # state after d layers is U_1...U_d|0>, so its overlap with any vector v
    # is the |0...0> component of U_d^dagger...U_1^dagger v.
    result = prepare_iterative_mps(psi, n_layers=layers)
    v = s.astype(complex)
    for d, (layer, fid) in enumerate(zip(result.layers, result.fidelities), 1):
        v = apply_layer_adjoint(v, layer)
        out[f"layer_infid_D{d}"] = max(0.0, 1.0 - fid)
        out[f"total_infid_D{d}"] = max(0.0, 1.0 - abs(v[0]) ** 2)
    return out


def window_row(dens, mean, std, n_qubits, mode, half, offset, layers):
    centre = mean + offset * std
    prob, retained, s, edges = dens.encode(n_qubits, centre - half, centre + half)
    delta = 2 * half / 2 ** n_qubits
    overlap = float(np.sqrt(prob) @ s)            # encoded target vs continuous density
    mid = (edges[:-1] + edges[1:]) / 2
    m_enc = float(prob @ mid)
    s_enc = math.sqrt(max(0.0, float(prob @ (mid - m_enc) ** 2)))
    row = dict(n_qubits=n_qubits, window_mode=mode, k=half / std, L=half,
               offset_sigma=offset, delta=delta, sigma_over_delta=std / delta,
               retained_mass=retained, domain_infid=max(0.0, 1 - retained),
               resolution_infid=max(0.0, 1 - overlap ** 2 / retained),
               encoding_infid=max(0.0, 1 - overlap ** 2),
               encoded_std_ratio=s_enc / std, encoded_mean_shift_sigma=(m_enc - mean) / std)
    row.update(analyse(prob, s, layers))
    return row


# --------------------------------------------------------------------------
# One Heston state: all (N, L) windows
# --------------------------------------------------------------------------
def run_state(job):
    args = job["args"]
    p = HestonParameters(**job["params"])
    meta = dict(state_id=job["state_id"], panel=job["panel"], date=job["date"],
                maturity=job["maturity"], **job["params"],
                feller_ratio=2 * p.kappa * p.theta / p.xi ** 2,
                alignment_block=int(job["alignment"]), maturity_block=int(job["maturity_block"]))
    try:
        mean, std, mean_iv, var_iv = moments(p, job["maturity"])
        meta.update(mean=mean, sigma=std, sqrt_mean_integrated_variance=math.sqrt(mean_iv))
        reach_scaled = (max(args.k) + max([0.0] + [abs(o) for o in args.offsets])) * std
        reach = max(reach_scaled, max(args.abs_cutoffs, default=0.0))
        dens, checks = build_density(p, job["maturity"], mean, std, reach, args)
        meta.update(sigma_fft=dens.std, skewness=dens.skew, excess_kurtosis=dens.exkurt, **checks)
        rows = []
        qubits = range(args.qubits_min, args.qubits_max + 1)
        def add(block, mode, half, offset):
            for n in qubits:
                r = window_row(dens, mean, std, n, mode, half, offset, args.layers)
                rows.append(dict(state_id=job["state_id"], block=block, **r))
        if job["maturity_block"]:
            for k in args.k:
                add("maturity", "scaled", k * std, 0.0)
        else:
            for k in args.k:
                add("main", "scaled", k * std, 0.0)
            for cutoff in args.abs_cutoffs:
                add("absolute", "absolute", cutoff, 0.0)
            if job["alignment"]:
                for offset in args.offsets:
                    for k in args.k:
                        add("alignment", "scaled", k * std, offset)
        meta.update(status="ok", error="")
        return meta, rows
    except Exception as exc:                       # recorded, never substituted
        meta.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:200])
        return meta, []


def build_jobs(args):
    jobs, sid = [], 0
    for panel in args.panels:
        samples = read_calibrations(ROOT / PANELS[panel])
        if args.max_states:
            samples = samples[:args.max_states]
        for i, (date, p) in enumerate(samples):
            params = dict(v0=p.v0, kappa=p.kappa, theta=p.theta, xi=p.xi, rho=p.rho)
            jobs.append(dict(state_id=sid, panel=panel, date=date, maturity=args.maturity,
                             params=params, alignment=(i % args.alignment_stride == 0),
                             maturity_block=False, args=args)); sid += 1
            if i % args.maturity_stride == 0:
                for t in args.extra_maturities:
                    jobs.append(dict(state_id=sid, panel=panel, date=date, maturity=t,
                                     params=params, alignment=False, maturity_block=True,
                                     args=args)); sid += 1
    return jobs


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return format(float(v), ".6g")
    return v


def write_csv(stream, rows):
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(stream, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: fmt(r.get(k)) for k in cols})


def run(args):
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(args)
    print(f"{len(jobs)} Heston states, qubits {args.qubits_min}..{args.qubits_max}, "
          f"k = L/sigma in {args.k}, {args.layers} layers, {args.workers} workers", flush=True)
    start = time.monotonic()
    metas, rows = [], []
    with Pool(args.workers) as pool:
        for i, (meta, r) in enumerate(pool.imap_unordered(run_state, jobs, chunksize=2), 1):
            metas.append(meta); rows.extend(r)
            if i % 100 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} states, {len(rows)} rows, "
                      f"{time.monotonic() - start:.0f} s", flush=True)
    metas.sort(key=lambda m: m["state_id"])
    rows.sort(key=lambda r: (r["state_id"], r["block"], r["window_mode"], r["k"],
                             r["offset_sigma"], r["n_qubits"]))
    with (out / "states.csv").open("w", newline="", encoding="utf-8") as f:
        write_csv(f, metas)
    with gzip.open(out / "results.csv.gz", "wt", newline="", encoding="utf-8") as f:
        write_csv(f, rows)
    counts = {}
    for m in metas:
        counts[m["status"]] = counts.get(m["status"], 0) + 1
    summary = dict(settings={k: v for k, v in vars(args).items() if k not in ("output_dir", "self_test")},
                   eps=list(EPS), panels={k: PANELS[k] for k in args.panels},
                   states=len(metas), status_counts=counts, result_rows=len(rows),
                   elapsed_seconds=round(time.monotonic() - start, 1))
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {len(rows)} rows for {counts.get('ok', 0)} states "
          f"({counts.get('failed', 0)} failed) to {out}")


# --------------------------------------------------------------------------
# Self-test: identities the experiment relies on
# --------------------------------------------------------------------------
def self_test(args):
    date, p = read_calibrations(ROOT / PANELS["option_2013"])[0]
    mean, std, _, _ = moments(p, 1.0)
    dens, checks = build_density(p, 1.0, mean, std, 2.5, args)
    ok = True
    def check(name, cond, detail):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}: {detail}")

    # 1. Bin probabilities equal the repository discretiser on the same window.
    _, _, ref, keep = discretize_pdf(dens.x, dens.pdf, n_qubits=8, cutoff=2.5)
    prob, retained, s, _ = dens.encode(8, -2.5, 2.5)
    check("bins match heston.discretize_pdf (to its O(dx**2) error)",
          distance(prob, ref) < 1e-12 and abs(keep - retained) < 1e-8,
          f"max |dp| = {np.abs(prob - ref).max():.1e}, state infidelity = {distance(prob, ref):.1e}")
    # 2. Scaled windows give sigma/Delta = 2**(N-1)/k for every state.
    r = window_row(dens, mean, std, 8, "scaled", 4 * std, 0.0, 2)
    check("sigma/Delta = 2**(N-1)/k", abs(r["sigma_over_delta"] - 2 ** 7 / 4) < 1e-9, f"{r['sigma_over_delta']:.6f} vs 32")
    # 3. One layer is the chi=2 TT-SVD truncation.
    check("one layer == chi=2 truncation", abs(r["layer_infid_D1"] - r["tt_infid_chi2"]) < 1e-12,
          f"{r['layer_infid_D1']:.3e} vs {r['tt_infid_chi2']:.3e}")
    # 4. Adjoint shortcut for the end-to-end overlap equals the explicit circuit state.
    prob, retained, s, _ = dens.encode(8, mean - 4 * std, mean + 4 * std)
    res = prepare_iterative_mps(np.sqrt(prob), n_layers=2)
    explicit = 1 - abs(np.vdot(res.prepare_statevector(), s)) ** 2
    check("end-to-end overlap via adjoint layers", abs(explicit - r["total_infid_D2"]) < 1e-12,
          f"{explicit:.6e} vs {r['total_infid_D2']:.6e}")
    # 5. Encoding fidelity cannot exceed the retained mass; exact circuit => total = encoding.
    check("encoding fidelity <= retained mass", 1 - r["encoding_infid"] <= r["retained_mass"] + 1e-12,
          f"{1 - r['encoding_infid']:.8f} <= {r['retained_mass']:.8f}")
    r3 = window_row(dens, mean, std, 3, "scaled", 4 * std, 0.0, 2)
    check("exact circuit: total == encoding", abs(r3["total_infid_chi2"] - r3["encoding_infid"]) < 1e-12,
          f"{r3['total_infid_chi2']:.6e} vs {r3['encoding_infid']:.6e}")
    # 6. Resolution error falls ~4x per added qubit (second-order in bin width).
    a = window_row(dens, mean, std, 9, "scaled", 4 * std, 0.0, 1)["resolution_infid"]
    b = window_row(dens, mean, std, 10, "scaled", 4 * std, 0.0, 1)["resolution_infid"]
    check("resolution infidelity ~ Delta**2", 3.5 < a / b < 4.5, f"ratio N=9/N=10 = {a / b:.3f}")
    check("FFT checks within tolerance", max(checks["fft_resolution_check"], checks["fft_domain_check"]) <= args.numerical_tol,
          f"resolution {checks['fft_resolution_check']:.1e}, domain {checks['fft_domain_check']:.1e}")
    print("Self-test", "passed" if ok else "FAILED")
    return 0 if ok else 1


def parser():
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("--output-dir", default=str(HERE))
    q.add_argument("--panels", nargs="+", default=list(PANELS), choices=list(PANELS))
    q.add_argument("--maturity", type=float, default=1.0)
    q.add_argument("--extra-maturities", nargs="*", type=float, default=[1 / 52, 1 / 12, 0.25, 2.0])
    q.add_argument("--maturity-stride", type=int, default=10,
                   help="every this-many-th calibration is repeated at the extra maturities")
    q.add_argument("--qubits-min", type=int, default=3)
    q.add_argument("--qubits-max", type=int, default=11)
    q.add_argument("--k", nargs="+", type=float, default=[2, 3, 4, 5, 6, 8, 12, 16],
                   help="window half-widths in units of sigma (L = k*sigma)")
    q.add_argument("--abs-cutoffs", nargs="*", type=float, default=[1.0, 2.5],
                   help="fixed raw log-return half-widths L, centred on the mean")
    q.add_argument("--offsets", nargs="*", type=float, default=[0.25, 0.5],
                   help="extra window-centre offsets in units of sigma (alignment block)")
    q.add_argument("--alignment-stride", type=int, default=5,
                   help="every this-many-th calibration gets the offset windows")
    q.add_argument("--layers", type=int, default=6)
    q.add_argument("--n-fft", type=int, default=1 << 17)
    q.add_argument("--max-fft", type=int, default=1 << 22)
    q.add_argument("--fft-sigmas", type=float, default=40.0)
    q.add_argument("--numerical-tol", type=float, default=1e-9)
    q.add_argument("--moment-tol", type=float, default=2e-4)
    q.add_argument("--max-states", type=int, default=0, help="first calibrations per panel (0 = all)")
    q.add_argument("--workers", type=int, default=8)
    q.add_argument("--self-test", action="store_true")
    return q


def main(argv=None):
    args = parser().parse_args(argv)
    if not 2 <= args.qubits_min <= args.qubits_max <= 14:
        raise ValueError("Qubits must satisfy 2 <= min <= max <= 14")
    if args.layers < 1 or min(args.k) <= 0 or args.maturity <= 0:
        raise ValueError("Bad layers, k or maturity")
    if args.self_test:
        return self_test(args)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
