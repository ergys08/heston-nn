"""Automated Heston state preparation on a fixed-depth MPS circuit.

Given Heston parameters and a maturity, this module

  1. inverts the density and certifies the inversion numerically,
  2. chooses the register (qubit number N and window [left, right]) by
     minimising the encoding loss, which is computed exactly before any
     circuit is built,
  3. optimises the gates of a rigid D-layer nearest-neighbour MPS circuit,
  4. returns the gates together with a certified error budget
     (truncation, resolution, circuit, end-to-end) and a pass/fail status.

Nothing is fitted to past calibrations: every decision is computed for the
state at hand.  Run from the repository root:

    python "Claude phase transitions/heston_workflow.py" --self-test
    python "Claude phase transitions/heston_workflow.py" --v0 0.04 --kappa 2 \
        --theta 0.04 --xi 0.5 --rho -0.7 --maturity 1 --layers 3

All fidelities are squared overlaps of sqrt-amplitudes.  "End-to-end" is
against the continuous sqrt(p(x)) on the whole real line, with the register
read as a piecewise-constant function on the window.
"""
import argparse
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from heston.distributions import HestonParameters
from regimes.states import moments, distance
from MPS.circuit import prepare_iterative_mps, apply_local_unitary
import sigma_delta_experiment as sde

TAIL_GRID = np.logspace(-2, -10, 33)      # candidate total tail masses left outside the window
N_MIN, N_MAX = 4, 14


# --------------------------------------------------------------------------
# 1. Certified density
# --------------------------------------------------------------------------
class CertifiedDensity(sde.Density):
    """Fourier-inverted density with quantiles and the Fisher width."""

    def __init__(self, p, maturity, n_fft, halfwidth):
        super().__init__(p, maturity, n_fft, halfwidth)
        self._cdf_grid = np.maximum.accumulate(np.clip(self.cdf(self.xe), 0.0, 1.0))

    def quantile(self, q):
        return float(np.interp(q, self._cdf_grid, self.xe))

    def window(self, tail):
        """Equal-tailed window leaving total probability `tail` outside."""
        return self.quantile(tail / 2), self.quantile(1 - tail / 2)

    def fisher_width(self, tail=1e-10):
        """1/sqrt(I), I = integral of p'(x)**2 / p(x): the length scale of sqrt(p).

        To leading order the resolution loss of a register with bin width
        Delta is (Delta / fisher_width)**2 / 48 for any smooth density.
        """
        lo, hi = self.window(tail)
        m = (self.x >= lo) & (self.x <= hi)
        root = np.sqrt(self.pdf)
        slope = (np.roll(root, -1) - np.roll(root, 1)) / (2 * self.dx)
        return 1.0 / math.sqrt(4.0 * float(np.sum(slope[m] ** 2) * self.dx))


def certified_density(p, maturity, *, n_fft=1 << 17, max_fft=1 << 22, fft_sigmas=64.0,
                      n_probe=N_MAX, numerical_tol=1e-9, moment_tol=2e-4):
    """Invert, then re-invert at doubled resolution and doubled domain.

    Accepts only if bin probabilities, retained mass and encoding loss of a
    narrow and a wide probe window agree to `numerical_tol`, and the numerical
    mean and standard deviation match the exact moments.  Raises
    ArithmeticError otherwise; nothing is silently approximated.
    """
    mean, std, _, _ = moments(p, maturity)
    n, width = n_fft, abs(mean) + fft_sigmas * std
    last = "No inversion attempted"
    while 2 * n <= max_fft:
        try:
            base = CertifiedDensity(p, maturity, n, width)
            fine = CertifiedDensity(p, maturity, 2 * n, width)
            wide = CertifiedDensity(p, maturity, 2 * n, 2 * width)
        except ArithmeticError as exc:
            last = str(exc)
            if "boundary" in last.lower():
                width *= 2
            n *= 2
            continue
        res = dom = 0.0
        for tail in (1e-2, 1e-8):
            left, right = base.window(tail)
            pb, kb, sb, _ = base.encode(n_probe, left, right)
            pf, kf, sf, _ = fine.encode(n_probe, left, right)
            pw, kw, sw, _ = wide.encode(n_probe, left, right)
            eb, ef, ew = (1 - float(np.sqrt(q) @ t) ** 2 for q, t in ((pb, sb), (pf, sf), (pw, sw)))
            res = max(res, distance(pb, pf), abs(kb - kf), abs(eb - ef))
            dom = max(dom, distance(pb, pw), abs(kb - kw), abs(eb - ew))
        moment = max(abs(base.mean - mean) / std, abs(base.std / std - 1))
        if max(res, dom) <= numerical_tol and moment <= moment_tol:
            base.checks = dict(fft_points=n, fft_halfwidth=width, fft_resolution_check=res,
                               fft_domain_check=dom, moment_error=moment)
            base.exact_mean, base.exact_std = mean, std
            return base
        last = f"resolution={res:.3g}, domain={dom:.3g}, moment={moment:.3g}"
        if dom > numerical_tol or moment > moment_tol:
            width *= 2
        n *= 2
    raise ArithmeticError(f"Density could not be certified: {last}")


# --------------------------------------------------------------------------
# 2. Register selection: N and the window, from the exact encoding loss
# --------------------------------------------------------------------------
@dataclass
class Register:
    n_qubits: int
    left: float
    right: float
    tail: float                    # probability left outside the window (target of the grid)
    truncation: float              # exact probability outside the window
    resolution: float              # loss from binning, inside the window
    encoding: float                # both: 1 - (1 - truncation)(1 - resolution)
    prob: np.ndarray = field(repr=False)
    s: np.ndarray = field(repr=False)

    @property
    def delta(self):
        return (self.right - self.left) / 2 ** self.n_qubits


def encode(dens, n_qubits, left, right, tail=float("nan")):
    prob, retained, s, _ = dens.encode(n_qubits, left, right)
    overlap = float(np.sqrt(prob) @ s)
    return Register(n_qubits, left, right, tail, max(0.0, 1 - retained),
                    max(0.0, 1 - overlap ** 2 / retained), max(0.0, 1 - overlap ** 2), prob, s)


def best_window(dens, n_qubits, tails=TAIL_GRID):
    """Window that minimises the exact encoding loss at a fixed qubit number."""
    best = None
    for tail in tails:
        reg = encode(dens, n_qubits, *dens.window(tail), tail=tail)
        if best is None or reg.encoding < best.encoding:
            best = reg
    return best


def select_register(dens, *, n_qubits=None, encoding_target=None, n_min=N_MIN, n_max=N_MAX):
    """Fixed N: best window.  Otherwise: smallest N whose best window meets the target."""
    if n_qubits is not None:
        return best_window(dens, n_qubits)
    if encoding_target is None:
        raise ValueError("Give either n_qubits or encoding_target")
    reg = None
    for n in range(n_min, n_max + 1):
        reg = best_window(dens, n)
        if reg.encoding <= encoding_target:
            break
    return reg


def predicted_qubits(dens, encoding_target):
    """Closed-form predictor of N from two density functionals (insight, not used to decide).

    Split the target equally: tail mass t = target/2 fixes the window width W;
    resolution (Delta/w_F)**2/48 = target/2 fixes Delta.  N = ceil(log2(W/Delta)).
    """
    left, right = dens.window(encoding_target / 2)
    delta = dens.fisher_width() * math.sqrt(48 * encoding_target / 2)
    return math.ceil(math.log2((right - left) / delta))


# --------------------------------------------------------------------------
# 3. Gate optimisation on a rigid D-layer circuit
# --------------------------------------------------------------------------
def _shape(n, qubits):
    """(high, d, low) such that state.reshape(high, d, low) exposes the gate's local index.

    Gates act on qubit j or on the neighbours (j, j+1); the local row index is
    bit(q_j) + 2*bit(q_{j+1}), as in MPS.circuit.apply_local_unitary.
    """
    j, k = qubits[0], len(qubits)
    if k == 2 and qubits[1] != j + 1:
        raise ValueError("Only nearest-neighbour two-qubit gates are supported")
    return 1 << (n - j - k), 1 << k, 1 << j


def _apply(state, u, qubits):
    """Same result as apply_local_unitary for these gates, without the transposes."""
    n = state.size.bit_length() - 1
    return (u @ state.reshape(_shape(n, qubits))).reshape(-1)


def _environment(ket, bra, qubits):
    """x with <bra| U |ket> = Tr(U x) for a gate U on `qubits`."""
    n = ket.size.bit_length() - 1
    shape = _shape(n, qubits)
    return np.tensordot(ket.reshape(shape), bra.reshape(shape), axes=([0, 2], [0, 2]))


def _skew_basis(d):
    out = []
    for a in range(d):
        for b in range(a + 1, d):
            e = np.zeros((d, d)); e[a, b], e[b, a] = 1.0, -1.0
            out.append(e)
    return out

_BASIS = {2: _skew_basis(2), 4: _skew_basis(4)}
_PAIRS = {d: [(a, b) for a in range(d) for b in range(a + 1, d)] for d in (2, 4)}


class Circuit:
    """Gates in forward application order; all real orthogonal, determinant +1."""

    def __init__(self, qubits, base):
        self.qubits = list(qubits)
        self.base = [np.array(u, dtype=float) for u in base]
        self.sizes = [len(_PAIRS[u.shape[0]]) for u in self.base]
        self.offsets = np.r_[0, np.cumsum(self.sizes)]

    @classmethod
    def greedy(cls, psi, layers):
        result = prepare_iterative_mps(psi, n_layers=layers)
        seq = [g for layer in reversed(result.layers) for g in layer.gates]
        return cls([g.qubits for g in seq], [g.unitary for g in seq]), 1.0 - result.fidelities[-1]

    def gates(self, theta=None):
        if theta is None:
            return self.base
        out = []
        for j, u in enumerate(self.base):
            d = u.shape[0]
            a = sum(t * e for t, e in zip(theta[self.offsets[j]:self.offsets[j + 1]], _BASIS[d]))
            out.append(u @ np.linalg.solve(np.eye(d) - a / 2, np.eye(d) + a / 2))
        return out

    def state(self, n_qubits, theta=None):
        phi = np.zeros(1 << n_qubits); phi[0] = 1.0
        for u, q in zip(self.gates(theta), self.qubits):
            phi = _apply(phi, u, q)
        return phi

    def value_and_gradient(self, theta, psi):
        """log-infidelity with the target and its gradient in the Cayley coordinates."""
        d_all = [u.shape[0] for u in self.base]
        cay, inv = [], []
        for j, u in enumerate(self.base):
            d = d_all[j]
            a = sum(t * e for t, e in zip(theta[self.offsets[j]:self.offsets[j + 1]], _BASIS[d]))
            s_ = np.linalg.inv(np.eye(d) - a / 2)
            inv.append(s_); cay.append(s_ @ (np.eye(d) + a / 2))
        gates = [u @ c for u, c in zip(self.base, cay)]
        forward = [np.zeros_like(psi)]; forward[0][0] = 1.0
        for u, q in zip(gates, self.qubits):
            forward.append(_apply(forward[-1], u, q))
        overlap = float(psi @ forward[-1])
        infid = max(1.0 - overlap ** 2, 1e-300)
        grad = np.zeros(len(theta))
        back = psi
        for j in reversed(range(len(gates))):
            x = _environment(forward[j], back, self.qubits[j])                          # overlap = Tr(U_j x)
            m = 0.5 * (np.eye(d_all[j]) + cay[j]) @ x @ self.base[j] @ inv[j]
            grad[self.offsets[j]:self.offsets[j + 1]] = [m[b, a] - m[a, b] for a, b in _PAIRS[d_all[j]]]
            back = _apply(back, gates[j].T, self.qubits[j])
        return math.log(infid), (-2.0 * overlap / infid) * grad

    def recentre(self, theta):
        self.base = self.gates(theta)


def optimise_circuit(psi, layers, *, max_evals=4000, round_evals=400, rel_stop=1e-3, floor=1e-13):
    """Greedy circuit, then L-BFGS over every gate; stops when a round gains < rel_stop."""
    circuit, greedy = Circuit.greedy(psi, layers)
    n = psi.size.bit_length() - 1
    infid = max(0.0, 1.0 - float(psi @ circuit.state(n)) ** 2)
    evals, converged = 0, False
    while evals < max_evals and infid > floor:
        res = minimize(circuit.value_and_gradient, np.zeros(circuit.offsets[-1]), args=(psi,), jac=True,
                       method="L-BFGS-B", options=dict(maxfun=min(round_evals, max_evals - evals), maxiter=round_evals,
                                                       maxcor=30, ftol=1e-14, gtol=1e-12))
        evals += res.nfev
        circuit.recentre(res.x)
        new = max(0.0, 1.0 - float(psi @ circuit.state(n)) ** 2)
        gain = infid - new
        infid = min(infid, new)
        if gain <= rel_stop * infid:
            converged = True
            break
    return circuit, dict(greedy_infid=greedy, circuit_infid=infid, evals=evals, converged=converged or infid <= floor)


# --------------------------------------------------------------------------
# 4. The workflow
# --------------------------------------------------------------------------
@dataclass
class Preparation:
    status: str                    # "ok", "target_missed" or "failed"
    reason: str
    n_qubits: int = 0
    left: float = float("nan")
    right: float = float("nan")
    layers: int = 0
    truncation: float = float("nan")
    resolution: float = float("nan")
    encoding: float = float("nan")
    circuit: float = float("nan")
    total: float = float("nan")
    greedy_circuit: float = float("nan")
    evals: int = 0
    converged: bool = False
    sigma: float = float("nan")
    fisher_width: float = float("nan")
    predicted_qubits: int = 0
    seconds: float = 0.0
    gates: list = field(default_factory=list, repr=False)       # [(qubits, 2x2 or 4x4 matrix)], forward order
    target: np.ndarray = field(default=None, repr=False)        # sqrt of the bin probabilities

    def summary(self):
        return {k: v for k, v in self.__dict__.items() if k not in ("gates", "target")}


def prepare_heston_state(p, maturity, *, layers=3, n_qubits=None, total_target=1e-4,
                         encoding_share=0.5, n_max=N_MAX, max_evals=4000):
    """Full workflow for one Heston state.

    n_qubits=None : smallest N whose encoding loss is within
                    encoding_share * total_target (at most n_max).
    n_qubits=N    : rigid register; only the window is chosen.
    """
    start = time.time()
    try:
        dens = certified_density(p, maturity, n_probe=max(n_max, n_qubits or 0))
    except Exception as exc:
        return Preparation("failed", f"density: {type(exc).__name__}: {exc}"[:200], seconds=time.time() - start)
    reg = select_register(dens, n_qubits=n_qubits, encoding_target=encoding_share * total_target, n_max=n_max)
    psi = np.sqrt(reg.prob)
    circuit, info = optimise_circuit(psi, layers, max_evals=max_evals)
    phi = circuit.state(reg.n_qubits)
    total = max(0.0, 1.0 - float(phi @ reg.s) ** 2)
    ok = total <= total_target
    reason = "" if ok else ("encoding loss above its share: more qubits needed" if reg.encoding > encoding_share * total_target
                            else "circuit error above its share: more layers needed")
    return Preparation("ok" if ok else "target_missed", reason, reg.n_qubits, reg.left, reg.right, layers,
                       reg.truncation, reg.resolution, reg.encoding, info["circuit_infid"], total, info["greedy_infid"],
                       info["evals"], info["converged"], dens.exact_std, dens.fisher_width(),
                       predicted_qubits(dens, encoding_share * total_target), time.time() - start,
                       list(zip(circuit.qubits, circuit.base)), psi)


# --------------------------------------------------------------------------
# Self-test and command line
# --------------------------------------------------------------------------
def self_test():
    from heston.build_distributions import read_calibrations
    date, p = read_calibrations(HERE.parent / sde.PANELS["option_2013"])[0]
    ok = True
    def check(name, cond, detail):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}: {detail}")
    dens = certified_density(p, 1.0)
    reg = best_window(dens, 10)
    psi = np.sqrt(reg.prob)
    # 1. Fast gate application equals the repository routine on every gate of a greedy circuit.
    circuit, greedy = Circuit.greedy(psi, 2)
    a = b = np.random.default_rng(1).standard_normal(psi.size)
    for u, q in zip(circuit.base, circuit.qubits):
        a, b = _apply(a, u, q), apply_local_unitary(b, u, q)
    check("fast gate application == MPS.circuit.apply_local_unitary", np.abs(a - b).max() < 1e-12, f"max diff {np.abs(a - b).max():.1e}")
    # 2. The circuit state reproduces the repository's prepared state and fidelity.
    res = prepare_iterative_mps(psi, n_layers=2)
    diff = np.abs(circuit.state(10) - res.prepare_statevector().real).max()
    check("greedy circuit state == prepare_iterative_mps", diff < 1e-12 and abs(greedy - (1 - res.fidelities[-1])) < 1e-12, f"max diff {diff:.1e}")
    # 3. Analytic gradient against finite differences.
    theta = 0.05 * np.random.default_rng(0).standard_normal(circuit.offsets[-1])
    _, grad = circuit.value_and_gradient(theta, psi)
    num = np.array([(circuit.value_and_gradient(theta + 1e-6 * e, psi)[0] - circuit.value_and_gradient(theta - 1e-6 * e, psi)[0]) / 2e-6
                    for e in np.eye(len(theta))[:10]])
    err = np.abs(num - grad[:10]).max() / np.abs(grad).max()
    check("gradient of log-infidelity", err < 1e-6, f"max relative error {err:.1e}")
    # 4. Optimisation never worsens the greedy circuit; gates stay orthogonal; two-qubit gates keep determinant +1.
    opt, info = optimise_circuit(psi, 2)
    orth = max(np.abs(u @ u.T - np.eye(u.shape[0])).max() for u in opt.base)
    dets = [np.linalg.det(u) for u in opt.base if u.shape[0] == 4]
    check("optimised circuit", info["circuit_infid"] <= greedy and orth < 1e-10 and min(dets) > 0,
          f"{greedy:.2e} -> {info['circuit_infid']:.2e}, orthogonality {orth:.1e}, min det {min(dets):.3f}")
    # 5. Fisher law for the resolution loss.
    law = (reg.delta / dens.fisher_width()) ** 2 / 48
    check("resolution loss == (Delta / Fisher width)**2 / 48", abs(reg.resolution / law - 1) < 0.02, f"{reg.resolution:.3e} vs {law:.3e}")
    # 6. Error budget: end-to-end = encoding + circuit to first order, and the status logic.
    out = prepare_heston_state(p, 1.0, layers=2, total_target=1e-3)
    check("end-to-end budget", abs(out.total / (out.encoding + out.circuit) - 1) < 0.02 and out.status == "ok",
          f"total {out.total:.3e} = encoding {out.encoding:.3e} + circuit {out.circuit:.3e}; N = {out.n_qubits}")
    print("Self-test", "passed" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None):
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("--self-test", action="store_true")
    for name in ("v0", "kappa", "theta", "xi", "rho"):
        q.add_argument(f"--{name}", type=float)
    q.add_argument("--maturity", type=float, default=1.0)
    q.add_argument("--layers", type=int, default=3)
    q.add_argument("--qubits", type=int, default=None, help="rigid register size; default: smallest N meeting the target")
    q.add_argument("--target", type=float, default=1e-4, help="end-to-end infidelity target")
    q.add_argument("--max-qubits", type=int, default=N_MAX)
    args = q.parse_args(argv)
    if args.self_test:
        return self_test()
    if None in (args.v0, args.kappa, args.theta, args.xi, args.rho):
        q.error("give --v0 --kappa --theta --xi --rho, or --self-test")
    out = prepare_heston_state(HestonParameters(args.v0, args.kappa, args.theta, args.xi, args.rho), args.maturity,
                               layers=args.layers, n_qubits=args.qubits, total_target=args.target, n_max=args.max_qubits)
    for key, value in out.summary().items():
        print(f"{key:18s} {value:.6g}" if isinstance(value, float) else f"{key:18s} {value}")
    return 0 if out.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
