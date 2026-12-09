"""Validation of the automated workflow in heston_workflow.py.

Run from the repository root:

    python "Claude phase transitions/workflow_validation.py"                 # full run
    python "Claude phase transitions/workflow_validation.py" --no-circuit    # register selection only
    python "Claude phase transitions/workflow_validation.py" --max-states 4 --output-dir "Claude phase transitions/smoke"

States (a stratified sample by default; --calibrated-stride 1 runs every calibration)
  calibrated     every 6th calibration of the three panels at T = 1, plus every
                 calibration whose excess kurtosis exceeds 15 (the difficult ones)
  maturity       every 40th calibration at T = 1/52, 1/12, 1/4, 2
  stress_box     Sobol points in a parameter box wider than every calibrated range
  stress_crisis  option_2020 calibrations with excess kurtosis > 15, vol-of-vol x1.5 and x2

Outputs (in --output-dir)
  workflow_states.csv      one row per state: parameters, sigma, Fisher width, density checks, status
  workflow_encoding.csv    one row per (state, N): best window and its exact encoding loss
  workflow_circuit.csv.gz  one row per (state, N, layers): greedy and optimised circuit error, end-to-end error
  workflow_run.json        settings, counts, timing

    python "Claude phase transitions/workflow_validation.py" --only-workflow

runs the shipped function heston_workflow.prepare_heston_state (N chosen
automatically) on every heavy-tailed calibration and every second other state,
for the presets in --presets, and writes workflow_end_to_end.csv.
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
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import heston_workflow as hw
from heston.build_distributions import read_calibrations
from sigma_delta_experiment import PANELS, fmt

STRESS_BOX = dict(v0=(1e-3, 1.0), kappa=(0.1, 30.0), theta=(1e-3, 0.4), xi=(0.01, 8.0), maturity=(1 / 52, 5.0))
STRESS_RHO = (-0.99, 0.99)


def build_states(args):
    states = []
    def add(group, label, params, maturity):
        states.append(dict(state_id=len(states), group=group, label=label, maturity=maturity, **params))
    heavy = set()                      # (panel, date) with excess kurtosis > 15 at T = 1, from the sigma/Delta run
    if (HERE / "states.csv").exists():
        with (HERE / "states.csv").open() as f:
            for row in csv.DictReader(f):
                if float(row["maturity"]) == 1.0 and row["status"] == "ok" and float(row["excess_kurtosis"]) > 15:
                    heavy.add((row["panel"], row["date"]))
    for panel in PANELS:
        samples = read_calibrations(HERE.parent / PANELS[panel])
        if args.max_states:
            samples = samples[:args.max_states]
        for i, (date, p) in enumerate(samples):
            params = dict(v0=p.v0, kappa=p.kappa, theta=p.theta, xi=p.xi, rho=p.rho)
            hard = (panel, date) in heavy
            if i % args.calibrated_stride == 0 or hard:
                add("calibrated", f"{panel}:{date}", dict(params, heavy_tailed=int(hard)), 1.0)
            if i % args.maturity_stride == 0:
                for t in (1 / 52, 1 / 12, 0.25, 2.0):
                    add("maturity", f"{panel}:{date}", params, t)
            if panel == "option_2020" and hard:
                for scale in (1.5, 2.0):
                    add("stress_crisis", f"{panel}:{date}:xi*{scale:g}", dict(params, xi=p.xi * scale), 1.0)
    n_box = args.stress_points if not args.max_states else min(args.stress_points, 4 * args.max_states)
    if n_box:
        u = qmc.Sobol(d=6, scramble=True, seed=20261209).random(n_box)
        keys = ["v0", "kappa", "theta", "xi", "maturity"]
        for j, row in enumerate(u):
            vals = {k: float(math.exp(math.log(lo) + row[i] * (math.log(hi) - math.log(lo)))) for i, (k, (lo, hi)) in enumerate((k, STRESS_BOX[k]) for k in keys)}
            rho = STRESS_RHO[0] + row[5] * (STRESS_RHO[1] - STRESS_RHO[0])
            add("stress_box", f"sobol:{j}", dict(v0=vals["v0"], kappa=vals["kappa"], theta=vals["theta"], xi=vals["xi"], rho=float(rho)), vals["maturity"])
    return states


def run_state(job):
    state, args = job
    meta = dict(state)
    enc_rows, circ_rows = [], []
    try:
        p = hw.HestonParameters(state["v0"], state["kappa"], state["theta"], state["xi"], state["rho"])
        meta["feller_ratio"] = 2 * p.kappa * p.theta / p.xi ** 2
        dens = hw.certified_density(p, state["maturity"], n_probe=args.n_max)
        wf = dens.fisher_width()
        meta.update(sigma=dens.exact_std, fisher_width=wf, fisher_over_sigma=wf / dens.exact_std,
                    skewness=dens.skew, excess_kurtosis=dens.exkurt, **dens.checks)
        registers = {}
        for n in range(args.n_min, args.n_max + 1):
            reg = hw.best_window(dens, n)
            registers[n] = reg
            enc_rows.append(dict(state_id=state["state_id"], n_qubits=n, tail=reg.tail, left=reg.left, right=reg.right,
                                 half_width_over_sigma=(reg.right - reg.left) / 2 / dens.exact_std,
                                 width_over_fisher=(reg.right - reg.left) / wf, truncation=reg.truncation,
                                 resolution=reg.resolution, encoding=reg.encoding,
                                 fisher_law=(reg.delta / wf) ** 2 / 48))
        for target in args.encoding_targets:
            meta[f"n_selected_{target:g}"] = next((n for n in registers if registers[n].encoding <= target), 0)
            meta[f"n_predicted_{target:g}"] = hw.predicted_qubits(dens, target)
        if not args.no_circuit:
            todo = [(n, "fixed") for n in args.fixed_n]
            if state["state_id"] % args.extra_stride == 0:
                todo += [(n, "extra") for n in args.extra_n]
            for n, kind in todo:
                reg = registers[n]
                psi = np.sqrt(reg.prob)
                for layers in args.layers:
                    start = time.time()
                    circuit, info = hw.optimise_circuit(psi, layers, max_evals=args.max_evals[min(layers, len(args.max_evals)) - 1])
                    phi = circuit.state(n)
                    two = [u for u in circuit.base if u.shape[0] == 4]
                    circ_rows.append(dict(state_id=state["state_id"], n_qubits=n, register=kind, layers=layers,
                                          encoding=reg.encoding, greedy_circuit=info["greedy_infid"], circuit=info["circuit_infid"],
                                          total=max(0.0, 1 - float(phi @ reg.s) ** 2), evals=info["evals"], converged=info["converged"],
                                          two_qubit_gates=len(two), min_det_two_qubit=min(float(np.linalg.det(u)) for u in two),
                                          seconds=round(time.time() - start, 2)))
        meta.update(status="ok", error="")
    except Exception as exc:
        meta.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:200])
    return meta, enc_rows, circ_rows


def run_workflow_state(job):
    state, args = job
    rows = []
    p = hw.HestonParameters(state["v0"], state["kappa"], state["theta"], state["xi"], state["rho"])
    for layers, target in args.preset_list:
        out = hw.prepare_heston_state(p, state["maturity"], layers=layers, total_target=target, n_max=args.n_max,
                                      max_evals=args.max_evals[min(layers, len(args.max_evals)) - 1])
        rows.append(dict(state_id=state["state_id"], group=state["group"], label=state["label"], heavy_tailed=state.get("heavy_tailed", 0),
                         layers_requested=layers, target=target, **out.summary()))
    return rows


def write(path, rows, gz=False):
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    opener = (lambda: gzip.open(path, "wt", newline="", encoding="utf-8")) if gz else (lambda: open(path, "w", newline="", encoding="utf-8"))
    with opener() as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k)) for k in cols})


def main(argv=None):
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("--output-dir", default=str(HERE))
    q.add_argument("--n-min", type=int, default=6)
    q.add_argument("--n-max", type=int, default=14)
    q.add_argument("--encoding-targets", nargs="+", type=float, default=[1e-3, 1e-4, 1e-5])
    q.add_argument("--fixed-n", nargs="+", type=int, default=[12], help="rigid register sizes for the circuit stage")
    q.add_argument("--extra-n", nargs="*", type=int, default=[10, 14], help="other sizes, on every --extra-stride-th state")
    q.add_argument("--extra-stride", type=int, default=16)
    q.add_argument("--layers", nargs="+", type=int, default=[1, 2, 3])
    q.add_argument("--max-evals", nargs="+", type=int, default=[200, 4000, 6000], help="optimiser budget for 1, 2, 3+ layers")
    q.add_argument("--calibrated-stride", type=int, default=6, help="1 = every calibration")
    q.add_argument("--maturity-stride", type=int, default=40)
    q.add_argument("--stress-points", type=int, default=128)
    q.add_argument("--max-states", type=int, default=0)
    q.add_argument("--no-circuit", action="store_true")
    q.add_argument("--only-workflow", action="store_true")
    q.add_argument("--presets", nargs="+", default=["2:1e-3", "3:1e-4"], help="layers:end-to-end target")
    q.add_argument("--workflow-stride", type=int, default=2)
    q.add_argument("--workers", type=int, default=8)
    args = q.parse_args(argv)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    states = build_states(args)
    if args.only_workflow:
        args.preset_list = [(int(a), float(b)) for a, b in (x.split(":") for x in args.presets)]
        pick = [s for s in states if s.get("heavy_tailed", 0) or s["state_id"] % args.workflow_stride == 0]
        print(f"{len(pick)} states, presets {args.preset_list}", flush=True)
        start, rows = time.monotonic(), []
        with Pool(args.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(run_workflow_state, [(s, args) for s in pick], chunksize=1), 1):
                rows.extend(r)
                if i % 25 == 0 or i == len(pick):
                    print(f"  {i}/{len(pick)} states, {time.monotonic() - start:.0f} s", flush=True)
        rows.sort(key=lambda r: (r["state_id"], r["layers"], r["target"]))
        write(out / "workflow_end_to_end.csv", rows)
        print(f"Wrote {len(rows)} rows to {out / 'workflow_end_to_end.csv'}")
        return
    print(f"{len(states)} states; circuit stage {'off' if args.no_circuit else f'N={args.fixed_n}, layers={args.layers}'}", flush=True)
    start = time.monotonic()
    metas, enc, circ = [], [], []
    with Pool(args.workers) as pool:
        for i, (m, e, c) in enumerate(pool.imap_unordered(run_state, [(s, args) for s in states], chunksize=1), 1):
            metas.append(m); enc.extend(e); circ.extend(c)
            if i % 25 == 0 or i == len(states):
                print(f"  {i}/{len(states)} states, {time.monotonic() - start:.0f} s", flush=True)
    metas.sort(key=lambda r: r["state_id"]); enc.sort(key=lambda r: (r["state_id"], r["n_qubits"]))
    circ.sort(key=lambda r: (r["state_id"], r["n_qubits"], r["layers"]))
    write(out / "workflow_states.csv", metas); write(out / "workflow_encoding.csv", enc)
    if not args.no_circuit:
        write(out / "workflow_circuit.csv.gz", circ, gz=True)
    counts = {}
    for m in metas:
        key = f"{m['group']}:{m['status']}"; counts[key] = counts.get(key, 0) + 1
    (out / "workflow_run.json").write_text(json.dumps(dict(settings={k: v for k, v in vars(args).items() if k != "output_dir"},
                                                           stress_box=STRESS_BOX, stress_rho=STRESS_RHO, states=len(metas), counts=counts,
                                                           encoding_rows=len(enc), circuit_rows=len(circ),
                                                           elapsed_seconds=round(time.monotonic() - start, 1)), indent=2) + "\n")
    print(f"Wrote results for {len(metas)} states to {out}: {counts}")


if __name__ == "__main__":
    main()
