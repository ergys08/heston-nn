"""Summarise the workflow validation.

Run from the repository root (needs numpy, pandas, matplotlib):

    python "Claude phase transitions/workflow_analysis.py"

Reads workflow_states.csv, workflow_encoding.csv and workflow_circuit.csv.gz in
this folder (or --input-dir) and writes workflow_numbers.json and
workflow_figure.png there.  Every number quoted in WORKFLOW.md is in
workflow_numbers.json.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
GROUPS = ["calibrated", "calibrated_heavy", "maturity", "stress_crisis", "stress_box"]
LABEL = {"calibrated": "calibrated, ordinary", "calibrated_heavy": "calibrated, heavy-tailed", "maturity": "other maturities",
         "stress_crisis": "amplified crisis", "stress_box": "random box"}
COLOR = {"calibrated": "#1b9e77", "calibrated_heavy": "#e7298a", "maturity": "#666666", "stress_crisis": "#7570b3", "stress_box": "#d95f02"}
FISHER_BINS = [0, 0.1, 0.3, 0.6, 1.01]


def split_heavy(df):
    """The sample over-represents heavy-tailed calibrations (all of them are kept), so report them separately."""
    heavy = df["heavy_tailed"].fillna(0) if "heavy_tailed" in df else 0
    df = df.copy()
    df.loc[(df.group == "calibrated") & (heavy == 1), "group"] = "calibrated_heavy"
    return df
THRESHOLDS = [1e-2, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5]
MAIN_N = 12


def q(x):
    return dict(n=int(len(x)), median=float(x.median()), p95=float(x.quantile(.95)), max=float(x.max()))


def analyse(S, E, C):
    out = {}
    ok = S[S.status == "ok"]
    out["states"] = {g: dict(total=int((S.group == g).sum()), certified=int(((S.group == g) & (S.status == "ok")).sum())) for g in GROUPS}
    out["failed"] = S[S.status != "ok"][["label", "v0", "kappa", "theta", "xi", "rho", "maturity", "error"]].to_dict("records")
    e = E.merge(ok[["state_id", "group"]], on="state_id")
    ratio = e.resolution / e.fisher_law

    # 1. Fisher law and Fisher width.
    out["fisher_law_ratio"] = {f"N>={n}": dict(min=float(ratio[e.n_qubits >= n].min()), p05=float(ratio[e.n_qubits >= n].quantile(.05)),
                                                median=float(ratio[e.n_qubits >= n].median()), max=float(ratio[e.n_qubits >= n].max())) for n in (8, 10, 12)}
    out["fisher_over_sigma"] = {g: dict(min=float(x.min()), median=float(x.median()), max=float(x.max())) for g, x in ok.groupby("group").fisher_over_sigma}

    # 2. Encoding loss of the best window, and qubits needed.
    out["encoding_by_n"] = {g: {int(n): q(x) for n, x in d.groupby("n_qubits").encoding} for g, d in e.groupby("group")}
    out["half_width_over_sigma_at_main_n"] = {g: q(x) for g, x in e[e.n_qubits == MAIN_N].groupby("group").half_width_over_sigma}
    out["qubits_needed"], out["predicted_minus_selected"] = {}, {}
    for col in [c for c in ok.columns if c.startswith("n_selected_")]:
        tg = col.replace("n_selected_", "")
        out["qubits_needed"][tg] = {g: {("not reached" if int(k) == 0 else int(k)): int(v) for k, v in x.value_counts().sort_index().items()} for g, x in ok.groupby("group")[col]}
        reached = ok[ok[col] > 0]
        out["predicted_minus_selected"][tg] = {int(k): int(v) for k, v in (reached[f"n_predicted_{tg}"] - reached[col]).value_counts().sort_index().items()}

    # 3. Circuit error with optimised gates at the main register.
    c = C.merge(ok[["state_id", "group", "fisher_over_sigma", "excess_kurtosis", "skewness"]], on="state_id")
    m = c[c.n_qubits == MAIN_N]
    out["circuit"], out["greedy_circuit"], out["total"], out["pass_rate"], out["converged_share"], out["seconds"] = {}, {}, {}, {}, {}, {}
    for D, d in m.groupby("layers"):
        key = f"D{int(D)}"
        out["circuit"][key] = {g: q(x) for g, x in d.groupby("group").circuit}
        out["greedy_circuit"][key] = {g: float(x.median()) for g, x in d.groupby("group").greedy_circuit}
        out["total"][key] = {g: q(x) for g, x in d.groupby("group").total}
        out["pass_rate"][key] = {g: {f"{t:g}": float((x <= t).mean()) for t in THRESHOLDS} for g, x in d.groupby("group").total}
        out["converged_share"][key] = float(d.converged.mean())
        out["seconds"][key] = dict(median=float(d.seconds.median()), max=float(d.seconds.max()))
    out["additivity_total_over_encoding_plus_circuit"] = dict(p05=float((m.total / (m.encoding + m.circuit)).quantile(.05)),
                                                              median=float((m.total / (m.encoding + m.circuit)).median()),
                                                              p95=float((m.total / (m.encoding + m.circuit)).quantile(.95)))
    out["min_det_two_qubit"] = float(C.min_det_two_qubit.min())
    hc = m.merge(S[["state_id", "label"]], on="state_id")
    out["circuit_by_fisher_over_sigma"] = {f"D{int(D)}": {str(b): q(x) for b, x in d.groupby(pd.cut(d.fisher_over_sigma, FISHER_BINS), observed=True).circuit}
                                           for D, d in m.groupby("layers")}
    out["worst_states"] = {f"D{int(D)}": d.nlargest(3, "total")[["label", "group", "encoding", "circuit", "total"]].to_dict("records")
                           for D, d in hc.merge(ok[["state_id", "group"]], on="state_id", suffixes=("", "_s")).groupby("layers")}

    # 4. Does the circuit error depend on N?  Paired comparison on the states run at other sizes.
    piv = c.pivot_table(index=["state_id", "layers"], columns="n_qubits", values="circuit")
    out["n_dependence"] = {}
    for other in [n for n in piv.columns if n != MAIN_N]:
        r = (piv[other] / piv[MAIN_N]).dropna()
        for D, x in r.groupby(level="layers"):
            out["n_dependence"][f"N{int(other)}/N{MAIN_N} D{int(D)}"] = dict(n=int(len(x)), p05=float(x.quantile(.05)), median=float(x.median()), p95=float(x.quantile(.95)))

    # 5. What predicts the circuit error?
    out["spearman_with_circuit"] = {}
    for D, d in m.groupby("layers"):
        out["spearman_with_circuit"][f"D{int(D)}"] = {k: float(d.circuit.corr(v, method="spearman")) for k, v in
                                                       (("fisher_over_sigma", d.fisher_over_sigma), ("excess_kurtosis", d.excess_kurtosis), ("abs_skewness", d.skewness.abs()))}
    return out, e, m


def end_to_end(W):
    """Summary of the shipped workflow function run with automatic N."""
    out = {}
    for (layers, target), d in W.groupby(["layers_requested", "target"]):
        key = f"{int(layers)} layers, target {target:g}"
        out[key] = {}
        for g, x in d.groupby("group"):
            done = x[x.status != "failed"]
            out[key][g] = dict(n=int(len(x)), ok=float((x.status == "ok").mean()), failed=int((x.status == "failed").sum()),
                               missed_encoding=int(x.reason.fillna("").str.startswith("encoding").sum()),
                               missed_circuit=int(x.reason.fillna("").str.startswith("circuit").sum()),
                               qubits=dict(min=int(done.n_qubits.min()), median=float(done.n_qubits.median()), max=int(done.n_qubits.max())),
                               total=q(done.total), within_1e_3=float((done.total <= 1e-3).mean()), within_3e_4=float((done.total <= 3e-4).mean()),
                               seconds=dict(median=float(x.seconds.median()), max=float(x.seconds.max())))
    return out


def figure(S, e, m, path):
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 6, "ytick.labelsize": 6,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "savefig.dpi": 300})
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8))
    fig.subplots_adjust(hspace=0.5, wspace=0.34, left=0.1, right=0.97, top=0.93, bottom=0.09)
    (a, b), (c, d) = axs
    rng = np.random.default_rng(0)

    x = e[e.n_qubits >= 8]
    for g in GROUPS:
        y = x[x.group == g]
        a.scatter(y.fisher_law, y.resolution, s=3, color=COLOR[g], alpha=0.5, lw=0, rasterized=True, label=LABEL[g])
    lim = [x.fisher_law.min() / 2, x.fisher_law.max() * 2]
    a.plot(lim, lim, color="k", lw=0.6, zorder=0)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(lim); a.set_ylim(lim)
    a.set_xlabel(r"predicted: $(\Delta/w_F)^2/48$"); a.set_ylabel("exact resolution loss")
    a.set_title("Resolution loss follows one law for every state", loc="left")
    a.legend(frameon=False, loc="upper left", markerscale=3, handletextpad=0.1)

    for g in GROUPS:
        y = e[e.group == g].groupby("n_qubits").encoding
        b.plot(y.median().index, y.median().values, color=COLOR[g], lw=1.6, marker="o", ms=2.5)
        b.plot(y.max().index, y.max().values, color=COLOR[g], lw=0.8, ls="--")
    b.plot([], [], color="0.3", lw=1.6, label="median"); b.plot([], [], color="0.3", lw=0.8, ls="--", label="worst state")
    b.set_yscale("log"); b.set_xlabel("qubits $N$ (window chosen automatically)"); b.set_ylabel("encoding loss")
    b.set_title("Encoding loss falls about 3.5x per qubit", loc="left"); b.legend(frameon=False, loc="lower left")

    layers = sorted(m.layers.unique())
    for i, D in enumerate(layers):
        for j, g in enumerate(GROUPS):
            y = m[(m.layers == D) & (m.group == g)].circuit.clip(lower=1e-9)
            if not len(y):
                continue
            pos = i + (j - (len(GROUPS) - 1) / 2) * 0.16
            c.scatter(pos + rng.uniform(-0.05, 0.05, len(y)), y, s=2, color=COLOR[g], alpha=0.45, lw=0, rasterized=True)
            c.plot([pos - 0.07, pos + 0.07], [y.median()] * 2, color="k", lw=1.2)
    c.set_yscale("log"); c.set_xticks(range(len(layers))); c.set_xticklabels([f"{int(D)} layer" + ("s" if D > 1 else "") for D in layers])
    c.set_ylabel("optimised circuit infidelity"); c.set_title(f"Circuit error falls steeply with depth ($N={MAIN_N}$)", loc="left")

    style = {2: "-", 3: "--", 1: ":"}
    grid = np.logspace(-7, -1, 200)
    for D in [D for D in layers if D > 1]:
        for g in GROUPS:
            y = m[(m.layers == D) & (m.group == g)].total.values
            if not len(y):
                continue
            d.plot(grid, [(y <= t).mean() for t in grid], color=COLOR[g], lw=1.4, ls=style[int(D)])
    for D in [D for D in layers if D > 1]:
        d.plot([], [], color="0.3", lw=1.4, ls=style[int(D)], label=f"{int(D)} layers")
    d.set_xscale("log"); d.set_ylim(0, 1.02); d.set_xlim(1e-7, 1e-1)
    d.set_xlabel(f"end-to-end infidelity target ($N={MAIN_N}$)"); d.set_ylabel("share of states meeting the target")
    d.set_title("Pass rate against the end-to-end target", loc="left"); d.legend(frameon=False, loc="upper left")
    for ax, letter in zip((a, b, c, d), "abcd"):
        ax.text(-0.17, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", default=str(HERE))
    args = p.parse_args(argv)
    src = Path(args.input_dir)
    S, E, C = pd.read_csv(src / "workflow_states.csv"), pd.read_csv(src / "workflow_encoding.csv"), pd.read_csv(src / "workflow_circuit.csv.gz")
    S = split_heavy(S)
    out, e, m = analyse(S, E, C)
    if (src / "workflow_end_to_end.csv").exists():
        W = pd.read_csv(src / "workflow_end_to_end.csv")
        out["end_to_end"] = end_to_end(split_heavy(W))
    (src / "workflow_numbers.json").write_text(json.dumps(out, indent=2) + "\n")
    figure(S, e, m, src / "workflow_figure.png")
    print("Wrote workflow_numbers.json and workflow_figure.png to", src)


if __name__ == "__main__":
    main()
