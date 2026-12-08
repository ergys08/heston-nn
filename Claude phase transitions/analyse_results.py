"""Analysis of the sigma/Delta experiment results.

Run from the repository root (needs numpy, pandas and matplotlib):

    python "Claude phase transitions/analyse_results.py"

Reads results.csv.gz and states.csv in this folder and writes, next to them,
  analysis_rule_by_depth.csv   the (N, L) rule for 1..6 layers
  analysis_numbers.json        every number quoted in ANALYSIS.md
  analysis_figure.png          four-panel summary figure
Nothing is recomputed from the Heston model; this only summarises the results.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EPS = ["0.01", "0.001", "0.0001", "1e-05", "1e-06"]
LAYERS = range(1, 7)
RULE_TOLERANCE = 1.25        # accept the smallest N whose median is within this factor of the best
OUTLIER_LEVEL = 5e-3         # one-layer end-to-end infidelity counted as an outlier
RATIO_BINS = [0, 0.3, 0.6, 1, 2, 4, 8, 16, 64, 2000]
RATIO_LABELS = ["<=0.3", "0.3-0.6", "0.6-1", "1-2", "2-4", "4-8", "8-16", "16-64", ">64"]


def load():
    r = pd.read_csv(HERE / "results.csv.gz")
    s = pd.read_csv(HERE / "states.csv")
    d = r.merge(s[["state_id", "panel", "date", "maturity", "sigma", "excess_kurtosis"]], on="state_id")
    main = d[d.block == "main"].copy()
    main["ratio"] = 2.0 ** (main.n_qubits - 1) / main.k          # exact sigma/Delta for scaled windows
    main["ratio_bin"] = pd.cut(main.ratio, RATIO_BINS, labels=RATIO_LABELS)
    return d, s, main, d[d.block == "absolute"]


def quantiles(x):
    return dict(p05=float(x.quantile(.05)), median=float(x.median()), p95=float(x.quantile(.95)), max=float(x.max()))


def modal_share(x):
    vc = x.value_counts()
    return dict(modal_chi=int(vc.index[0]), share=float(vc.iloc[0] / len(x)))


def chi_versus_ratio(main):
    out = {}
    for e in ("1e-06", "0.0001", "0.01"):
        t = pd.crosstab(main.ratio_bin, main[f"chi_tt_{e}"], normalize="index")
        out[e] = {str(b): {int(c): round(float(v), 4) for c, v in row.items()} for b, row in t.iterrows()}
    out["max_chi_tt_1e-06"] = int(main["chi_tt_1e-06"].max())
    return out


def rule_table(main, ab):
    rows = []
    for D in LAYERS:
        col = f"total_infid_D{D}"
        med = main.groupby(["n_qubits", "k"])[col].median()
        good = med[med <= RULE_TOLERANCE * med.min()]
        n = int(good.index.get_level_values(0).min())
        k = float(good.xs(n, level=0).idxmin())
        g = main[(main.n_qubits == n) & (main.k == k)]
        fixed = ab[(ab.n_qubits == n) & (ab.L == 2.5)][col]
        rows.append(dict(layers=D, n_qubits=n, k=k, sigma_over_delta=2 ** (n - 1) / k,
                         median_total=g[col].median(), p95_total=g[col].quantile(.95), worst_total=g[col].max(),
                         median_truncation=g.domain_infid.median(), median_resolution=g.resolution_infid.median(),
                         median_circuit=g[f"layer_infid_D{D}"].median(),
                         best_median_in_scan=med.min(), best_n=int(med.idxmin()[0]), best_k=float(med.idxmin()[1]),
                         fixed_L2p5_same_n_median=fixed.median(), fixed_L2p5_same_n_p95=fixed.quantile(.95),
                         two_qubit_blocks=(n - 1) * D))
    return pd.DataFrame(rows)


def analyse(d, s, main, ab):
    out = {"n_states_main": int(main.state_id.nunique()), "rows": int(len(d))}
    out["chi_versus_ratio"] = chi_versus_ratio(main)

    # Uniformity of bond dimension across states.
    out["uniformity_scaled_k8"] = {f"N={n}": {e: modal_share(main[(main.n_qubits == n) & (main.k == 8)][f"chi_tt_{e}"]) for e in EPS}
                                   for n in (6, 7, 8, 9)}
    out["uniformity_fixed_L2p5"] = {f"N={n}": {e: modal_share(ab[(ab.n_qubits == n) & (ab.L == 2.5)][f"chi_tt_{e}"]) for e in EPS}
                                    for n in (6, 8)}

    # Error budget.
    m8 = main[main.n_qubits == 8]
    out["truncation_by_k"] = {f"{k:g}": quantiles(g.domain_infid) for k, g in m8.groupby("k")}
    fine = main[main.n_qubits >= 7]
    out["resolution_constant"] = quantiles(fine.resolution_infid * fine.sigma_over_delta ** 2)
    out["one_layer_L8sigma_median_total_by_ratio"] = {f"{2 ** (n - 1) / 8:g}": float(g.total_infid_D1.median())
                                                      for n, g in main[main.k == 8].groupby("n_qubits")}
    out["circuit_error_by_k_at_N9"] = {f"D{D}": {f"{k:g}": float(g[f"layer_infid_D{D}"].median())
                                                 for k, g in main[main.n_qubits == 9].groupby("k")} for D in (1, 2, 4)}

    rule = rule_table(main, ab)
    out["rule_by_panel"] = {}
    for _, rr in rule.iterrows():
        g = main[(main.n_qubits == rr.n_qubits) & (main.k == rr.k)]
        out["rule_by_panel"][f"D{int(rr.layers)}"] = {p: quantiles(x[f"total_infid_D{int(rr.layers)}"]) for p, x in g.groupby("panel")}

    # Spread of the circuit error across states: scaled versus fixed windows.
    n9 = main[main.n_qubits == 9]
    out["circuit_error_spread_N9"] = {}
    for D in (1, 2, 4):
        c = f"layer_infid_D{D}"
        e = {f"scaled k={k:g}": float(g[c].quantile(.95) / g[c].quantile(.05)) for k, g in n9[n9.k >= 4].groupby("k")}
        e.update({f"fixed L={L:g}": float(g[c].quantile(.95) / g[c].quantile(.05)) for L, g in ab[ab.n_qubits == 9].groupby("L")})
        out["circuit_error_spread_N9"][f"D{D}"] = e

    # Outliers at (N=9, L=8 sigma), one layer.
    x = main[(main.n_qubits == 9) & (main.k == 8)]
    out["outliers"] = dict(level=OUTLIER_LEVEL, share_all=float((x.total_infid_D1 > OUTLIER_LEVEL).mean()),
                           share_by_panel={p: float((g.total_infid_D1 > OUTLIER_LEVEL).mean()) for p, g in x.groupby("panel")},
                           spearman_kurtosis_resolution_constant=float((x.resolution_infid * x.sigma_over_delta ** 2).corr(x.excess_kurtosis, method="spearman")),
                           median_excess_kurtosis_by_panel={p: float(g.excess_kurtosis.median()) for p, g in x.groupby("panel")},
                           worst_five=x.nlargest(5, "total_infid_D1")[["panel", "date", "excess_kurtosis", "layer_infid_D1", "total_infid_D1"]].to_dict("records"))

    # Window-centre offsets (alignment block), same states with offset 0 from the main block.
    al = d[d.block == "alignment"]
    both = pd.concat([main[main.state_id.isin(al.state_id.unique())], al])
    b9 = both[both.n_qubits == 9]
    out["alignment"] = dict(n_states=int(al.state_id.nunique()),
                            median_total_k8={f"D{D}": {f"{o:g}": float(g[f"total_infid_D{D}"].median()) for o, g in b9[b9.k == 8].groupby("offset_sigma")} for D in (1, 2, 4)})

    # Maturities: same (panel, date) at T = 1 and at the extra maturities.
    pairs = s[s.maturity_block == 1][["panel", "date"]].drop_duplicates()
    ids = s.merge(pairs, on=["panel", "date"]).state_id
    mt = d[d.state_id.isin(ids) & d.block.isin(["main", "maturity"]) & (d.n_qubits == 9) & (d.k == 8)]
    mat = mt.groupby(mt.maturity.round(4)).agg(
        n=("state_id", "nunique"), sigma=("sigma", "median"),
        D1_p05=("total_infid_D1", lambda v: v.quantile(.05)), D1_median=("total_infid_D1", "median"), D1_p95=("total_infid_D1", lambda v: v.quantile(.95)),
        D4_p05=("total_infid_D4", lambda v: v.quantile(.05)), D4_median=("total_infid_D4", "median"), D4_p95=("total_infid_D4", lambda v: v.quantile(.95)),
        chi4_share=("chi_tt_1e-06", lambda v: (v == 4).mean()))
    mat["ratio_at_fixed_L2p5_N8"] = mat.sigma / (5 / 256)
    out["maturity"] = {f"{t:g}": {k: float(v) for k, v in row.items()} for t, row in mat.iterrows()}
    return out, rule, mat


def figure(main, rule, mat, path):
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 6, "ytick.labelsize": 6,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "savefig.dpi": 300})
    chi_col = {2: "#fee6ce", 3: "#fdae6b", 4: "#e6550d", 5: "#7f2704"}
    depth_col = {1: "#08306b", 2: "#2171b5", 4: "#6baed6"}
    panel_col = {"option_2013": "#1b9e77", "option_2020": "#7570b3", "spx_returns_2019_2020": "#666666"}
    panel_lab = {"option_2013": "options 2013", "option_2020": "options 2020", "spx_returns_2019_2020": "SPX returns 2019-20"}
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8))
    fig.subplots_adjust(hspace=0.55, wspace=0.34, left=0.09, right=0.97, top=0.93, bottom=0.09)
    (a, b), (c, e) = axs

    t = pd.crosstab(main.ratio_bin, main["chi_tt_1e-06"], normalize="index")
    bottom = np.zeros(len(t))
    for chi in (2, 3, 4, 5):
        v = t[chi].values if chi in t else np.zeros(len(t))
        a.bar(range(len(t)), v, bottom=bottom, color=chi_col[chi], width=0.8, edgecolor="w", lw=0.3)
        bottom += v
    a.set_xticks(range(len(t)))
    a.set_xticklabels([x.replace("<=", "\u2264").replace("-", "\u2013") for x in RATIO_LABELS], rotation=40, ha="right")
    a.set_ylim(0, 1); a.set_ylabel("share of states"); a.set_xlabel(r"return std / bin width, $\sigma/\Delta$")
    for x, y, txt, col in ((0, .5, r"$\chi=2$", "k"), (2, .76, r"$\chi=3$", "k"), (6, .5, r"$\chi=4$", "w")):
        a.text(x, y, txt, ha="center", va="center", rotation=90, color=col)
    a.set_title(r"Bond dimension rises with $\sigma/\Delta$, then levels off", loc="left")

    g = main[main.k == 8].groupby("n_qubits").agg(ratio=("ratio", "first"), res=("resolution_infid", "median"), dom=("domain_infid", "median"),
                                                 **{f"t{D}": (f"total_infid_D{D}", "median") for D in (1, 2, 4)})
    b.plot(g.ratio, g.res, color="0.45", lw=1.0, ls="--"); b.axhline(g.dom.iloc[-1], color="0.45", lw=0.8, ls=":")
    for D in (1, 2, 4):
        b.plot(g.ratio, g[f"t{D}"], color=depth_col[D], lw=1.8, marker="o", ms=2.5)
        b.text(150, g[f"t{D}"].iloc[-1] * (0.85 if D == 4 else 1.0), f"{D} layer" + ("s" if D > 1 else ""), color=depth_col[D], va="center")
    b.text(26, 3e-5, "resolution loss", color="0.35", va="center", ha="right"); b.text(0.23, g.dom.iloc[-1] * 1.5, "truncation loss", color="0.35", va="bottom")
    b.set_xscale("log", base=2); b.set_yscale("log"); b.set_ylim(1e-6, 1); b.set_xlim(0.2, 1800)
    b.set_xticks([0.25, 1, 4, 16, 64]); b.set_xticklabels(["1/4", "1", "4", "16", "64"])
    b.set_xlabel(r"$\sigma/\Delta$ (window $L=8\sigma$, $N=3$ to $11$)"); b.set_ylabel("end-to-end infidelity (median)")
    b.set_title(r"Past $\sigma/\Delta\approx8$, depth sets the error", loc="left")

    for p in panel_col:
        med, lo, hi = [], [], []
        for _, rr in rule.iterrows():
            x = main[(main.n_qubits == rr.n_qubits) & (main.k == rr.k) & (main.panel == p)][f"total_infid_D{int(rr.layers)}"]
            med.append(x.median()); lo.append(x.quantile(.05)); hi.append(x.quantile(.95))
        c.fill_between(rule.layers, lo, hi, color=panel_col[p], alpha=0.18, lw=0); c.plot(rule.layers, med, color=panel_col[p], lw=1.6, marker="o", ms=3)
        c.text(6.12, med[-1], panel_lab[p], color=panel_col[p], va="center")
    c.set_yscale("log"); c.set_xlim(0.8, 8.6); c.set_xticks(list(LAYERS)); c.set_ylim(1e-4, 3e-2)
    c.set_xlabel("layers ($N=" + ",".join(str(int(n)) for n in rule.n_qubits) + r"$; $L=8\sigma$)"); c.set_ylabel("end-to-end infidelity")
    c.set_title("More layers help; 2020 options stay worst", loc="left")

    for D in (1, 4):
        e.fill_between(mat.index, mat[f"D{D}_p05"], mat[f"D{D}_p95"], color=depth_col[D], alpha=0.2, lw=0)
        e.plot(mat.index, mat[f"D{D}_median"], color=depth_col[D], lw=1.6, marker="o", ms=3)
        e.text(2.35, mat[f"D{D}_median"].iloc[-1], f"{D} layer" + ("s" if D > 1 else ""), color=depth_col[D], va="center")
    e.set_xscale("log"); e.set_yscale("log"); e.set_xticks([1 / 52, 1 / 12, 0.25, 1, 2]); e.set_xticklabels(["1 wk", "1 mo", "3 mo", "1 yr", "2 yr"]); e.minorticks_off()
    e.set_xlim(0.015, 5.5); e.set_ylim(1e-4, 3e-2); e.set_xlabel(r"maturity ($N=9$, $L=8\sigma$)"); e.set_ylabel("end-to-end infidelity")
    e.set_title("One setting works from one week to two years", loc="left")
    for ax, letter in zip((a, b, c, e), "abcd"):
        ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    fig.savefig(path)
    plt.close(fig)


def main_():
    d, s, main, ab = load()
    out, rule, mat = analyse(d, s, main, ab)
    rule.to_csv(HERE / "analysis_rule_by_depth.csv", index=False, float_format="%.6g")
    out["rule"] = json.loads(rule.to_json(orient="records", double_precision=10))
    (HERE / "analysis_numbers.json").write_text(json.dumps(out, indent=2) + "\n")
    figure(main, rule, mat, HERE / "analysis_figure.png")
    print(rule[["layers", "n_qubits", "k", "sigma_over_delta", "median_total", "p95_total", "worst_total", "fixed_L2p5_same_n_median"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print("Wrote analysis_rule_by_depth.csv, analysis_numbers.json and analysis_figure.png to", HERE)


if __name__ == "__main__":
    main_()
