"""Plot saved matched-coordinate experiments, without recomputing states."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent

def tag(e):
    return format(e,".12g")

def edges(x,log=False):
    x=np.asarray(x)
    if log:
        return np.exp(edges(np.log(x)))
    mid=(x[:-1]+x[1:])/2
    return np.r_[x[0]-(mid[0]-x[0]),mid,x[-1]+(x[-1]-mid[-1])]

def plot(out):
    out=Path(out)
    cfg=json.loads((out/"config.json").read_text())
    rows=[json.loads(l) for l in (out/"results.jsonl").read_text().splitlines()]
    ok=[r for r in rows if r["status"]=="ok"]
    if not ok:
        print("No successful rows to plot.")
        return
    xx=np.geomspace(cfg["eta_min"],cfg["eta_max"],cfg["eta_points"])
    yy=np.linspace(cfg["loc_min"],cfg["loc_max"],cfg["loc_points"])
    xe=edges(xx,True); ye=edges(yy)
    figs=out/"figures"; figs.mkdir(exist_ok=True)
    slices=sorted(set((r["a"],r["c"],r["d"],r["branch"]) for r in rows))
    # Every sampled slice gets its own maps: no averaging hides disagreement.
    for idx,(a,c,d,branch) in enumerate(slices):
        rr=[r for r in rows if (r["a"],r["c"],r["d"],r["branch"])==(a,c,d,branch)]
        good=[r for r in rr if r["status"]=="ok"]
        if not good: continue
        def matrix(key,transform=lambda x:x):
            z=np.full((len(yy),len(xx)),np.nan)
            for r in good:
                i=np.argmin(abs(xx-r["eta_target"]))
                j=np.argmin(abs(yy-r["loc_target"]))
                z[j,i]=transform(r[key])
            return z
        for e in cfg["eps"]:
            k=tag(e)
            fig,axs=plt.subplots(2,3,figsize=(14,8),layout="constrained")
            maxrank=max(2,max(r["tt_cap_"+k] for r in ok))
            ranknorm=BoundaryNorm(np.arange(.5,maxrank+1.5),maxrank)
            rankmap=plt.get_cmap("viridis",maxrank)
            panels=[
                ("chi_"+k,"Effective Schmidt rank (lower bound)",rankmap,ranknorm,None),
                ("tt_cap_"+k,"TT-SVD sufficient bond cap",rankmap,ranknorm,None),
                ("cut_"+k,"Unique bottleneck cut",plt.get_cmap("tab20",cfg["qubits"]),
                    BoundaryNorm(np.arange(-.5,cfg["qubits"]+.5),cfg["qubits"]),None),
                ("tt2_error","Actual TT-SVD bond-two infidelity","magma",LogNorm(1e-8,1),None),
                ("strength_"+k,"Normalised bottleneck weight","cividis",None,None),
                ("chi2_class_"+k,"Bond-two sufficiency",
                    ListedColormap(["#3a9b72","#d5a542","#bb4949"]),
                    BoundaryNorm([-.5,.5,1.5,2.5],3),
                    {"sufficient":0,"undetermined":1,"insufficient":2})
            ]
            for ax,(key,title,cmap,norm,lookup) in zip(axs.flat,panels):
                z=matrix(key,(lambda x:lookup[x]) if lookup else (lambda x:x))
                if key=="tt2_error": z=np.maximum(z,1e-8)
                ax.set_facecolor("#e1e1e1")
                img=ax.pcolormesh(xe,ye,z,cmap=cmap,norm=norm,shading="flat")
                ax.set_xscale("log"); ax.set_ylim(max(0,ye[0]),min(1,ye[-1]))
                ax.set(xlabel="Integrated variance CV² (eta)",ylabel="Location dependence",title=title)
                if lookup:
                    cb=fig.colorbar(img,ax=ax,ticks=[0,1,2])
                    cb.ax.set_yticklabels(["Sufficient","Unknown","Insufficient"])
                else:
                    cb=fig.colorbar(img,ax=ax)
                    if key.startswith(("chi_","tt_cap_")): cb.set_ticks(range(1,maxrank+1))
                    elif key.startswith("cut_"): cb.set_ticks(range(cfg["qubits"]))
            fig.suptitle(f"a={a:g}, c={c:g}, d={d:g}, {branch} rho root | epsilon={e:g}\nGrey: not evaluated / infeasible / numerical failure; cut 0: no bottleneck")
            fig.savefig(figs/f"slice_{idx:03d}_eps_{k}.png",dpi=150); plt.close(fig)
    # Pooled cells measure variation across matched coordinates, not smooth interpolation.
    groups={}
    for r in ok:
        key=(r["eta_target"],r["loc_target"])
        groups.setdefault(key,[]).append(r)
    summary=[]
    for e in cfg["eps"]:
        k=tag(e)
        z=[np.full((len(yy),len(xx)),np.nan) for _ in range(5)]
        for (eta,loc),rr in groups.items():
            i=np.argmin(abs(xx-eta)); j=np.argmin(abs(yy-loc))
            ranks=[r["chi_"+k] for r in rr]
            z[0][j,i]=min(ranks); z[1][j,i]=max(ranks)
            z[2][j,i]=max(ranks)-min(ranks); z[3][j,i]=len(rr)
            z[4][j,i]=np.mean([r["chi2_class_"+k]=="sufficient" for r in rr])
            summary.append(dict(epsilon=e,eta=eta,C_loc=loc,n=len(rr),
                                rank_min=min(ranks),rank_max=max(ranks),
                                rank_spread=max(ranks)-min(ranks),
                                fraction_chi2_sufficient=float(z[4][j,i])))
        fig,axs=plt.subplots(1,5,figsize=(20,4.4),layout="constrained")
        rankmax=max(2,int(np.nanmax(z[1])))
        for j,(ax,data,title) in enumerate(zip(axs,z,["Minimum rank","Maximum rank","Rank spread","Successful samples","Bond-two sufficient fraction"])):
            kwargs={}
            if j<2: kwargs=dict(vmin=1,vmax=rankmax)
            elif j==4: kwargs=dict(vmin=0,vmax=1)
            im=ax.pcolormesh(xe,ye,data,shading="flat",cmap="viridis",**kwargs)
            ax.set_facecolor("#e1e1e1"); ax.set_xscale("log")
            ax.set_ylim(max(0,ye[0]),min(1,ye[-1]))
            ax.set(xlabel="eta",ylabel="C_loc",title=title)
            fig.colorbar(im,ax=ax)
        fig.suptitle(f"Matched-coordinate comparison, epsilon={e:g} (across a,c,d and root branches)")
        fig.savefig(figs/f"pooled_eps_{k}.png",dpi=150); plt.close(fig)
    (out/"matched_cells.json").write_text(json.dumps(summary,indent=2))
    # Descriptive correlations only; pooled rows are not independent samples.
    corr={}
    for e in cfg["eps"]:
        k=tag(e)
        for x in ["eta","C_loc"]:
            for y in ["chi_"+k,"tt2_error","L2"]:
                xx0=[r[x] for r in ok]; yy0=[r[y] for r in ok]
                v=spearmanr(xx0,yy0).statistic if len(set(xx0))>1 and len(set(yy0))>1 else np.nan
                corr[f"{x} vs {y}"]=float(v) if np.isfinite(v) else None
    (out/"correlations.json").write_text(json.dumps(corr,indent=2))
    print(f"Plots: {figs}")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_name")
    args=p.parse_args()
    plot(HERE/"results"/args.run_name)
