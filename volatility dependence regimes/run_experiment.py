"""Matched (eta, C_loc) Heston experiment. Run from repository root."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from regimes.states import Coordinates, make_state
from regimes.analysis import spectra, effective_rank
from MPS.mps_decomposition import decompose_state
from coordinates import variance_moments, b_for_eta, dependence, rho_for_location

EPS_DEFAULT = [1e-2,1e-3,1e-4,1e-5,1e-6]


def tag(e):
    return format(e, ".12g")


def analyse(prob, epsilons):
    state = np.sqrt(prob)
    n = len(prob).bit_length()-1
    weights = spectra(state, all_cuts=False)
    cuts = [weights[(1<<k)-1] for k in range(1,n)]
    maxrank = 1<<(n//2)
    # tail[m-1,k] = discarded squared Schmidt weight for cap m
    tail = np.array([[float(w[m:].sum()) for w in cuts] for m in range(1,maxrank+1)])
    lo, hi = tail.max(axis=1), np.minimum(1.,tail.sum(axis=1))
    curve = np.array([float(np.clip(decompose_state(state,max_bond=m,rank_tol=0).fidelity,0,1))
                      for m in range(1,maxrank+1)])
    err = 1-curve
    if np.any(err < lo-1e-9) or np.any(err > hi+1e-9):
        raise ArithmeticError("TT-SVD inconsistent with Schmidt-tail bounds")
    result = dict(tt2_error=float(err[1]), L2=float(lo[1]), U2=float(hi[1]),
                  cut2=int(np.argmax(tail[1])+1), W2=tail[1].tolist(),
                  schmidt_weights=[w.tolist() for w in cuts],
                  tt_fidelities=curve.tolist(), lower_errors=lo.tolist(),
                  upper_errors=hi.tolist())
    for e in epsilons:
        key=tag(e)
        ranks=[effective_rank(w,e) for w in cuts]
        chi=max(ranks)
        passing=np.flatnonzero(err<=e)
        if not len(passing):
            raise ArithmeticError("Full-rank TT-SVD failed target")
        tt=int(passing[0]+1)
        # When chi=1, the state is approximately product; use no bottleneck.
        if chi>1:
            w=tail[chi-2]
            k=int(np.argmax(w)+1)
            strength=float(w.max()/w.sum())
            absolute=float(w.max())
        else:
            k,strength,absolute=0,0.,0.
        result.update({f"chi_{key}":chi,f"tt_cap_{key}":tt,
                       f"profile_{key}":ranks,f"cut_{key}":k,
                       f"strength_{key}":strength,f"weight_{key}":absolute,
                       f"chi2_class_{key}":("sufficient" if err[1]<=e or hi[1]<=e else
                                            "insufficient" if lo[1]>e else "undetermined")})
    return result


def grid(args):
    etas=np.geomspace(args.eta_min,args.eta_max,args.eta_points)
    locs=np.linspace(args.loc_min,args.loc_max,args.loc_points)
    for a,c,d in itertools.product(args.a,args.c,args.d):
        for eta in etas:
            b=b_for_eta(a,c,float(eta))
            m=variance_moments(a,b,c)
            for target in locs:
                roots=rho_for_location(m,d,float(target),args.max_rho)
                for branch,rho in zip(("lower","upper"),roots):
                    yield dict(a=a,b=b,c=c,d=d,eta_target=float(eta),
                               loc_target=float(target),branch=branch,rho=rho)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",default="baseline")
    p.add_argument("--a",nargs="+",type=float,default=[.1,1,10])
    p.add_argument("--c",nargs="+",type=float,default=[1])
    p.add_argument("--d",nargs="+",type=float,default=[.04])
    p.add_argument("--eta-min",type=float,default=.001)
    p.add_argument("--eta-max",type=float,default=10)
    p.add_argument("--eta-points",type=int,default=17)
    p.add_argument("--loc-min",type=float,default=0.)
    p.add_argument("--loc-max",type=float,default=.99)
    p.add_argument("--loc-points",type=int,default=21)
    p.add_argument("--max-rho",type=float,default=.999)
    p.add_argument("--b-max",type=float,default=1000.)
    p.add_argument("--qubits",type=int,default=8)
    p.add_argument("--cutoff",type=float,default=6.)
    p.add_argument("--maturity",type=float,default=1.)
    p.add_argument("--eps",nargs="+",type=float,default=EPS_DEFAULT)
    p.add_argument("--n-fft",type=int,default=16384)
    p.add_argument("--max-fft",type=int,default=1048576)
    p.add_argument("--numerical-tol",type=float,default=1e-9)
    p.add_argument("--moment-tol",type=float,default=2e-4)
    p.add_argument("--max-cases",type=int,default=20000)
    p.add_argument("--save-states",action="store_true")
    p.add_argument("--no-plots",action="store_true")
    args=p.parse_args()
    if (not 2<=args.qubits<=12 or min(args.a+args.c+args.d)<=0 or
        not 0<args.eta_min<args.eta_max or min(args.eta_points,args.loc_points)<2 or
        not 0<=args.loc_min<args.loc_max<1 or not 0<args.max_rho<1 or
        min(args.eps)<=0 or max(args.eps)>=1 or args.b_max<=0 or
        min(args.cutoff,args.maturity,args.numerical_tol,args.moment_tol)<=0 or
        args.n_fft<256 or args.n_fft & (args.n_fft-1) or
        args.max_fft<4*args.n_fft or args.max_fft & (args.max_fft-1)):
        p.error("Invalid parameter, resolution or tolerance range; d must be strictly positive")
    if len(set(map(tag,args.eps)))!=len(args.eps):
        p.error("Duplicate epsilon values")
    if any(len(set(x))!=len(x) for x in (args.a,args.c,args.d)):
        p.error("Duplicate slice values")
    if Path(args.name).name!=args.name or args.name in (".","..",""):
        p.error("Use a single directory name")
    count=2*len(args.a)*len(args.c)*len(args.d)*args.eta_points*args.loc_points
    if count>args.max_cases:
        p.error(f"{count} candidate rows exceeds --max-cases")
    out=HERE/"results"/args.name
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.json").write_text(json.dumps(vars(args),indent=2))
    rows=[]
    probs=[]
    ids=[]
    counts={}
    start=time.monotonic()
    # JSONL is flushed for each row, including numerical failures/infeasible points.
    with (out/"results.jsonl").open("w") as stream:
        for i,point in enumerate(grid(args)):
            row=dict(case_id=i,**point)
            if not math.isfinite(row["rho"]):
                row["rho"]=None
                row.update(status="unattainable",error="No admissible root for target C_loc")
            elif row["b"]>args.b_max:
                row.update(status="outside_b_cap",error="b exceeds configured cap")
            else:
                try:
                    a,b,c,d,rho=(row[k] for k in ("a","b","c","d","rho"))
                    m=variance_moments(a,b,c)
                    row.update(dependence(m,d,rho))
                    prob,diag=make_state(Coordinates(a,b,c,d,rho),n_qubits=args.qubits,
                        maturity=args.maturity,cutoff=args.cutoff,n_fft=args.n_fft,
                        max_fft=args.max_fft,numerical_tol=args.numerical_tol,
                        moment_tol=args.moment_tol)
                    row.update(diag)
                    if not np.isclose(row["eta"],diag["integrated_variance_cv2"],rtol=1e-8,atol=1e-12):
                        raise ArithmeticError("Independent integrated-variance moments disagree")
                    if not np.isclose(row["var_R"],diag["std"]**2/d,rtol=1e-8,atol=1e-12):
                        raise ArithmeticError("Independent return variance disagrees")
                    row.update(analyse(prob,args.eps))
                    row.update(status="ok",error="")
                    if args.save_states:
                        probs.append(prob); ids.append(i)
                except (ArithmeticError,ValueError,np.linalg.LinAlgError) as exc:
                    row.update(status="failed",error=str(exc))
            stream.write(json.dumps(row,allow_nan=False)+"\n"); stream.flush()
            rows.append(row)
            counts[row["status"]]=counts.get(row["status"],0)+1
            if (i+1)%25==0 or i+1==count:
                print(f"{i+1}/{count}: {counts}",flush=True)
    fields=sorted(set().union(*(r.keys() for r in rows)))
    # CSV remains easy to inspect; vector fields are compact JSON.
    with (out/"results.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k:json.dumps(v) if isinstance(v,list) else v for k,v in r.items()})
    if args.save_states and probs:
        np.savez_compressed(out/"states.npz",case_ids=ids,probabilities=np.asarray(probs),
                            edges=np.linspace(-args.cutoff,args.cutoff,2**args.qubits+1))
    (out/"summary.json").write_text(json.dumps(dict(counts=counts,elapsed_seconds=time.monotonic()-start),indent=2))
    print(f"Results: {out}",flush=True)
    if not args.no_plots:
        from plot_results import plot
        plot(out)


if __name__=="__main__":
    main()
