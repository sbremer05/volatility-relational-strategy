"""
Does the forecast carry tradable information beyond implied vol?  python -m trading.diagnose
Writes outputs/tables/diagnostics.md. Outcomes y are only used AFTER the fact, to score forecasts (never as inputs).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def main():
    bp = pd.read_csv(ROOT / "outputs/tables/bayes_forecasts_h21.csv", index_col=0, parse_dates=True)
    bp = bp[bp.y.notna()].copy()
    bp["rv"] = np.exp(bp.y / 2)
    bp["edge_var"] = bp.iv ** 2 - bp.rv ** 2                       # >0: IV rich (short vol wins on a delta-hedged option)
    bp["p_short"] = stats.t.cdf((np.log(bp.iv ** 2) - bp["loc"]) / bp.scale, bp.df)
    L = ["# Diagnostics: does the forecast beat implied vol?", ""]
    L.append(f"Samples {len(bp)}  |  mean IV {bp.iv.mean():.4f}  mean realized {bp.rv.mean():.4f}  |  IV>RV on {(bp.iv > bp.rv).mean():.1%} of days")
    L.append(f"mean(IV^2 - RV^2) = {bp.edge_var.mean():+.5f}  (negative => selling vol LOSES on average in variance terms: fat right tail)")
    L += ["", "## Is P(RV<IV) informative? (realized frequency should rise with predicted probability)", ""]
    b = bp.assign(bucket=pd.cut(bp.p_short, [0, .4, .6, .8, .9, 1.0]))
    t = b.groupby("bucket", observed=True).agg(n=("p_short", "size"), predicted=("p_short", "mean"), realized_IV_gt_RV=("edge_var", lambda s: (s > 0).mean()), mean_var_edge=("edge_var", "mean"))
    L.append(t.round(4).to_markdown())
    bp["gap"] = bp.iv - np.exp(bp["loc"] / 2)
    L += ["", f"corr(model-vs-IV gap, realized IV-RV) = {bp[['gap']].assign(e=bp.iv - bp.rv).corr().iloc[0, 1]:+.3f}  (0 = no information)"]
    bp["err"] = bp.y - np.log(bp.iv ** 2)
    ref = bp.scale.expanding(100).median().shift(1)
    bp["u"] = bp.scale / ref
    L += ["", "## Does relative uncertainty u = scale / trailing-median-scale predict the size of the surprise |log(RV^2/IV^2)|?", ""]
    t2 = bp.dropna(subset=["u"]).assign(ub=lambda d: pd.qcut(d.u, 4, labels=["low", "mid-low", "mid-high", "high"])).groupby("ub", observed=True).agg(n=("err", "size"), mean_abs_surprise=("err", lambda s: s.abs().mean()), sd_surprise=("err", "std"))
    L.append(t2.round(3).to_markdown())
    for nm, s in (("selection (<2024)", bp[bp.index < "2024"].dropna(subset=["u"])), ("holdout (>=2024)", bp[bp.index >= "2024"].dropna(subset=["u"]))):
        L.append(f"\nSpearman(u, |surprise|) {nm}: {s.u.corr(s.err.abs(), method='spearman'):+.3f}")
    out = ROOT / "outputs" / "tables" / "diagnostics.md"
    out.write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
