"""
Success sets for the discourse-oriented success analysis (paper
sec:success_analysis): for each metric family, the tweets that explain
the betabin advantage over the text-only soft baseline on the honest OOF
(1,334; single 5-fold partition each).

Per-item gap contributions (net gap = sum of contributions):
  WHERE  (ambiguity Spearman): rho = mean_i z(u)_i * z(H)_i over rank
         z-scores -> contribution_i = [z(u)z(H)]_bb - [z(u)z(H)]_to, /n.
  DEPTH  (Manhattan, lower better): contribution_i =
         (|p_to - q| - |p_bb - q|)/n.
  CALIBRATION (consensus separation): defined on consensus items only;
         for q=1: (p_bb - p_to)/n1; for q=0: (p_to - p_bb)/n0.
  CONSISTENCY (per-vote rho*, annotator-conditioned d*): per-vote rank
         z-products as for WHERE, summed over the item's 5 votes.

SET RULE: sort tweets by contribution (desc); the set is the smallest
prefix whose cumulative contribution >= the NET metric gap — the tweets
that alone account for the entire advantage. Items with negative
contribution (textonly better there) are never in a set.

Outputs: success_set_{where,depth,calibration,consistency}.csv
(id, text, votes, p_soft, p_bb, p_to, contribution, + the 24 v9 dims),
success_sets_summary.csv, stdout table.
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata

import sys
_CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in [_CODE] + [os.path.join(_CODE, _s) for _s in
                     ("modeling", "metrics", "analysis", "plots")]:
    if _d not in sys.path:
        sys.path.insert(0, _d)
from fig_metric_curves import dstar_for, vote_matrix

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = f"{BASE}/results/repackaged"


def zr(x):
    r = rankdata(x)
    return (r - r.mean()) / r.std()


def main():
    bb = pd.read_csv(f"{BASE}/results/betabin_esl_soft/oof_predictions.csv",
                     dtype={"id": str})
    to = pd.read_csv(f"{BASE}/results/textonly_esl_soft/oof_predictions.csv",
                     dtype={"id": str})
    m = bb[["id", "p_soft", "hard", "p_enth"]].rename(
        columns={"p_enth": "p_bb"}).merge(
        to[["id", "p_enth"]].rename(columns={"p_enth": "p_to"}), on="id")
    lab = pd.read_csv(f"{BASE}/labels.csv", dtype={"id": str})
    m = m.merge(lab[["id", "tweet_text"]], on="id")
    v9 = pd.read_csv(f"{BASE}/rst_features_v9.csv", dtype={"id": str})
    m = m.merge(v9, on="id", how="left")
    votes = vote_matrix()
    V = votes.loc[m["id"]].values
    m["votes"] = ["".join(map(str, r)) for r in V]
    n = len(m)
    q = m["p_soft"].values
    p_bb, p_to = m["p_bb"].values, m["p_to"].values
    EPS = 1e-6
    H = -(q * np.log2(np.clip(q, EPS, 1)) +
          (1 - q) * np.log2(np.clip(1 - q, EPS, 1)))

    contribs = {}

    # WHERE — ambiguity Spearman
    zH = zr(H)
    c_bb = zr(1 - np.abs(2 * p_bb - 1)) * zH / n
    c_to = zr(1 - np.abs(2 * p_to - 1)) * zH / n
    contribs["where"] = (c_bb - c_to, np.ones(n, bool))

    # DEPTH — Manhattan
    contribs["depth"] = ((np.abs(p_to - q) - np.abs(p_bb - q)) / n,
                         np.ones(n, bool))

    # CALIBRATION — consensus separation (consensus items only)
    cons = (q == 0) | (q == 1)
    c = np.zeros(n)
    n1, n0 = (q == 1).sum(), (q == 0).sum()
    c[q == 1] = (p_bb[q == 1] - p_to[q == 1]) / n1
    c[q == 0] = (p_to[q == 0] - p_bb[q == 0]) / n0
    contribs["calibration"] = (c, cons)

    # CONSISTENCY — per-vote rho* (rank z-products, summed per item)
    dstar = dstar_for(V).ravel()
    zd = zr(dstar)
    s_bb = np.abs(V - p_bb[:, None]).ravel()
    s_to = np.abs(V - p_to[:, None]).ravel()
    nv = len(zd)
    c_bb = (zr(s_bb) * zd / nv).reshape(n, 5).sum(1)
    c_to = (zr(s_to) * zd / nv).reshape(n, 5).sum(1)
    contribs["consistency"] = (c_bb - c_to, np.ones(n, bool))

    rows = []
    for fam, (c, mask) in contribs.items():
        c = np.where(mask, c, 0.0)
        net = c.sum()
        order = np.argsort(-c)
        cum = np.cumsum(c[order])
        k = int(np.searchsorted(cum, net) + 1) if net > 0 else 0
        idx = order[:k]
        sel = m.iloc[idx].copy()
        sel["contribution"] = c[idx]
        cols = (["id", "tweet_text", "votes", "p_soft", "hard",
                 "p_bb", "p_to", "contribution"]
                + [col for col in m.columns if col.startswith(("v3_", "v6_"))])
        sel[cols].to_csv(f"{OUT}/success_set_{fam}.csv", index=False)
        rows.append({"family": fam, "eligible": int(mask.sum()),
                     "positive_contrib": int((c > 0).sum()),
                     "set_size": k, "net_gap": round(net, 4),
                     "share_of_pool": f"{k / mask.sum():.1%}",
                     "enth_share": round(sel['hard'].mean(), 2),
                     "mean_p_soft": round(sel['p_soft'].mean(), 2)})
        print(f"{fam:12s} net gap {net:+.4f}  eligible {mask.sum():4d}  "
              f"positive {int((c>0).sum()):4d}  SET {k:4d} "
              f"({k/mask.sum():.1%} of eligible)")
    pd.DataFrame(rows).to_csv(f"{OUT}/success_sets_summary.csv", index=False)
    print(f"\nsaved success_set_*.csv + success_sets_summary.csv in {OUT}")


if __name__ == "__main__":
    main()
