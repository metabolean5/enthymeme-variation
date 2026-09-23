"""
Variation-metric-oriented failure sets (paper sec:error_cases): for each
metric family, the tweets on which ALL FOUR transformer systems fail in
that family's sense — the failure mirror of the success sets, but
system-universal (not betabin-vs-baseline).

Families and per-tweet failure criteria (all four systems must fail):
  WHERE       (ambiguity ranking): the tweet's uncertainty rank within
              the system disagrees with its vote-entropy rank by > .30
              percentile, for every system. "No model knows whether this
              item is contested."
  DEPTH       (distance): |p - q| > .25 for every system. "Every model's
              probability is far from the votes."
  CALIBRATION (pole commitment; consensus items only): the model fails
              to commit — p on the wrong half of the scale or > .35 from
              the observed pole — for every system. "No model will say
              what the annotators unanimously said."
  CONSISTENCY (per-vote adjudication): the tweet's summed per-vote
              rank-z contribution to rho* is NEGATIVE for every system —
              its votes are systematically mis-adjudicated. "Every
              model's surprise orders this tweet's five votes wrong."

Outputs failure_set_{family}.csv (+ v9 dims + texts),
failure_sets_variation_summary.csv, overlap stats.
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
EPS = 1e-6

RUNS = {"to": "textonly_esl_soft", "hd": "textonly_esl_hard",
        "gt": "gated_v9_fz6_esl_soft", "bb": "betabin_esl_soft"}


def main():
    m = None
    for tag, run in RUNS.items():
        d = pd.read_csv(f"{BASE}/results/{run}/oof_predictions.csv",
                        dtype={"id": str})[["id", "p_soft", "hard",
                                            "p_enth"]]
        d = d.rename(columns={"p_enth": f"p_{tag}"})
        m = d if m is None else m.merge(d[["id", f"p_{tag}"]], on="id")
    n = len(m)
    q = m["p_soft"].values
    H = -(q * np.log2(np.clip(q, EPS, 1)) +
          (1 - q) * np.log2(np.clip(1 - q, EPS, 1)))
    H_rank = rankdata(H) / n

    votes = vote_matrix()
    V = votes.loc[m["id"]].values
    dstar = dstar_for(V)
    zd = (rankdata(dstar.ravel()) - rankdata(dstar.ravel()).mean())
    zd = (zd / zd.std()).reshape(n, 5)

    fails = {}
    # WHERE
    w = []
    for t in RUNS:
        unc = 1 - np.abs(2 * m[f"p_{t}"].values - 1)
        w.append(np.abs(rankdata(unc) / n - H_rank) > 0.30)
    fails["where"] = (np.all(w, axis=0), np.ones(n, bool))
    # DEPTH
    fails["depth"] = (np.all([np.abs(m[f"p_{t}"] - q) > 0.25
                              for t in RUNS], axis=0), np.ones(n, bool))
    # CALIBRATION (consensus only)
    cons = (q == 0) | (q == 1)
    c = []
    for t in RUNS:
        p = m[f"p_{t}"].values
        bad = np.where(q == 1, (p < 0.5) | (1 - p > 0.35),
                       (p >= 0.5) | (p > 0.35))
        c.append(bad)
    fails["calibration"] = (np.all(c, axis=0) & cons, cons)
    # CONSISTENCY: item's summed rank-z product negative for all systems
    k = []
    for t in RUNS:
        s = np.abs(V - m[f"p_{t}"].values[:, None])
        zs = (rankdata(s.ravel()) - rankdata(s.ravel()).mean())
        zs = (zs / zs.std()).reshape(n, 5)
        k.append((zs * zd).sum(1) < 0)
    fails["consistency"] = (np.all(k, axis=0), np.ones(n, bool))

    lab = pd.read_csv(f"{BASE}/labels.csv", dtype={"id": str})
    v9 = pd.read_csv(f"{BASE}/rst_features_v9.csv", dtype={"id": str})
    rows = []
    sets = {}
    for fam, (f, elig) in fails.items():
        sel = m[f].merge(lab[["id", "tweet_text"]], on="id").merge(
            v9, on="id", how="left")
        sel.to_csv(f"{OUT}/failure_set_{fam}.csv", index=False)
        sets[fam] = set(m.loc[f, "id"])
        bands = m.loc[f, "p_soft"].value_counts().sort_index().to_dict()
        rows.append({"family": fam, "eligible": int(elig.sum()),
                     "n": int(f.sum()),
                     "share": f"{f.sum() / elig.sum():.1%}",
                     "enth_share": round(m.loc[f, 'hard'].mean(), 2),
                     "bands": str(bands)})
        print(f"{fam:12s} n={f.sum():4d} ({f.sum()/elig.sum():.1%} of "
              f"{elig.sum()}) | enth {m.loc[f,'hard'].mean():.2f} | "
              f"bands {bands}")
    pd.DataFrame(rows).to_csv(
        f"{OUT}/failure_sets_variation_summary.csv", index=False)

    fams = list(sets)
    print("\npairwise overlaps:")
    for i in range(len(fams)):
        for j in range(i + 1, len(fams)):
            a, b = sets[fams[i]], sets[fams[j]]
            print(f"  {fams[i]} & {fams[j]}: {len(a & b)}")
    core = set.intersection(*sets.values())
    print(f"all-four core: {len(core)}")
    print(f"saved failure_set_*.csv + summary in {OUT}")


if __name__ == "__main__":
    main()
