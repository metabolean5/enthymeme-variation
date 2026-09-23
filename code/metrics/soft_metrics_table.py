"""
Claim 5: disagreement-shape evaluation. One consolidated table of
distribution-aware metrics for the main models, on OOF (5-fold, 1,334) and
on the pre-registered test shots (148, 5 seeds).

Magnitude metrics (existing):
  manhattan   — mean |p_model - p_annot|  (LeWiDi-2025 primary; = W1 for binary)
  soft_ce     — cross-entropy vs vote fraction
  cons_sep    — mean p on consensus-enth (p_annot=1) minus consensus-none (=0)
  manh_cons / manh_dis — Manhattan restricted to consensus vs disagreement items

Proposed SHAPE metrics (new; measure where uncertainty sits, not how big
errors are):
  amb_spear   — Spearman rho between model uncertainty (1-|2p-1|) and
                annotator entropy H(p_annot): does the model rank contested
                items as contested?
  soft_ece    — 10-bin soft calibration error: |mean(p) - mean(p_annot)|
                averaged over deciles of p (weighted): is the probability
                scale itself faithful to the vote scale?

Output: claim5_soft_metrics.csv
"""

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = f"{BASE}/results/repackaged"
SEEDS = [42, 1, 2, 3, 4]
EPS = 1e-6


def soft_metrics(p, q, y):
    """p = model prob, q = annotator vote fraction, y = hard label."""
    man = np.abs(p - q)
    cons, dis = (q == 0) | (q == 1), (q > 0) & (q < 1)
    ce = -(q * np.log(np.clip(p, EPS, 1)) +
           (1 - q) * np.log(np.clip(1 - p, EPS, 1)))
    H = -(q * np.log2(np.clip(q, EPS, 1)) +
          (1 - q) * np.log2(np.clip(1 - q, EPS, 1)))
    unc = 1 - np.abs(2 * p - 1)
    bins = np.clip((p * 10).astype(int), 0, 9)
    ece = 0.0
    for b in range(10):
        m = bins == b
        if m.sum():
            ece += m.mean() * abs(p[m].mean() - q[m].mean())
    return {
        "hard_f1": f1_score(y, (p >= 0.5).astype(int), average="macro"),
        "manhattan": man.mean(),
        "soft_ce": ce.mean(),
        "cons_sep": p[q == 1].mean() - p[q == 0].mean(),
        "manh_cons": man[cons].mean(),
        "manh_dis": man[dis].mean(),
        "amb_spear": spearmanr(unc, H).statistic,
        "soft_ece": ece,
    }


def main():
    rows = []

    # ---- OOF (single 5-fold partition each) ----
    for cfg in ["textonly_esl_soft", "betabin_esl_soft",
                "gated_v3_fz6_esl_soft", "textonly_esl_soft_lg"]:
        d = pd.read_csv(f"{BASE}/results/{cfg}/oof_predictions.csv")
        m = soft_metrics(d["p_enth"].values, d["p_soft"].values,
                         d["hard"].values)
        rows.append({"eval": "OOF-1334", "config": cfg, "seeds": "5-fold",
                     **{k: round(v, 4) for k, v in m.items()},
                     "source": f"results/{cfg}/oof_predictions.csv"})

    # ---- test (per seed, then mean +/- std) ----
    for cfg in ["textonly_soft", "betabin_soft", "gated_v3_fz6_soft"]:
        per = []
        for s in SEEDS:
            dname = cfg if s == 42 else f"{cfg}_s{s}"
            p = f"{BASE}/results_dev/{dname}/test_predictions.csv"
            if not os.path.exists(p):
                break
            d = pd.read_csv(p)
            per.append(soft_metrics(d["p_enth"].values, d["p_soft"].values,
                                    d["hard"].values))
        if not per:
            continue
        per = pd.DataFrame(per)
        row = {"eval": "TEST-148", "config": cfg, "seeds": f"{len(per)} seeds",
               "source": f"results_dev/{cfg}[_sN]/test_predictions.csv"}
        for k in per.columns:
            row[k] = f"{per[k].mean():.4f}±{per[k].std(ddof=1):.4f}"
        rows.append(row)

    tab = pd.DataFrame(rows)
    tab.to_csv(f"{OUT}/claim5_soft_metrics.csv", index=False)
    print(tab.to_string(index=False))
    print("\nsaved claim5_soft_metrics.csv")


if __name__ == "__main__":
    main()
