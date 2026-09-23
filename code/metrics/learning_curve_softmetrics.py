"""
Learning curve under SOFT/disagreement metrics: do more training data
improve the model's grasp of the vote distribution?

Uses the existing repeat-draw subsample runs (honest 5-fold CV each):
  300: textonly_ss300_esl_soft + d1 + d2 + d3
  600: textonly_ss600_esl_soft + d1 + d2
  900: textonly_ss900_esl_soft + d1 + d2
 1334: textonly_esl_soft
Each run's OOF covers its own (stratified) subsample; metrics are computed
on that OOF and aggregated mean+/-sd across draws per size.

Metrics: hard macro-F1 (reference), Manhattan, soft-CE, consensus
separation, ambiguity-Spearman, soft-ECE, defector-AUC (per-vote
inconsistency detection vs peers), vote-replication exact-match.

Output: learning_curve_softmetrics.csv + printed table.
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, roc_auc_score

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = f"{BASE}/results/repackaged"
EPS = 1e-6
RNG = np.random.RandomState(3)

RUNS = {300: ["textonly_ss300_esl_soft", "textonly_ss300d1_esl_soft",
              "textonly_ss300d2_esl_soft", "textonly_ss300d3_esl_soft"],
        600: ["textonly_ss600_esl_soft", "textonly_ss600d1_esl_soft",
              "textonly_ss600d2_esl_soft"],
        900: ["textonly_ss900_esl_soft", "textonly_ss900d1_esl_soft",
              "textonly_ss900d2_esl_soft"],
        1334: ["textonly_esl_soft"]}

full = pd.read_csv(f"{BASE}/full_dataset.csv", dtype={"id": str})
ANN = [f"ann{i}_label" for i in range(1, 6)]
V = full[["id"]].copy()
for c in ANN:
    V[c] = (~full[c].astype(str).str.lower().isin(["none", "nan"])) \
        .astype(float)


def metrics(run):
    d = pd.read_csv(f"{BASE}/results/{run}/oof_predictions.csv",
                    dtype={"id": str}).merge(V, on="id")
    p = d["p_enth"].values
    q = d["p_soft"].astype(float).values
    y = d["hard"].values
    man = np.abs(p - q)
    ce = -(q * np.log(np.clip(p, EPS, 1)) +
           (1 - q) * np.log(np.clip(1 - p, EPS, 1)))
    H = -(q * np.log2(np.clip(q, EPS, 1)) +
          (1 - q) * np.log2(np.clip(1 - q, EPS, 1)))
    unc = 1 - np.abs(2 * p - 1)
    bins = np.clip((p * 10).astype(int), 0, 9)
    ece = sum((bins == b).mean() * abs(p[bins == b].mean() -
                                       q[bins == b].mean())
              for b in range(10) if (bins == b).sum())
    votes = d[ANN].values
    S = np.abs(votes - p[:, None])
    D = np.abs(votes - (votes.sum(1, keepdims=True) - votes) / 4)
    is41 = (q == 0.2) | (q == 0.8)
    is50 = (q == 0.0) | (q == 1.0)
    lab, sc = [], []
    for i in range(len(d)):
        if is41[i]:
            lab += [int(D[i, j] == 1.0) for j in range(5)]
            sc += list(S[i])
        elif is50[i]:
            lab += [0] * 5
            sc += list(S[i])
    sims = RNG.binomial(5, np.clip(p, 0, 1), size=(200, len(p)))
    obs = np.round(q * 5).astype(int)
    return {
        "hard_F1": f1_score(y, d["pred"].values, average="macro"),  # per-fold tuned (canonical)
        "manhattan": man.mean(),
        "soft_CE": ce.mean(),
        "consensus_sep": p[q == 1].mean() - p[q == 0].mean(),
        "amb_spearman": spearmanr(unc, H).statistic,
        "soft_ECE": ece,
        "defector_AUC": roc_auc_score(lab, sc),
        "vote_replication": float((sims == obs).mean()),
    }


rows = {}
for size, runs in RUNS.items():
    ms = [metrics(r) for r in runs]
    rows[size] = {k: (np.mean([m[k] for m in ms]),
                      np.std([m[k] for m in ms])) for k in ms[0]}

INTERP = {
    "hard_F1": "tuned threshold (canonical)",
    "manhattan": "distance to vote fraction (lower=better)",
    "soft_CE": "confident misplacement penalty (lower=better)",
    "consensus_sep": "poles commitment (higher=better)",
    "amb_spearman": "ranks contested as contested (higher=better)",
    "soft_ECE": "vote-scale honesty (lower=better)",
    "defector_AUC": "flags peer-inconsistent votes (higher=better)",
    "vote_replication": "regenerates observed splits (higher=better)",
}
tab = []
for k in INTERP:
    row = {"metric": k}
    for size in RUNS:
        mu, sd = rows[size][k]
        row[str(size)] = f"{mu:.3f}±{sd:.3f}" if len(RUNS[size]) > 1 \
            else f"{mu:.3f}"
    row["interpretation"] = INTERP[k]
    tab.append(row)
t = pd.DataFrame(tab)
t.to_csv(f"{OUT}/learning_curve_softmetrics.csv", index=False)
print(t.to_string(index=False))
