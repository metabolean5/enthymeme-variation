"""
The proposed per-vote adjudication metric (paper: Evaluation Under
Annotator Disagreement -> our method), scripted from the earlier inline
computation (RESULTS.md "Per-vote adjudication metric").

Unit of evaluation = the individual annotation, not the item. For every
vote v_ij in {0,1} (annotator j on tweet i; 1 = any enthymeme label):
  model surprise   s_ij = |v_ij - p_i|          (p_i = model OOF prob)
  peer deviation   d_ij = |v_ij - mean_{k!=j} v_ik|
Reported:
  (1) vote-level Spearman(s, d) over all 5 x 1,334 votes — does the model's
      per-vote surprise reproduce the peers' verdict on each vote?
  (2) defector AUC — can s alone pick out the lone dissenter in 4-1 items
      against the conformist votes of 5-0 items? Also split by
      disagreement type (genuine vs spurious 4-1 items,
      disagreement_classes.csv).
Models: textonly / betabin / gated RST (honest OOF, same partition).
Output: pervote_metric.csv
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = f"{BASE}/results/repackaged"

RUNS = {"textonly": "textonly_esl_soft",
        "betabin": "betabin_esl_soft",
        "gated_rst": "gated_v3_fz6_esl_soft"}


def load_votes():
    full = pd.read_csv(f"{BASE}/full_dataset.csv", dtype={"id": str})
    cols = [f"ann{j}_label" for j in range(1, 6)]
    votes = (full[cols].apply(lambda c: c.astype(str).str.lower()
                              .ne("none")).astype(int))
    votes.insert(0, "id", full["id"])
    cls = pd.read_csv(f"{BASE}/disagreement_classes.csv", dtype={"id": str})
    return votes, cls.set_index("id")["cls"]


def main():
    votes, cls = load_votes()
    rows = []
    for name, run in RUNS.items():
        oof = pd.read_csv(f"{BASE}/results/{run}/oof_predictions.csv",
                          dtype={"id": str})
        m = oof[["id", "p_enth"]].merge(votes, on="id")
        assert len(m) == 1334
        V = m[[f"ann{j}_label" for j in range(1, 6)]].values
        p = m["p_enth"].values
        k = V.sum(1)

        s = np.abs(V - p[:, None])                       # surprise
        others = (k[:, None] - V) / 4.0                  # mean of the peers
        d = np.abs(V - others)                           # peer deviation

        rho = spearmanr(s.ravel(), d.ravel()).statistic

        # defector AUC (canonical, = learning_curve_softmetrics.py):
        # positives = the lone dissenter of each 4-1 item; negatives = the
        # 4 conformist votes of those same items PLUS all votes of 5-0
        # items (within-item contrast included -> harder than
        # unanimous-only negatives).
        maj = (k >= 3).astype(int)
        lone = ((k == 1) | (k == 4))
        unan = ((k == 0) | (k == 5))
        dis_mask = lone[:, None] & (V != maj[:, None])   # the lone dissenter
        con_mask = (lone[:, None] & (V == maj[:, None])) | \
            np.repeat(unan[:, None], 5, axis=1)
        y = np.concatenate([np.ones(dis_mask.sum()),
                            np.zeros(con_mask.sum())])
        x = np.concatenate([s[dis_mask], s[con_mask]])
        auc = roc_auc_score(y, x)

        # part (b) — KIND discrimination: among the lone dissents, does
        # surprise tell an INCONSISTENT dissent (spurious, an error) from a
        # GENUINE one (a licensed minority reading)? Ideal adjudicator:
        # high s on spurious, low s on genuine -> AUC >> 0.5.
        typ = m["id"].map(cls).values
        sg = s[dis_mask & (typ == "genuine_dis")[:, None]]
        sp = s[dis_mask & (typ == "spurious_dis")[:, None]]
        kind_auc = roc_auc_score(
            np.r_[np.ones(len(sp)), np.zeros(len(sg))], np.r_[sp, sg])

        res = {"model": name, "spearman_s_d": round(rho, 3),
               "defector_auc": round(auc, 3),
               "kind_auc_spur_vs_gen": round(kind_auc, 3),
               "mean_s_spurious": round(float(sp.mean()), 3),
               "mean_s_genuine": round(float(sg.mean()), 3),
               "n_votes": int(s.size), "n_dissenters": int(dis_mask.sum()),
               "n_conformists": int(con_mask.sum()),
               "n_spurious_dis": len(sp), "n_genuine_dis": len(sg)}
        rows.append(res)
        print(res)

    pd.DataFrame(rows).to_csv(f"{OUT}/pervote_metric.csv", index=False)
    print(f"saved {OUT}/pervote_metric.csv")


if __name__ == "__main__":
    main()
