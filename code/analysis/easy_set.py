"""
Easy-set discourse profile (paper Table 3).

A tweet is easy when all four transformer systems (text-only soft,
text-only hard, gated RST, betabin) classify it correctly out-of-fold at
their per-fold tuned thresholds, that is when every system's `pred`
column equals the majority label `hard`. The easy set is split into easy
nones and easy tweets containing an enthymeme, and each side is profiled
against the remaining tweets of its class within the same vote bands, so
the profile reflects discourse structure rather than vote composition.

Binary dimensions are compared by rate with a Fisher exact test,
continuous dimensions by Cliff's delta with a Mann-Whitney test.

Outputs
  results/repackaged/easy_all_flags.csv   id, p_soft, hard, easy
  results/repackaged/easy_all_profile.csv full profile, both sides
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = f"{BASE}/results/repackaged"

RUNS = ["textonly_esl_soft", "textonly_esl_hard",
        "gated_v9_fz6_esl_soft", "betabin_esl_soft"]

NAME = {"v9_0": "cause satellite", "v9_1": "explanation satellite",
        "v9_2": "condition satellite", "v9_3": "evaluation satellite",
        "v9_4": "contrast satellite", "v9_5": "comparison satellite",
        "v9_6": "ARG share of satellites", "v9_7": "shallowest-ARG span",
        "v9_8": "SN support-first", "v9_9": "spine ratio",
        "v9_10": "NN share", "v9_11": "elaboration share",
        "v9_12": "max-relation share", "v9_13": "relation diversity",
        "v9_14": "topic-comment present", "v9_15": "asyndeton",
        "v9_16": "joint at root", "v9_17": "embedded joint",
        "v9_18": "attribution share", "v9_19": "attribution present",
        "v9_20": "judgment w/o reason", "v9_21": "judgment AND reason",
        "v9_22": "NS share", "v9_23": "SN share"}
DIMS = list(NAME)


def profile(sel, ref, side, out):
    for d in DIMS:
        a, b = sel[d].values, ref[d].values
        if len(a) < 5 or len(b) < 5:
            continue
        binary = set(np.unique(np.r_[a, b])) <= {0.0, 1.0}
        if binary:
            p = fisher_exact([[int(a.sum()), int(len(a) - a.sum())],
                              [int(b.sum()), int(len(b) - b.sum())]])[1]
            delta = a.mean() - b.mean()
            typ = "binary"
        else:
            gt = (a[:, None] > b[None, :]).mean()
            lt = (a[:, None] < b[None, :]).mean()
            p = mannwhitneyu(a, b).pvalue
            delta = gt - lt
            typ = "cont"
        out.append({"side": side, "feature": NAME[d], "type": typ,
                    "easy": round(a.mean(), 3), "rest": round(b.mean(), 3),
                    "delta": round(delta, 3), "p": round(p, 4)})


def main():
    m = None
    for run in RUNS:
        d = pd.read_csv(f"{BASE}/results/{run}/oof_predictions.csv",
                        dtype={"id": str})[["id", "p_soft", "hard", "pred"]]
        d = d.rename(columns={"pred": f"pred_{run}"})
        m = d if m is None else m.merge(d[["id", f"pred_{run}"]], on="id")
    easy = np.all([m[f"pred_{r}"] == m["hard"] for r in RUNS], axis=0)
    m["easy"] = easy.astype(int)
    flags = m[["id", "p_soft", "hard", "easy"]]
    flags.to_csv(f"{OUT}/easy_all_flags.csv", index=False)
    print(f"easy {int(easy.sum())} / {len(m)} "
          f"(nones {int(((m.hard == 0) & easy).sum())}, "
          f"enth {int(((m.hard == 1) & easy).sum())})")

    v9 = pd.read_csv(f"{BASE}/rst_features_v9.csv", dtype={"id": str})
    pool = m.merge(v9, on="id", how="left").fillna(0.0)
    out = []
    for side, cls in [("easy nones", 0), ("easy enthymemes", 1)]:
        cl = pool[pool["hard"] == cls]
        bands = cl.loc[cl["easy"] == 1, "p_soft"].unique()
        sel = cl[(cl["easy"] == 1) & cl["p_soft"].isin(bands)]
        ref = cl[(cl["easy"] == 0) & cl["p_soft"].isin(bands)]
        print(f"{side}: {len(sel)} vs {len(ref)}")
        profile(sel, ref, side, out)
    pd.DataFrame(out).to_csv(f"{OUT}/easy_all_profile.csv", index=False)
    print(f"saved {OUT}/easy_all_flags.csv + easy_all_profile.csv")


if __name__ == "__main__":
    main()
