"""
Discourse profiles of the four variation-metric failure sets (paper
sec:error_cases), same method as success_profiles.py: each set vs a
VOTE-BAND-MATCHED reference (same bands, outside the set), 24 v9 dims,
Fisher exact (binary) / Cliff's delta + Mann-Whitney (continuous).

Because the failure sets span both classes, profiles are computed
PER SIDE where the set has mass on both poles (depth, calibration,
consistency: none-side = bands 0/.2 vs other such items; enth-side =
bands .8/1 vs other such items). WHERE is profiled as one set vs all
non-set items band-matched (its point is misjudged contestedness).

Output: failure_profiles.csv + stdout (dims p<.1 per set/side).
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = f"{BASE}/results/repackaged"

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


def profile(sel, ref, fam, side, out):
    for d in DIMS:
        a, b = sel[d].values, ref[d].values
        if len(a) < 5 or len(b) < 5:
            continue
        binary = set(np.unique(np.r_[a, b])) <= {0.0, 1.0}
        if binary:
            p = fisher_exact([[int(a.sum()), int(len(a) - a.sum())],
                              [int(b.sum()), int(len(b) - b.sum())]])[1]
            out.append({"family": fam, "side": side, "feature": NAME[d],
                        "type": "binary", "set": round(a.mean(), 3),
                        "ref": round(b.mean(), 3),
                        "delta": round(a.mean() - b.mean(), 3),
                        "p": round(p, 4)})
        else:
            gt = (a[:, None] > b[None, :]).mean()
            lt = (a[:, None] < b[None, :]).mean()
            p = mannwhitneyu(a, b).pvalue
            out.append({"family": fam, "side": side, "feature": NAME[d],
                        "type": "cont", "set": round(a.mean(), 3),
                        "ref": round(b.mean(), 3),
                        "delta": round(gt - lt, 2), "p": round(p, 4)})


def main():
    lab = pd.read_csv(f"{BASE}/labels.csv", dtype={"id": str})
    v9 = pd.read_csv(f"{BASE}/rst_features_v9.csv", dtype={"id": str})
    pool = lab[lab["split"] != "test"][["id", "p_soft"]].merge(
        v9, on="id", how="left").fillna(0.0)

    out = []
    for fam in ["where", "depth", "calibration", "consistency"]:
        ids = set(pd.read_csv(f"{OUT}/failure_set_{fam}.csv",
                              dtype={"id": str})["id"])
        sel_all = pool[pool["id"].isin(ids)]
        if fam == "where":
            ref = pool[~pool["id"].isin(ids)
                       & pool["p_soft"].isin(sel_all["p_soft"].unique())]
            profile(sel_all, ref, fam, "all", out)
        else:
            for side, bands in [("none", [0.0, 0.2]), ("enth", [0.8, 1.0])]:
                sel = sel_all[sel_all["p_soft"].isin(bands)]
                ref = pool[~pool["id"].isin(ids)
                           & pool["p_soft"].isin(sel["p_soft"].unique())]
                if len(sel) >= 10:
                    profile(sel, ref, fam, side, out)

    df = pd.DataFrame(out)
    df.to_csv(f"{OUT}/failure_profiles.csv", index=False)
    for (fam, side), sub in df.groupby(["family", "side"]):
        sig = sub[sub.p < .1].sort_values("p")
        ns = len(pd.read_csv(f"{OUT}/failure_set_{fam}.csv"))
        print(f"\n== {fam} ({side}) — dims p<.1:")
        print(sig[["feature", "type", "set", "ref", "delta", "p"]]
              .to_string(index=False) if len(sig) else "   none")
    print(f"\nsaved {OUT}/failure_profiles.csv")


if __name__ == "__main__":
    main()
