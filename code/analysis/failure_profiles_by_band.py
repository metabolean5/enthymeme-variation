"""
Vote-group discourse profiles for the depth / calibration / consistency
failure sets (paper sec:error_cases), same design as the where-failure
table (tab:where_failure_profile): each set is split into the three vote
groups g1 = 0/5+1/5, g2 = 2/5+3/5, g3 = 4/5+5/5, and each group is
profiled against a band-matched reference (pool items in the same bands
NOT in that family's failure set), over the 24 v9 dims. Fisher exact for
binary dims, Cliff's delta + Mann-Whitney for continuous.

Groups with n < 10 are reported but not profiled (depth g2 has n=2;
calibration/consistency g2 are empty by construction).

Output: failure_profiles_by_band.csv + stdout (all dims per group,
p<.1 flagged).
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

GROUPS = [("g1", [0.0, 0.2]), ("g2", [0.4, 0.6]), ("g3", [0.8, 1.0])]


def profile(sel, ref, fam, grp, out):
    for d in DIMS:
        a, b = sel[d].values, ref[d].values
        binary = set(np.unique(np.r_[a, b])) <= {0.0, 1.0}
        if binary:
            p = fisher_exact([[int(a.sum()), int(len(a) - a.sum())],
                              [int(b.sum()), int(len(b) - b.sum())]])[1]
            delta = round(a.mean() - b.mean(), 3)
            typ = "binary"
        else:
            gt = (a[:, None] > b[None, :]).mean()
            lt = (a[:, None] < b[None, :]).mean()
            p = mannwhitneyu(a, b).pvalue
            delta = round(gt - lt, 2)
            typ = "cont"
        out.append({"family": fam, "group": grp, "n_set": len(a),
                    "n_ref": len(b), "feature": NAME[d], "type": typ,
                    "set": round(a.mean(), 3), "ref": round(b.mean(), 3),
                    "delta": delta, "p": round(p, 4)})


def main():
    lab = pd.read_csv(f"{BASE}/labels.csv", dtype={"id": str})
    v9 = pd.read_csv(f"{BASE}/rst_features_v9.csv", dtype={"id": str})
    pool = lab[lab["split"] != "test"][["id", "p_soft"]].merge(
        v9, on="id", how="left").fillna(0.0)

    out = []
    for fam in ["depth", "calibration", "consistency"]:
        ids = set(pd.read_csv(f"{OUT}/failure_set_{fam}.csv",
                              dtype={"id": str})["id"])
        for grp, bands in GROUPS:
            sel = pool[pool["id"].isin(ids) & pool["p_soft"].isin(bands)]
            counts = (sel["p_soft"] * 5).astype(int).value_counts()
            counts = counts.sort_index().to_dict()
            ref = pool[~pool["id"].isin(ids)
                       & pool["p_soft"].isin(sel["p_soft"].unique())]
            print(f"\n== {fam} {grp} — set n={len(sel)} {counts} | "
                  f"ref n={len(ref)}")
            if len(sel) < 10:
                print("   (n < 10 — not profiled)")
                continue
            profile(sel, ref, fam, grp, out)

    df = pd.DataFrame(out)
    df.to_csv(f"{OUT}/failure_profiles_by_band.csv", index=False)
    for (fam, grp), sub in df.groupby(["family", "group"]):
        sig = sub[sub.p < .1].sort_values("p")
        print(f"\n== {fam} {grp} (n={sub['n_set'].iloc[0]} vs "
              f"{sub['n_ref'].iloc[0]}) — dims p<.1:")
        print(sig[["feature", "type", "set", "ref", "delta", "p"]]
              .to_string(index=False) if len(sig) else "   none")
    print(f"\nsaved {OUT}/failure_profiles_by_band.csv")


if __name__ == "__main__":
    main()
