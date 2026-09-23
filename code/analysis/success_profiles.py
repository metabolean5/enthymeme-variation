"""
Discourse profiles of the four success sets (paper sec:success_analysis):
compare each set's 24 v9 RST dimensions against a VOTE-BAND-MATCHED
reference (same band composition, outside the set), so profiles reflect
discourse structure, not class composition.

where        (15, bands 2-3/5)  vs other 2-3/5 items
depth        (158, 0-1/5)       vs other 0-1/5-none items
calibration  (123, 0/5)         vs other 0/5 items
consistency  (49, 0/5)          vs other 0/5 items

Binary dims: rate_in vs rate_out, lift, Fisher exact p.
Continuous dims: mean_in vs mean_out, Cliff's delta, Mann-Whitney p.
Output: success_profiles.csv + stdout (top dims per set, p<.1).
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = f"{BASE}/results/repackaged"

NAME = {  # v9_i -> (source, short description)
    "v9_0": ("v3_0", "cause satellite (depth<=2)"),
    "v9_1": ("v3_1", "explanation satellite"),
    "v9_2": ("v3_2", "condition satellite"),
    "v9_3": ("v3_3", "evaluation satellite"),
    "v9_4": ("v3_4", "contrast satellite"),
    "v9_5": ("v3_5", "comparison satellite"),
    "v9_6": ("v3_7", "ARG share of satellites"),
    "v9_7": ("v3_9", "shallowest-ARG span ratio"),
    "v9_8": ("v3_11", "SN support-first fraction"),
    "v9_9": ("v3_14", "spine ratio"),
    "v9_10": ("v3_15", "NN share (v3)"),
    "v9_11": ("v6_0", "elaboration share"),
    "v9_12": ("v6_1", "max-relation share"),
    "v9_13": ("v6_2", "relation diversity"),
    "v9_14": ("v6_3", "topic-comment present"),
    "v9_15": ("v6_5", "asyndeton (unmarked junctions)"),
    "v9_16": ("v6_6", "joint at root"),
    "v9_17": ("v6_7", "embedded joint"),
    "v9_18": ("v6_9", "attribution share"),
    "v9_19": ("v6_10", "attribution present"),
    "v9_20": ("v6_13", "judgment w/o reason"),
    "v9_21": ("v6_15", "judgment AND reason"),
    "v9_22": ("v6_17", "NS share"),
    "v9_23": ("v6_18", "SN share"),
}
DIMS = list(NAME)


def is_binary(x):
    return set(np.unique(x)) <= {0.0, 1.0}


def main():
    lab = pd.read_csv(f"{BASE}/labels.csv", dtype={"id": str})
    v9 = pd.read_csv(f"{BASE}/rst_features_v9.csv", dtype={"id": str})
    pool = lab[lab["split"] != "test"][["id", "p_soft"]].merge(
        v9, on="id", how="left").fillna(0.0)

    BANDS = {"where": [0.4, 0.6], "depth": [0.0, 0.2],
             "calibration": [0.0], "consistency": [0.0]}

    rows = []
    for fam, bands in BANDS.items():
        sel = pd.read_csv(f"{OUT}/success_set_{fam}.csv", dtype={"id": str})
        ref = pool[pool["p_soft"].isin(bands)
                   & ~pool["id"].isin(sel["id"])]
        sel = pool[pool["id"].isin(sel["id"])]
        print(f"\n== {fam}: set n={len(sel)} vs band-matched ref "
              f"n={len(ref)} (bands {bands})")
        for d in DIMS:
            src, desc = NAME[d]
            a, b = sel[d].values, ref[d].values
            if is_binary(pool[d].values):
                ra, rb = a.mean(), b.mean()
                tab = [[int(a.sum()), int(len(a) - a.sum())],
                       [int(b.sum()), int(len(b) - b.sum())]]
                p = fisher_exact(tab)[1]
                lift = ra / rb if rb > 0 else np.inf
                rows.append({"family": fam, "dim": d, "source": src,
                             "feature": desc, "type": "binary",
                             "set": round(ra, 3), "ref": round(rb, 3),
                             "effect": round(lift, 2), "p": round(p, 4)})
            else:
                ma, mb = a.mean(), b.mean()
                gt = (a[:, None] > b[None, :]).mean()
                lt = (a[:, None] < b[None, :]).mean()
                delta = gt - lt  # Cliff's delta
                p = mannwhitneyu(a, b).pvalue if len(a) else 1.0
                rows.append({"family": fam, "dim": d, "source": src,
                             "feature": desc, "type": "cont",
                             "set": round(ma, 3), "ref": round(mb, 3),
                             "effect": round(delta, 2), "p": round(p, 4)})
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/success_profiles.csv", index=False)
    for fam in BANDS:
        sub = df[(df["family"] == fam) & (df["p"] < 0.1)].sort_values("p")
        print(f"\n-- {fam}: dims with p<.1 --")
        print(sub[["feature", "type", "set", "ref", "effect", "p"]]
              .to_string(index=False) if len(sub) else "   (none)")
    print(f"\nsaved {OUT}/success_profiles.csv")


if __name__ == "__main__":
    main()
