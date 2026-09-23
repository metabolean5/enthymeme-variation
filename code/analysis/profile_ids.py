"""
Dump the full tweet-id lists of every discourse profile discussed in the
paper (easy sets, where success/failure by band, none-side success sets,
uncommitted consensus poles) into results/repackaged/profile_ids.json
(machine-readable) and profile_ids.txt (human-readable). Derived purely
from the on-disk set files, so re-running always matches the paper.
"""
import os

import json

import pandas as pd

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = f"{BASE}/results/repackaged"


def ids(df):
    return sorted(df["id"].astype(int).tolist())


def main():
    lab = pd.read_csv(f"{BASE}/labels.csv",
                      dtype={"id": str})[["id", "p_soft"]]
    sets = {}

    e = pd.read_csv(f"{OUT}/easy_all_flags.csv", dtype={"id": str})
    sets["easy_nones"] = ids(e[(e.easy == 1) & (e.hard == 0)])
    sets["easy_enthymemes"] = ids(e[(e.easy == 1) & (e.hard == 1)])

    ws = pd.read_csv(f"{OUT}/success_set_where.csv", dtype={"id": str})
    sets["where_success"] = ids(ws)
    wf = pd.read_csv(f"{OUT}/failure_set_where.csv", dtype={"id": str})
    sets["where_failure_consensus_none"] = ids(
        wf[wf["p_soft"].isin([0.0, 0.2])])
    sets["where_failure_contested"] = ids(
        wf[wf["p_soft"].isin([0.4, 0.6])])
    sets["where_failure_consensus_enth"] = ids(
        wf[wf["p_soft"].isin([0.8, 1.0])])

    for fam in ["depth", "calibration", "consistency"]:
        s = pd.read_csv(f"{OUT}/success_set_{fam}.csv", dtype={"id": str})
        sets[f"success_{fam}"] = ids(s)

    c = pd.read_csv(f"{OUT}/calibration_ext_flags.csv",
                    dtype={"id": str}).merge(lab, on="id")
    sets["uncommitted_consensus_nones"] = ids(
        c[(c.fail_ext) & (c.p_soft <= 0.2)])
    sets["uncommitted_consensus_enthymemes"] = ids(
        c[(c.fail_ext) & (c.p_soft >= 0.8)])

    with open(f"{OUT}/profile_ids.json", "w") as f:
        json.dump(sets, f, indent=1)
    with open(f"{OUT}/profile_ids.txt", "w") as f:
        for name, lst in sets.items():
            f.write(f"## {name} (n={len(lst)})\n")
            f.write(" ".join(map(str, lst)) + "\n\n")
    for name, lst in sets.items():
        print(f"{name:36s} n={len(lst)}")
    print(f"saved {OUT}/profile_ids.json + profile_ids.txt")


if __name__ == "__main__":
    main()
