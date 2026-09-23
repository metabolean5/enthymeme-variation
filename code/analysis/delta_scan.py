"""
Delta scan: what does FINE-TUNING promote in the representation?

Probe a wide battery of interpretable concepts on BOTH the pretrained and
fine-tuned cached reps (reps_pre.npy / reps_ft.npy) at layers 0/3/6/9/12,
5-fold CV LogReg macro-F1, and rank concepts by the fine-tuning gain
(ft - pre) per layer. Concepts with big positive deltas = what the task
recruits; big negative = what it sheds.

Battery (~45 concepts):
  RST relations/roots, size bins, complexity poles, parataxis configs,
  the 9 gold tropes + any/count/conjunctions (conspiracist frame, moral
  frame), surface/content cues (question, negation, political, 1st person,
  quotes, caps, reply), disagreement signatures (consensus vs contested,
  spurious vs genuine among contested), and the LABEL itself (reference).

Output: delta_scan_results.csv  (concept, layer, pre, ft, delta)
"""

import os
import json
import re
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

_CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in [_CODE] + [os.path.join(_CODE, _s) for _s in
                     ("modeling", "metrics", "analysis", "plots")]:
    if _d not in sys.path:
        sys.path.insert(0, _d)

import probe_rst as PR
from rst_features import canon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

BASE = PR.BASE
OUT = f"{PR.BASE}/results/repackaged"
LAYERS = [0, 3, 6, 9, 12]

MARKERS = {"but", "because", "so", "although", "though", "however", "since",
           "therefore", "thus", "while", "if", "unless", "instead", "yet",
           "then", "also", "moreover", "furthermore", "meanwhile", "still",
           "anyway", "besides", "hence", "otherwise", "nevertheless",
           "whereas", "after", "before", "until", "despite", "even",
           "finally", "first", "second", "next", "as", "and", "or", "when",
           "that", "which", "who", "where", "why", "how", "for", "nor"}
POL = re.compile(r"\b(dems|democrat|biden|trump|republican|gop|ukip|farage|"
                 r"labour|corbyn|trudeau|tories|bojo|boris)\b", re.I)
NEG = re.compile(r"\b(not|no|never|nothing|nobody|won't|don't|doesn't|can't|"
                 r"isn't|aren't|wasn't|ain't|didn't)\b", re.I)
FP = re.compile(r"\b(i|my|me|we|our|us)\b", re.I)


def leaves(n, out):
    if n is None:
        return out
    if not n.get("left") and not n.get("right"):
        out.append(n.get("text", ""))
        return out
    leaves(n["left"], out)
    leaves(n["right"], out)
    return out


def marked(a, b):
    nx = str(b).strip().lower()
    f1 = nx.split()[0].strip(".,!?\"'()") if nx.split() else ""
    if f1 in MARKERS:
        return True
    last = str(a).strip().lower().split()[-1].strip(".,!?\"'()") \
        if str(a).strip().split() else ""
    return last in {"because", "so", "but", "and", "that", "if", "since"}


def build_battery():
    lab = pd.read_csv(f"{BASE}/labels.csv", dtype={"id": str})
    lab["tweet_text"] = lab["tweet_text"].fillna("")
    df = lab[lab["split"].isin(["train", "dev"])].reset_index(drop=True)
    p = df["p_soft"].astype(float).values
    trees = {str(json.loads(l)["id"]): json.loads(l)
             for l in open(f"{BASE}/rst_trees.jsonl")}
    tro = pd.read_csv(f"{BASE}/trope_features.csv", dtype={"id": str})
    df = df.merge(tro, on="id", how="left").fillna(0)
    cls = pd.read_csv(f"{BASE}/disagreement_classes.csv", dtype={"id": str})
    df = df.merge(cls[["id", "cls"]], on="id", how="left")

    P = []
    for _, r in df.iterrows():
        t = trees.get(r["id"], {})
        tree = t.get("rst_tree")
        rels, nj = [], [0]

        def w(n):
            if n is None or (not n.get("left") and not n.get("right")):
                return
            rel = canon(n["relation"])
            rels.append(rel)
            if rel == "joint":
                nj[0] += 1
            w(n["left"])
            w(n["right"])

        root = None
        if tree and (tree.get("left") or tree.get("right")):
            root = canon(tree["relation"])
        w(tree)
        edus = leaves(tree, []) if tree else []
        ne = len(edus) if edus else int(t.get("n_edus") or 1)
        asyn = 0.0
        if ne >= 2 and edus:
            ms = [marked(edus[i], edus[i + 1]) for i in range(len(edus) - 1)]
            asyn = 1 - np.mean(ms)
        P.append({"rc": Counter(rels), "root": root, "ne": ne, "nj": nj[0],
                  "asyn": asyn, "div": len(set(rels))})

    tx = df["tweet_text"].astype(str)
    tp = {k: df[f"tp_{k}"].astype(int).values for k in range(9)}
    tpc = sum(tp.values())
    rc = [x["rc"] for x in P]
    ne = np.array([x["ne"] for x in P])
    div = np.array([x["div"] for x in P])

    c = {}

    def add(name, v):
        v = np.asarray(v).astype(int)
        if 40 <= v.sum() <= len(v) - 40:
            c[name] = v

    # RST
    for rel in ["attribution", "evaluation", "contrast", "cause",
                "explanation", "background", "joint", "elaboration"]:
        add(f"rst:{rel}", [x[rel] >= 1 for x in rc])
    add("rst:eval_root", [x["root"] == "evaluation" for x in P])
    add("rst:joint_root", [x["root"] == "joint" for x in P])
    add("rst:big_tree", ne >= 6)
    add("rst:simple_assert", ne <= 2)
    add("rst:spur_load", [(x["rc"]["elaboration"] >= 3) or
                          ("topic-comment" in x["rc"]) or (x["ne"] >= 7) or
                          (x["div"] >= 5) for x in P])
    add("rst:embedded_joint", [(x["nj"] >= 1) and x["root"] != "joint"
                               for x in P])
    add("rst:high_asyndeton", [x["asyn"] >= 0.667 for x in P])
    # tropes
    names = ["time_will_tell", "distrust_experts", "too_fast_dev",
             "natural_better", "liberty_freedom", "hidden_motives",
             "scapegoat", "defend_weak", "wicked_fairness"]
    for k in range(9):
        add(f"trope:{names[k]}", tp[k])
    add("trope:any", (tpc >= 1).astype(int))
    add("trope:multi(>=2)", (tpc >= 2).astype(int))
    add("trope:conspiracist(distrust|hidden|liberty)",
        ((tp[1] | tp[5] | tp[4]) >= 1).astype(int))
    add("trope:moral(scapegoat|defend|fairness)",
        ((tp[6] | tp[7] | tp[8]) >= 1).astype(int))
    add("trope:epistemic(timewill|toofast|natural)",
        ((tp[0] | tp[2] | tp[3]) >= 1).astype(int))
    # surface / content
    add("txt:question", tx.str.contains(r"\?").values)
    add("txt:negation", tx.str.contains(NEG).values)
    add("txt:political", tx.str.contains(POL).values)
    add("txt:first_person", tx.str.contains(FP).values)
    add("txt:quotes", tx.str.contains('"').values)
    add("txt:exclam", tx.str.contains("!").values)
    add("txt:reply_at", tx.str.strip().str.startswith("@").values)
    add("txt:long(>=33w)", (tx.str.split().str.len() >= 33).values)
    # disagreement signals
    add("dis:contested", ((p > 0) & (p < 1)).astype(int))
    add("dis:strong(2-3votes)", ((p >= 0.4) & (p <= 0.6)).astype(int))
    spur = (df["cls"] == "spurious_dis").values
    gen = (df["cls"] == "genuine_dis").values
    add("dis:spurious", spur.astype(int))
    add("dis:genuine", gen.astype(int))
    # reference
    add("REF:label", (p >= 0.5).astype(int))
    return c


def job(args):
    name, y, enc, lidx, X = args
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    clf = LogisticRegression(max_iter=3000, class_weight="balanced")
    pred = cross_val_predict(clf, X, y, cv=skf)
    return name, enc, LAYERS[lidx], f1_score(y, pred, average="macro")


def main():
    c = build_battery()
    print(f"battery: {len(c)} concepts", flush=True)
    reps = {"pre": np.load(f"{OUT}/reps_pre.npy"),
            "ft": np.load(f"{OUT}/reps_ft.npy")}
    Xs = {}
    for enc in ("pre", "ft"):
        for li in range(len(LAYERS)):
            Xs[(enc, li)] = StandardScaler().fit_transform(reps[enc][:, li, :])
    jobs = [(n, y, enc, li, Xs[(enc, li)])
            for n, y in c.items() for enc in ("pre", "ft")
            for li in range(len(LAYERS))]
    rows = {}
    with Pool(12) as pool:
        for name, enc, layer, f1 in pool.imap_unordered(job, jobs):
            rows.setdefault((name, layer), {})[enc] = f1
    out = []
    for (name, layer), d in rows.items():
        if "pre" in d and "ft" in d:
            out.append({"concept": name, "layer": layer,
                        "pre": round(d["pre"], 4), "ft": round(d["ft"], 4),
                        "delta": round(d["ft"] - d["pre"], 4)})
    res = pd.DataFrame(out).sort_values("delta")
    res.to_csv(f"{OUT}/delta_scan_results.csv", index=False)
    print("\n== TOP PROMOTED (ft - pre) ==")
    print(res.tail(20).to_string(index=False))
    print("\n== TOP SHED ==")
    print(res.head(12).to_string(index=False))
    print("DONE_SCAN", flush=True)


if __name__ == "__main__":
    main()
