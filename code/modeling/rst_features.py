"""
Per-tweet discourse feature vectors from rst_trees.jsonl.

Encoding follows repos/discourse_propagada_detection/glue_deberta/dataset_construction.py
(Chernyavskiy et al. EACL 2024), adapted to whole-tweet spans:

Per EDU: walk up to the DISCO_DEPTH nearest ancestor levels; at each level emit
  [1 nuclearity bit (child on path is Nucleus)] + [19-dim one-hot rel2par]
where rel2par = 'span' for the nucleus child of an NS/SN node, else the parent's
relation (both children of NN nodes carry the relation). Missing levels are
zero-padded. The tweet vector = mean over its EDUs (a tweet is one span covering
all EDUs, cf. get_disco_features' averaging).  -> 2 * 20 = 40 dims

Plus global tree stats: n_edus, tree_depth, 18 relation counts over internal
nodes, 3 nuclearity-pattern counts (NS/SN/NN).                    -> 23 dims

Total 63 dims. Single-EDU tweets get zero relation features (trivial-tree
signal); id 2155 (no tree) gets all zeros. Output: Final/rst_features.csv.
"""

import os
import json

import numpy as np
import pandas as pd

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TREES       = f"{BASE}/rst_trees.jsonl"
OUT         = f"{BASE}/rst_features.csv"
DISCO_DEPTH = 2

# 18 RST-DT coarse relations (repos/RACE/utils/relation_table.txt inventory,
# same as the propaganda repo's disco_labels) + 'span' for nucleus children.
RELATIONS = [
    "Attribution", "Background", "Cause", "Comparison", "Condition", "Contrast",
    "Elaboration", "Enablement", "Evaluation", "Explanation", "Joint",
    "Manner-Means", "Same-Unit", "Summary", "Temporal", "Textual-Organization",
    "Topic-Change", "Topic-Comment",
]
DISCO_LABELS = RELATIONS + ["span"]
REL2INT = {r.lower(): i for i, r in enumerate(RELATIONS)}
DISCO2INT = {r.lower(): i for i, r in enumerate(DISCO_LABELS)}


REL_ALIASES = {"causal": "cause", "adversative": "contrast"}  # unirst renames


def canon(rel):
    """Normalize parser relation labels to the canonical inventory key."""
    r = (rel or "").strip().lower()
    return REL_ALIASES.get(r, r)


def edu_paths(node, path=None, out=None):
    """Collect, per EDU (leaf), the root->leaf list of (is_nucleus, rel2par)."""
    if out is None:
        out = []
    if path is None:
        path = []
    if not node.get("left") and not node.get("right"):
        out.append(path)
        return out
    nuc = node["nuclearity"]  # NS | SN | NN
    rel = canon(node["relation"])
    for side, child in (("L", node["left"]), ("R", node["right"])):
        if child is None:
            continue
        if nuc == "NN":
            is_nucleus, rel2par = 1, rel
        elif (nuc == "NS" and side == "L") or (nuc == "SN" and side == "R"):
            is_nucleus, rel2par = 1, "span"
        else:
            is_nucleus, rel2par = 0, rel
        edu_paths(child, path + [(is_nucleus, rel2par)], out)
    return out


def walk_internal(node, depth=0, stats=None):
    """Collect (relation, nuclearity, depth) for internal nodes; return max depth."""
    if not node.get("left") and not node.get("right"):
        return depth
    stats.append((canon(node["relation"]), node["nuclearity"]))
    d1 = walk_internal(node["left"], depth + 1, stats) if node["left"] else depth
    d2 = walk_internal(node["right"], depth + 1, stats) if node["right"] else depth
    return max(d1, d2)


def tweet_features(tree):
    """63-dim vector for one rst_tree dict (or None)."""
    per_edu_dim = DISCO_DEPTH * (1 + len(DISCO_LABELS))       # 40
    stats_dim   = 2 + len(RELATIONS) + 3                       # 23
    if tree is None:
        return np.zeros(per_edu_dim + stats_dim, dtype=np.float32)

    # per-EDU ancestor features, averaged over EDUs
    paths = edu_paths(tree)
    edu_vecs = []
    for path in paths:
        # keep the DISCO_DEPTH most-local levels (nearest ancestors last in path)
        local = path[-DISCO_DEPTH:]
        vec = np.zeros(per_edu_dim, dtype=np.float32)
        # fill from the innermost level outward; zero-pad missing upper levels
        for lvl, (is_nuc, rel2par) in enumerate(reversed(local)):
            off = lvl * (1 + len(DISCO_LABELS))
            vec[off] = is_nuc
            idx = DISCO2INT.get(rel2par)
            if idx is not None:
                vec[off + 1 + idx] = 1.0
        edu_vecs.append(vec)
    per_edu = np.mean(edu_vecs, axis=0) if edu_vecs else np.zeros(per_edu_dim, dtype=np.float32)

    # global tree stats
    internal = []
    max_depth = walk_internal(tree, 0, internal)
    n_edus = len(paths)
    rel_counts = np.zeros(len(RELATIONS), dtype=np.float32)
    nuc_counts = np.zeros(3, dtype=np.float32)                 # NS, SN, NN
    for rel, nuc in internal:
        if rel in REL2INT:
            rel_counts[REL2INT[rel]] += 1
        if nuc in ("NS", "SN", "NN"):
            nuc_counts[("NS", "SN", "NN").index(nuc)] += 1
    stats = np.concatenate([[n_edus, max_depth], rel_counts, nuc_counts]).astype(np.float32)

    return np.concatenate([per_edu, stats])


def feature_names():
    names = []
    for lvl in range(DISCO_DEPTH):
        names.append(f"l{lvl}_nucleus")
        names += [f"l{lvl}_rel_{r}" for r in DISCO_LABELS]
    names += ["n_edus", "tree_depth"]
    names += [f"cnt_{r}" for r in RELATIONS]
    names += ["cnt_NS", "cnt_SN", "cnt_NN"]
    return names


# ── v2 additions: argumentative satellites, nucleus spine, spine bigrams ─────

ARGUMENTATIVE = {"cause", "explanation", "evaluation", "condition", "contrast",
                 "comparison"}
ELABORATIVE   = {"elaboration", "background", "enablement", "manner-means",
                 "summary"}
STRUCTURAL    = {"joint", "same-unit", "textual-organization", "topic-comment",
                 "topic-change", "temporal"}
GROUPS = ["ARG", "ELAB", "STRUCT", "ATTR"]


def rel_group(rel):
    if rel in ARGUMENTATIVE:
        return "ARG"
    if rel in ELABORATIVE:
        return "ELAB"
    if rel == "attribution":
        return "ATTR"
    return "STRUCT"


def nucleus_spine(tree):
    """Follow nucleus children from the root; return list of (relation, nuclearity)
    seen along the spine and the leaf reached (the tweet's most nuclear EDU)."""
    spine, node, leaf_start = [], tree, None
    while node and (node.get("left") or node.get("right")):
        rel = canon(node["relation"])
        nuc = node["nuclearity"]
        spine.append((rel, nuc))
        node = node["left"] if nuc in ("NS", "NN") else node["right"]
    if node:
        leaf_start = node["start"]
    return spine, leaf_start


def satellite_depths(node, depth=0, out=None):
    """(relation, depth, satellite_is_left) for every NS/SN node."""
    if out is None:
        out = []
    if not node.get("left") and not node.get("right"):
        return out
    nuc = node["nuclearity"]
    if nuc in ("NS", "SN"):
        out.append((canon(node["relation"]), depth, nuc == "SN"))
    for c in (node["left"], node["right"]):
        if c:
            satellite_depths(c, depth + 1, out)
    return out


def tweet_features_v2(tree, text_len):
    """~40 extra dims: argumentative-satellite profile, nucleus-spine stats,
    coarse-group spine bigrams, root-relation one-hot."""
    n_arg_rel = len(ARGUMENTATIVE)
    arg_rels = sorted(ARGUMENTATIVE)
    dim = (n_arg_rel * 3          # per arg relation: present, min_depth_norm, sat_before_nucleus
           + len(RELATIONS)       # root relation one-hot
           + 6                    # spine stats
           + len(GROUPS) ** 2)    # spine group bigrams
    if tree is None:
        return np.zeros(dim, dtype=np.float32)

    sats = satellite_depths(tree)
    depth_max = max([d for _, d, _ in sats], default=0) + 1
    arg_feats = []
    for rel in arg_rels:
        hits = [(d, left) for r, d, left in sats if r == rel]
        if hits:
            arg_feats += [1.0, 1.0 - min(d for d, _ in hits) / depth_max,
                          float(any(left for _, left in hits))]
        else:
            arg_feats += [0.0, 0.0, 0.0]

    root_rel = np.zeros(len(RELATIONS), dtype=np.float32)
    r = canon(tree["relation"])
    if r in REL2INT:
        root_rel[REL2INT[r]] = 1.0

    spine, leaf_start = nucleus_spine(tree)
    edus = []
    collect = edu_paths(tree)
    n_edus = len(collect)
    depth = 0
    stats_tmp = []
    tree_depth = walk_internal(tree, 0, stats_tmp)
    spine_stats = [
        len(spine),
        len(spine) / max(tree_depth, 1),
        (leaf_start or 0) / max(text_len, 1),          # rel. position of nuclear EDU
        sum(1 for rel, _ in spine if rel in ARGUMENTATIVE) / max(len(spine), 1),
        sum(1 for _, nuc in spine if nuc == "NN") / max(len(spine), 1),
        1.0 if spine and spine[0][0] in ARGUMENTATIVE else 0.0,  # root is argumentative
    ]

    bigrams = np.zeros((len(GROUPS), len(GROUPS)), dtype=np.float32)
    gseq = [rel_group(rel) for rel, _ in spine]
    for a, b in zip(gseq, gseq[1:]):
        bigrams[GROUPS.index(a), GROUPS.index(b)] += 1.0

    return np.concatenate([arg_feats, root_rel, spine_stats,
                           bigrams.flatten()]).astype(np.float32)


def feature_names_v2():
    names = []
    for rel in sorted(ARGUMENTATIVE):
        names += [f"arg_{rel}_present", f"arg_{rel}_shallowness", f"arg_{rel}_sat_left"]
    names += [f"root_rel_{r}" for r in RELATIONS]
    names += ["spine_len", "spine_depth_ratio", "nuclear_edu_pos",
              "spine_arg_frac", "spine_nn_frac", "root_is_arg"]
    names += [f"spine_bi_{a}_{b}" for a in GROUPS for b in GROUPS]
    return names


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", default=TREES)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    rows, rows_v2 = [], []
    unknown = set()
    with open(args.trees) as f:
        for line in f:
            rec = json.loads(line)
            tree = rec["rst_tree"]
            # track unmapped relation labels for sanity
            if tree is not None:
                stack = [tree]
                while stack:
                    n = stack.pop()
                    if n.get("left") or n.get("right"):
                        r = canon(n["relation"])
                        if r not in REL2INT and r != "span":
                            unknown.add(n["relation"])
                        stack += [c for c in (n["left"], n["right"]) if c]
            v1 = tweet_features(tree)
            v2 = tweet_features_v2(tree, len(rec["tweet_text"] or ""))
            rows.append({"id": rec["id"], **dict(zip(feature_names(), v1))})
            rows_v2.append({"id": rec["id"],
                            **dict(zip(feature_names(), v1)),
                            **dict(zip(feature_names_v2(), v2))})

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    df2 = pd.DataFrame(rows_v2)
    df2.to_csv(args.out.replace(".csv", "_v2.csv"), index=False)
    print(f"Saved {args.out}  shape={df.shape}  (id + {df.shape[1]-1} features)")
    print(f"Saved {args.out.replace('.csv', '_v2.csv')}  shape={df2.shape}  "
          f"(id + {df2.shape[1]-1} features)")
    if unknown:
        print("WARNING unmapped relations:", unknown)
    nz = (df.drop(columns='id') != 0).any(axis=1).sum()
    print(f"rows with non-zero features: {nz}")
    print("single-EDU rows (n_edus==1):", (df['n_edus'] == 1).sum())
    print("feature means (stats block):")
    print(df[["n_edus", "tree_depth", "cnt_NS", "cnt_SN", "cnt_NN"]].describe().loc[["mean", "max"]])


if __name__ == "__main__":
    main()
