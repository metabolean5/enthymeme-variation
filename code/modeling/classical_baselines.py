"""
Paper §Classical Approaches gap-fill (2026-08-17): shallow models on ALL
combinations of {strong TF-IDF, RST v9 (24d chosen rep), tropes (9 flags)},
evaluated (a) OOF on the neural CV's exact 5-fold partition over the 1,334
train+dev pool and (b) on the 148-item test split (fit on the full pool).

TF-IDF = the "strong" text rep from claim2_text_shallow: word 1-2-grams +
char_wb 3-5-grams, min_df=2, sublinear TF (fit inside each fold / on the
pool only — never on test). Dense blocks are standard-scaled in-fold and
hstacked with the sparse text block. Models: balanced LogReg + LinearSVC.
Extra row: the full combo with tropes as flags+lexicon-counts (the best
shallow trope variant from claim2_trope_variants).

OOF bootstrap: paired 5,000-resample 95% CI vs tfidf-alone (logreg).
Output: claim2_v9_combos_table.csv
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

_CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in [_CODE] + [os.path.join(_CODE, _s) for _s in
                     ("modeling", "metrics", "analysis", "plots")]:
    if _d not in sys.path:
        sys.path.insert(0, _d)
from trope_variants import lexicon_counts  # noqa: E402  (same LEX)

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = f"{BASE}/results/repackaged"
RNG = np.random.RandomState(11)
N_BOOT = 5000

MODELS = {
    "logreg": lambda: LogisticRegression(max_iter=5000,
                                         class_weight="balanced"),
    "linsvm": lambda: LinearSVC(class_weight="balanced", max_iter=20000),
}


def dense(fname, ids):
    f = pd.read_csv(f"{BASE}/{fname}", dtype={"id": str})
    m = ids.merge(f, on="id", how="left").fillna(0.0)
    return m.drop(columns="id").values.astype(float)


def flags_lex(flags, lex):
    # identical to claim2_trope_variants "flags+lex": 9+9 dims + 2 aggregates
    return np.column_stack([flags, lex, flags.sum(1), lex.sum(1)])


def make_xy():
    lab = pd.read_csv(f"{BASE}/labels.csv", dtype={"id": str})
    lab["tweet_text"] = lab["tweet_text"].fillna("")
    pool = lab[lab["split"] != "test"].reset_index(drop=True)
    test = lab[lab["split"] == "test"].reset_index(drop=True)
    oof = pd.read_csv(f"{BASE}/results/textonly_esl_soft/oof_predictions.csv",
                      dtype={"id": str})
    pool = pool.drop(columns=["fold"]).merge(oof[["id", "fold"]], on="id")
    assert len(pool) == 1334 and len(test) == 148
    return pool, test


def fit_block(texts_tr, texts_te, dense_tr, dense_te, use_tfidf):
    blocks_tr, blocks_te = [], []
    if use_tfidf:
        vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                             min_df=2, sublinear_tf=True)
        blocks_tr += [vw.fit_transform(texts_tr), vc.fit_transform(texts_tr)]
        blocks_te += [vw.transform(texts_te), vc.transform(texts_te)]
    if dense_tr is not None:
        sc = StandardScaler().fit(dense_tr)
        blocks_tr.append(csr_matrix(sc.transform(dense_tr)))
        blocks_te.append(csr_matrix(sc.transform(dense_te)))
    return hstack(blocks_tr).tocsr(), hstack(blocks_te).tocsr()


def main():
    pool, test = make_xy()
    y, folds = pool["hard"].values, pool["fold"].values
    y_test = test["hard"].values

    v9_pool = dense("rst_features_v9.csv", pool[["id"]])
    v9_test = dense("rst_features_v9.csv", test[["id"]])
    tp_pool = dense("trope_features.csv", pool[["id"]])
    tp_test = dense("trope_features.csv", test[["id"]])
    fl_pool = flags_lex(tp_pool, lexicon_counts(pool["tweet_text"].values))
    fl_test = flags_lex(tp_test, lexicon_counts(test["tweet_text"].values))

    COMBOS = {
        "v9": (False, [v9_pool], [v9_test]),
        "tropes": (False, [tp_pool], [tp_test]),
        "v9+tropes": (False, [v9_pool, tp_pool], [v9_test, tp_test]),
        "tfidf": (True, [], []),
        "tfidf+v9": (True, [v9_pool], [v9_test]),
        "tfidf+tropes": (True, [tp_pool], [tp_test]),
        "tfidf+v9+tropes": (True, [v9_pool, tp_pool], [v9_test, tp_test]),
        "tfidf+tropes(flags+lex)": (True, [fl_pool], [fl_test]),
        "tfidf+v9+tropes(flags+lex)": (True, [v9_pool, fl_pool],
                                       [v9_test, fl_test]),
    }

    preds, rows = {}, []
    for cname, (use_tfidf, dtr, dte) in COMBOS.items():
        d_pool = np.hstack(dtr) if dtr else None
        d_test = np.hstack(dte) if dte else None
        for mname, make in MODELS.items():
            oofp = np.zeros(len(y), dtype=int)
            for k in sorted(np.unique(folds)):
                tr, te = folds != k, folds == k
                Xtr, Xte = fit_block(
                    pool["tweet_text"].values[tr],
                    pool["tweet_text"].values[te],
                    None if d_pool is None else d_pool[tr],
                    None if d_pool is None else d_pool[te], use_tfidf)
                clf = make()
                clf.fit(Xtr, y[tr])
                oofp[te] = clf.predict(Xte)
            Xtr, Xte = fit_block(pool["tweet_text"].values,
                                 test["tweet_text"].values,
                                 d_pool, d_test, use_tfidf)
            clf = make()
            clf.fit(Xtr, y)
            tpred = clf.predict(Xte)
            f_oof = f1_score(y, oofp, average="macro")
            f_test = f1_score(y_test, tpred, average="macro")
            preds[f"{cname}|{mname}"] = oofp
            rows.append({"features": cname, "model": mname,
                         "oof_macro_f1": round(f_oof, 4),
                         "test_macro_f1": round(f_test, 4)})
            print(f"{cname:28s} {mname:7s} OOF {f_oof:.4f}  "
                  f"TEST {f_test:.4f}", flush=True)

    ref = preds["tfidf|logreg"]
    f_ref = f1_score(y, ref, average="macro")
    for r in rows:
        p = preds[f"{r['features']}|{r['model']}"]
        d = np.empty(N_BOOT)
        for i in range(N_BOOT):
            idx = RNG.randint(0, len(y), len(y))
            d[i] = (f1_score(y[idx], p[idx], average="macro")
                    - f1_score(y[idx], ref[idx], average="macro"))
        lo, hi = np.percentile(d, [2.5, 97.5])
        r["d_oof_vs_tfidf"] = round(r["oof_macro_f1"] - f_ref, 4)
        r["boot95_lo"], r["boot95_hi"] = round(lo, 4), round(hi, 4)

    tab = pd.DataFrame(rows)
    tab.to_csv(f"{OUT}/claim2_v9_combos_table.csv", index=False)
    print(f"\nSaved {OUT}/claim2_v9_combos_table.csv")


if __name__ == "__main__":
    main()
