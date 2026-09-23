"""
Reconstruct richer "weighted trope-specific features" (the old paper's
description; exact recipe unknown) on the CURRENT labels, and test whether
any variant restores the trope contribution on top of TF-IDF.

Variants:
  flags        — the 9 binary gold flags (reference, = claim2_shallow)
  lifted       — flags weighted by the trope's enthymeme lift
                 P(enth|trope)/P(enth), fitted on the TRAINING FOLDS only,
                 plus 2 aggregates (n_tropes, summed lift score)  [11 dims]
  lexicon      — per-trope keyword-match counts (hand lexicons, continuous,
                 log1p), no gold flags involved  [9 dims]
  flags+lex    — gold flags + lexicon counts + aggregates  [20 dims]

Each variant: alone, + paper TF-IDF (unigram/stopword/5k), + strong TF-IDF
(word 1-2g + char 3-5g). LogReg + LinearSVC, neural CV fold partition,
macro-F1.

Output: claim2_trope_variants_table.csv
"""

import os
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = f"{BASE}/results/repackaged"

LEX = {
    "time_will_tell": ["time will tell", "long term", "long-term", "we'll see",
                       "wait and see", "years from now", "remains to be seen",
                       "see what happens", "in a few years", "too soon",
                       "too early"],
    "distrust_experts": ["experts", "scientists", "so-called", "fauci", "cdc",
                         "the who", "msm", "mainstream media", "propaganda",
                         "shill", "paid off", "corrupt", "lying", "lies",
                         "don't trust", "cant trust", "can't trust", "fake"],
    "too_fast": ["rushed", "warp speed", "untested", "experimental",
                 "too fast", "too quickly", "months not years", "trials",
                 "guinea pig", "lab rat"],
    "natural_better": ["natural", "immune system", "natural immunity",
                       "organic", "god given", "god-given", "chemicals",
                       "toxins", "toxic", "ingredients", "aborted"],
    "liberty_freedom": ["freedom", "liberty", "my body", "my choice",
                        "mandate", "mandatory", "forced", "coerc", "consent",
                        "tyranny", "rights", "government control",
                        "no one should be forced"],
    "hidden_motives": ["big pharma", "profit", "agenda", "billions", "gates",
                       "depopulation", "microchip", "tracking", "conspiracy",
                       "they don't want you", "follow the money", "hidden",
                       "cover up", "cover-up"],
    "scapegoat": ["blame", "fault", "the unvaccinated", "antivax",
                  "anti-vax", "because of them", "spreading it", "china"],
    "defend_weak": ["children", "kids", "babies", "elderly", "vulnerable",
                    "protect the", "harm", "injur", "vaers", "side effects",
                    "died", "deaths", "myocarditis"],
    "wicked_fairness": ["unfair", "why should", "hypocri", "double standard",
                        "rules for thee", "exempt", "but not for",
                        "meanwhile"],
}


def lexicon_counts(texts):
    X = np.zeros((len(texts), len(LEX)))
    low = [str(t).lower() for t in texts]
    for j, (_, kws) in enumerate(LEX.items()):
        pats = [re.compile(re.escape(k)) for k in kws]
        for i, t in enumerate(low):
            X[i, j] = sum(len(p.findall(t)) for p in pats)
    return np.log1p(X)


def main():
    oof = pd.read_csv(f"{BASE}/results/textonly_esl_soft/oof_predictions.csv",
                      dtype={"id": str})
    lab = pd.read_csv(f"{BASE}/labels.csv", dtype={"id": str})
    lab["tweet_text"] = lab["tweet_text"].fillna("")
    df = oof[["id", "fold", "hard"]].merge(
        lab[["id", "tweet_text"]], on="id", how="left")
    y, folds, texts = df["hard"].values, df["fold"].values, \
        df["tweet_text"].values

    flags = df[["id"]].merge(pd.read_csv(f"{BASE}/trope_features.csv",
                                         dtype={"id": str}),
                             on="id", how="left").fillna(0.0) \
        .drop(columns="id").values.astype(float)
    lex = lexicon_counts(texts)

    def lifted(tr_mask):
        """flags x fold-fitted lift + aggregates; safe: lifts from train folds."""
        base = y[tr_mask].mean()
        w = np.ones(flags.shape[1])
        for j in range(flags.shape[1]):
            m = (flags[:, j] == 1) & tr_mask
            if m.sum() >= 10:
                w[j] = (y[m].mean() / base)
        Xw = flags * w
        return np.column_stack([Xw, flags.sum(1), Xw.sum(1)])

    MODELS = {"logreg": lambda: LogisticRegression(max_iter=5000,
                                                   class_weight="balanced"),
              "linsvm": lambda: LinearSVC(class_weight="balanced",
                                          max_iter=20000)}

    def vec_weak():
        return [TfidfVectorizer(max_features=5000, stop_words="english")]

    def vec_strong():
        return [TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                sublinear_tf=True),
                TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                min_df=2, sublinear_tf=True)]

    VARIANTS = {"flags": lambda tr: flags,
                "lifted": lifted,
                "lexicon": lambda tr: lex,
                "flags+lex": lambda tr: np.column_stack(
                    [flags, lex, flags.sum(1), lex.sum(1)])}
    TEXTS = {"alone": None, "+paper tfidf": vec_weak,
             "+strong tfidf": vec_strong}

    rows = []
    for vname, make_feats in VARIANTS.items():
        for tname, make_vecs in TEXTS.items():
            for mname, make_clf in MODELS.items():
                pred = np.zeros(len(y), dtype=int)
                for k in sorted(np.unique(folds)):
                    tr, te = folds != k, folds == k
                    F = make_feats(tr)
                    sc = StandardScaler().fit(F[tr])
                    parts_tr = [csr_matrix(sc.transform(F[tr]))]
                    parts_te = [csr_matrix(sc.transform(F[te]))]
                    if make_vecs:
                        for v in make_vecs():
                            parts_tr.insert(0, v.fit_transform(texts[tr]))
                            parts_te.insert(0, v.transform(texts[te]))
                    Xtr = hstack(parts_tr).tocsr()
                    Xte = hstack(parts_te).tocsr()
                    clf = make_clf()
                    clf.fit(Xtr, y[tr])
                    pred[te] = clf.predict(Xte)
                f1 = f1_score(y, pred, average="macro")
                rows.append({"tropes": vname, "text": tname, "model": mname,
                             "macro_f1": round(f1, 4)})
                print(f"  {vname:10s} {tname:14s} {mname:7s} F1 {f1:.4f}",
                      flush=True)

    pd.DataFrame(rows).to_csv(f"{OUT}/claim2_trope_variants_table.csv",
                              index=False)
    print("saved claim2_trope_variants_table.csv")


if __name__ == "__main__":
    main()
