"""
fig metric_curves.{pdf,png} (Final/figures/) — every important
disagreement metric as a function of training-pool size (OOF, honest CV),
one line per system.

Sizes 300/600/900/1334, repeat draws (4/3/3/1, same stratified subsets
across systems). Systems: textonly soft, textonly hard, gated v9 (fz6),
betabin (runs added when present). Metrics per panel: hard F1 (tuned
per-fold preds), Manhattan, consensus separation, ambiguity Spearman,
soft-ECE, vote replication, dissent AUC (raw), per-vote rho* (annotator-
conditioned d*, leave-one-out profiles recomputed per subsample pool).

Points = individual draws (jittered x), line = mean per size.
Outputs figures/metric_curves.{pdf,png} + repackaged/metric_curves.csv.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, roc_auc_score

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
FIG = f"{BASE}/figures"
OUT = f"{BASE}/results/repackaged"
EPS = 1e-6

INK = "#1a202c"
MUTED = "#718096"
GRID = "#e2e8f0"
COLORS = {"classical": "#718096", "text-only soft": "#dd6b20",
          "text-only hard": "#805ad5", "gated RST": "#2f855a",
          "betabin": "#2b6cb0"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman",
                   "Liberation Serif", "DejaVu Serif"],
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.linewidth": 0.6,
    "text.color": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK,
})

SIZES = [300, 600, 900, 1334]
DRAWS = {300: ["", "d1", "d2", "d3"], 600: ["", "d1", "d2"],
         900: ["", "d1", "d2"], 1334: [""]}
SYSTEMS = {
    "text-only soft": lambda s, d: (f"textonly_ss{s}{d}_esl_soft"
                                    if s != 1334 else "textonly_esl_soft"),
    "text-only hard": lambda s, d: (f"textonly_ss{s}{d}_esl_hard"
                                    if s != 1334 else "textonly_esl_hard"),
    "gated RST": lambda s, d: (f"gated_v9_fz6_ss{s}{d}_esl_soft"
                               if s != 1334 else "gated_v9_fz6_esl_soft"),
    "betabin": lambda s, d: (f"betabin_ss{s}{d}_esl_soft"
                             if s != 1334 else "betabin_esl_soft"),
}

ANN = [f"ann{j}_label" for j in range(1, 6)]
PROBS_DIR = f"{OUT}/shallow_curve_probs"


def classical_probs(size, dr):
    """OOF probs for TF-IDF+v9+tropes LogReg on the EXACT subsample subset
    (ids + fold assignment read from the textonly soft run). Cached."""
    os.makedirs(PROBS_DIR, exist_ok=True)
    cache = f"{PROBS_DIR}/probs_{size}{dr or 'd42'}.csv"
    if os.path.exists(cache):
        return pd.read_csv(cache, dtype={"id": str})
    ref = ("textonly_esl_soft" if size == 1334
           else f"textonly_ss{size}{dr}_esl_soft")
    sub = pd.read_csv(f"{BASE}/results/{ref}/oof_predictions.csv",
                      dtype={"id": str})[["id", "fold", "hard", "p_soft"]]
    lab = pd.read_csv(f"{BASE}/labels.csv", dtype={"id": str})
    lab["tweet_text"] = lab["tweet_text"].fillna("")
    sub = sub.merge(lab[["id", "tweet_text"]], on="id")

    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def feat(fname):
        f = pd.read_csv(f"{BASE}/{fname}", dtype={"id": str})
        return sub[["id"]].merge(f, on="id", how="left").fillna(0.0) \
            .drop(columns="id").values.astype(float)

    dense = np.hstack([feat("rst_features_v9.csv"),
                       feat("trope_features.csv")])
    y, folds = sub["hard"].values, sub["fold"].values
    texts = sub["tweet_text"].values
    p = np.zeros(len(sub))
    for k in sorted(np.unique(folds)):
        tr, te = folds != k, folds == k
        vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                             min_df=2, sublinear_tf=True)
        sc = StandardScaler().fit(dense[tr])
        Xtr = hstack([vw.fit_transform(texts[tr]), vc.fit_transform(texts[tr]),
                      csr_matrix(sc.transform(dense[tr]))]).tocsr()
        Xte = hstack([vw.transform(texts[te]), vc.transform(texts[te]),
                      csr_matrix(sc.transform(dense[te]))]).tocsr()
        clf = LogisticRegression(max_iter=5000, class_weight="balanced")
        clf.fit(Xtr, y[tr])
        p[te] = clf.predict_proba(Xte)[:, 1]
    out = sub[["id", "hard", "p_soft"]].copy()
    out["p_enth"] = p
    out["pred"] = (p >= 0.5).astype(int)   # LogReg native threshold
    out.to_csv(cache, index=False)
    return out


def vote_matrix():
    full = pd.read_csv(f"{BASE}/full_dataset.csv", dtype={"id": str})
    v = (full[ANN].apply(lambda c: c.astype(str).str.lower()
                         .ne("none")).astype(int))
    v.insert(0, "id", full["id"])
    return v.set_index("id")


def dstar_for(V):
    """Annotator-conditioned deviation, leave-one-out, Laplace a=1."""
    n = len(V)
    ctx = np.zeros((n, 5), int)
    beh = np.zeros((n, 5), int)
    for j in range(5):
        peers = np.delete(V, j, axis=1)
        s = peers.sum(1)
        ctx[:, j] = np.where((s == 0) | (s == 4), 0,
                             np.where(s == 2, 2, 1))
        maj = (s >= 3).astype(int)
        beh[:, j] = np.where(ctx[:, j] == 2, V[:, j],
                             (V[:, j] != maj).astype(int))
    N = np.zeros((5, 3)); K = np.zeros((5, 3))
    for j in range(5):
        for c in range(3):
            m = ctx[:, j] == c
            N[j, c] = m.sum(); K[j, c] = beh[m, j].sum()
    d = np.zeros((n, 5))
    for j in range(5):
        c = ctx[:, j]
        p1 = (K[j, c] - beh[:, j] + 1) / (np.maximum(N[j, c] - 1, 0) + 2)
        d[:, j] = 1 - np.where(beh[:, j] == 1, p1, 1 - p1)
    return d


def metrics_for(run, votes):
    f = f"{BASE}/results/{run}/oof_predictions.csv"
    if not os.path.exists(f):
        return None
    return metrics_from_df(pd.read_csv(f, dtype={"id": str}), votes)


def metrics_from_df(d, votes):
    p, q, y = d["p_enth"].values, d["p_soft"].values, d["hard"].values
    man = np.abs(p - q)
    H = -(q * np.log2(np.clip(q, EPS, 1)) +
          (1 - q) * np.log2(np.clip(1 - q, EPS, 1)))
    unc = 1 - np.abs(2 * p - 1)
    bins = np.clip((p * 10).astype(int), 0, 9)
    ece = sum((bins == b).mean() * abs(p[bins == b].mean()
                                      - q[bins == b].mean())
              for b in range(10) if (bins == b).sum())
    rng = np.random.RandomState(9)
    sims = rng.binomial(5, np.clip(p, 0, 1), size=(200, len(p)))
    obs = np.round(q * 5).astype(int)

    V = votes.loc[d["id"]].values
    S = np.abs(V - p[:, None])
    k = V.sum(1)
    lone, unan = (k == 1) | (k == 4), (k == 0) | (k == 5)
    maj = (k >= 3).astype(int)
    dis = lone[:, None] & (V != maj[:, None])
    con = (lone[:, None] & (V == maj[:, None])) | \
        np.repeat(unan[:, None], 5, axis=1)
    auc = roc_auc_score(np.r_[np.ones(dis.sum()), np.zeros(con.sum())],
                        np.r_[S[dis], S[con]])
    dstar = dstar_for(V)
    return {
        "hard F1 (tuned)": f1_score(y, d["pred"].values, average="macro"),
        "Manhattan": man.mean(),
        "consensus separation": p[q == 1].mean() - p[q == 0].mean(),
        "ambiguity Spearman": spearmanr(unc, H).statistic,
        "soft-ECE": ece,
        "vote replication": float((sims == obs).mean()),
        "dissent AUC": auc,
        r"per-vote $\rho^*$": spearmanr(S.ravel(), dstar.ravel()).statistic,
    }


def main():
    votes = vote_matrix()
    rows = []
    for size in SIZES:
        for dr in DRAWS[size]:
            m = metrics_from_df(classical_probs(size, dr), votes)
            rows.append({"system": "classical", "size": size,
                         "draw": dr or "d42", **m})
            print(f"classical {size}{dr or ''} done", flush=True)
    for sysname, fn in SYSTEMS.items():
        for size in SIZES:
            for dr in DRAWS[size]:
                m = metrics_for(fn(size, dr), votes)
                if m is None:
                    continue
                rows.append({"system": sysname, "size": size,
                             "draw": dr or "d42", **m})
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/metric_curves.csv", index=False)
    counts = df.groupby("system")["size"].count().to_dict()
    print("runs found per system:", counts)

    PANELS = [
        ("hard F1 (tuned)", "verdict", True),
        ("ambiguity Spearman", "where", True),
        ("Manhattan", "depth", False),
        ("vote replication", "depth", True),
        ("soft-ECE", "calibration", False),
        ("consensus separation", "calibration", True),
        ("dissent AUC", "consistency", True),
        (r"per-vote $\rho^*$", "consistency", True),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.55), dpi=300)
    fig.patch.set_facecolor("white")
    xpos = {300: 0, 600: 1, 900: 2, 1334: 3}
    offs = {s: o for s, o in zip(COLORS, (-0.12, -0.06, 0.0, 0.06, 0.12))}
    letters = "abcdefgh"
    for k, (ax, (met, quest, up)) in enumerate(zip(axes.ravel(), PANELS)):
        ax.set_facecolor("white")
        for sysname, color in COLORS.items():
            sub = df[df["system"] == sysname]
            if not len(sub):
                continue
            xs, means, sds = [], [], []
            for size in SIZES:
                v = sub.loc[sub["size"] == size, met].values
                if not len(v):
                    continue
                xs.append(xpos[size])
                means.append(v.mean())
                sds.append(v.std(ddof=1) if len(v) > 1 else 0.0)
            xs, means, sds = map(np.array, (xs, means, sds))
            ax.fill_between(xs, means - sds, means + sds, color=color,
                            alpha=0.13, lw=0, zorder=2)
            ax.plot(xs, means, color=color, lw=1.2, marker="o", ms=2.4,
                    mec="white", mew=0.35, zorder=3, label=sysname)
        arrow = r"$\uparrow$" if up else r"$\downarrow$"
        ax.set_title(f"({letters[k]})  {met} {arrow}", pad=3, loc="left",
                     fontsize=7)
        ax.text(0.985, 0.975, quest, transform=ax.transAxes, ha="right",
                va="top", fontsize=6, color=MUTED, fontstyle="italic")
        ax.set_xticks(range(4))
        ax.set_xticklabels(["300", "600", "900", "1334"])
        ax.set_xlim(-0.45, 3.45)
        ax.tick_params(length=2, pad=1.5)
        ax.grid(axis="y", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color(MUTED)
        ax.spines["bottom"].set_color(MUTED)
    for ax in axes[1]:
        ax.set_xlabel("training-pool size", labelpad=2, fontsize=6.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", frameon=False,
               ncol=5, fontsize=6.5, handletextpad=0.4, columnspacing=1.2,
               bbox_to_anchor=(0.5, -0.015))
    fig.tight_layout(pad=0.4, h_pad=1.2, rect=(0, 0.045, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/metric_curves.{ext}", bbox_inches="tight")
    print(f"saved {FIG}/metric_curves.pdf/.png")

    print("\nper-size means:")
    print(df.groupby(["system", "size"])[[m for m, _, _ in PANELS]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
