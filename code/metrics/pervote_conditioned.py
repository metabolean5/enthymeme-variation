"""
Annotator-conditioned per-vote metric (paper sec:pervote extension).

Raw peer deviation d = |v - mean(peers)| treats all dissents alike: every
lone dissenter gets d = 1.0 whoever they are. But the five annotators
differ (defection rates .036-.161): a dissent by a habitual minority
reader is expected; the same dissent by a conformist is anomalous.

d* = improbability of the observed vote under the annotator's own
leave-one-tweet-out behavioral profile, conditioned on the peer context:
  context c(peers) = "4-0" (peers unanimous) | "3-1" | "2-2"
  for 4-0 / 3-1:  behavior = defect (v != peer majority);
                  P^(defect | j, c) from all OTHER pool tweets,
                  Laplace-smoothed (alpha=1): (k+1)/(n+2)
  for 2-2:        no peer majority; behavior = the vote itself;
                  P^(v=1 | j, 2-2), same smoothing
  d*_ij = 1 - P^(observed behavior)   (rank-equivalent to -log P^)

Outputs pervote_conditioned.csv (+ stdout):
  per model: rho  = Spearman(s, d)   [current metric]
             rho* = Spearman(s, d*)  [conditioned]
  annotator profile table (5 x 3), Spearman(d, d*), top-20 forgiven
  dissents (d high, d* low) joined with disagreement_classes.csv.
Pool = the 1,334 train+dev tweets (OOF preds); profiles never use the
tweet being scored, and never use test.
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = f"{BASE}/results/repackaged"
ALPHA = 1.0  # Laplace

RUNS = {"textonly": "textonly_esl_soft",
        "betabin": "betabin_esl_soft",
        "gated_rst": "gated_v3_fz6_esl_soft"}
COLS = [f"ann{j}_label" for j in range(1, 6)]


def load_pool():
    full = pd.read_csv(f"{BASE}/full_dataset.csv", dtype={"id": str})
    votes = (full[COLS].apply(lambda c: c.astype(str).str.lower()
                              .ne("none")).astype(int))
    votes.insert(0, "id", full["id"])
    lab = pd.read_csv(f"{BASE}/labels.csv", dtype={"id": str})
    pool_ids = lab.loc[lab["split"] != "test", "id"]
    return votes[votes["id"].isin(pool_ids)].reset_index(drop=True)


def contexts_and_behavior(V):
    """Per vote: peer context code (0='4-0',1='3-1',2='2-2') and observed
    behavior (defect 0/1 for ctx 0/1; the vote itself for ctx 2)."""
    n = len(V)
    ctx = np.zeros((n, 5), dtype=int)
    beh = np.zeros((n, 5), dtype=int)
    for j in range(5):
        peers = np.delete(V, j, axis=1)
        s = peers.sum(1)
        ctx[:, j] = np.where((s == 0) | (s == 4), 0,
                             np.where(s == 2, 2, 1))
        maj = (s >= 3).astype(int)          # defined for ctx 0/1
        beh[:, j] = np.where(ctx[:, j] == 2, V[:, j],
                             (V[:, j] != maj).astype(int))
    return ctx, beh


def main():
    votes = load_pool()
    V = votes[COLS].values
    ids = votes["id"].values
    n = len(V)
    assert n == 1334
    ctx, beh = contexts_and_behavior(V)

    # global counts per (annotator, context): n cell, k "behavior=1"
    N = np.zeros((5, 3)); K = np.zeros((5, 3))
    for j in range(5):
        for c in range(3):
            m = ctx[:, j] == c
            N[j, c] = m.sum(); K[j, c] = beh[m, j].sum()

    print("annotator profiles (leave-one-out base counts, full pool):")
    print("  ctx 4-0 / 3-1: P(defect);  ctx 2-2: P(vote=enthymeme)")
    prof_rows = []
    for j in range(5):
        r = {"annotator": f"ann{j+1}"}
        for c, cname in enumerate(["4-0", "3-1", "2-2"]):
            r[f"rate_{cname}"] = round((K[j, c] + ALPHA)
                                       / (N[j, c] + 2 * ALPHA), 3)
            r[f"n_{cname}"] = int(N[j, c])
        prof_rows.append(r)
        print(f"  {r}")
    small = [(r['annotator'], c) for r in prof_rows
             for c in ("4-0", "3-1", "2-2") if r[f"n_{c}"] < 30]
    print(f"cells with n<30 (Laplace alpha={ALPHA} applied everywhere):"
          f" {small if small else 'none'}")

    # leave-one-tweet-out d*: subtract the scored vote from its own cell
    d_star = np.zeros((n, 5))
    d_raw = np.zeros((n, 5))
    for j in range(5):
        peers = np.delete(V, j, axis=1)
        d_raw[:, j] = np.abs(V[:, j] - peers.mean(1))
        c = ctx[:, j]
        n_loo = N[j, c] - 1
        k_loo = K[j, c] - beh[:, j]
        p_beh1 = (k_loo + ALPHA) / (n_loo + 2 * ALPHA)
        p_obs = np.where(beh[:, j] == 1, p_beh1, 1 - p_beh1)
        d_star[:, j] = 1 - p_obs

    rho_dd = spearmanr(d_raw.ravel(), d_star.ravel()).statistic
    print(f"\nSpearman(d, d*) over {n*5} votes: {rho_dd:.3f}")

    rows = []
    for name, run in RUNS.items():
        oof = pd.read_csv(f"{BASE}/results/{run}/oof_predictions.csv",
                          dtype={"id": str})
        m = votes[["id"]].merge(oof[["id", "p_enth"]], on="id")
        p = m["p_enth"].values
        s = np.abs(V - p[:, None])
        rho = spearmanr(s.ravel(), d_raw.ravel()).statistic
        rho_c = spearmanr(s.ravel(), d_star.ravel()).statistic
        rows.append({"model": name, "rho_raw": round(rho, 3),
                     "rho_conditioned": round(rho_c, 3),
                     "delta": round(rho_c - rho, 3)})
        print(f"{name}: rho(s,d) {rho:.3f}  ->  rho*(s,d*) {rho_c:.3f}"
              f"  (delta {rho_c - rho:+.3f})")

    # forgiven dissents: d high, d* low
    cls = pd.read_csv(f"{BASE}/disagreement_classes.csv",
                      dtype={"id": str}).set_index("id")["cls"]
    flat = []
    for j in range(5):
        for i in range(n):
            flat.append({"id": ids[i], "annotator": f"ann{j+1}",
                         "votes": "".join(map(str, V[i])),
                         "vote": V[i, j], "ctx": ["4-0", "3-1", "2-2"][ctx[i, j]],
                         "d": round(d_raw[i, j], 3),
                         "d_star": round(d_star[i, j], 3),
                         "gap": round(d_raw[i, j] - d_star[i, j], 3),
                         "cls_proxy": cls.get(ids[i], "?")})
    flat = pd.DataFrame(flat).sort_values("gap", ascending=False)
    top = flat.head(20)
    print("\ntop-20 forgiven votes (d high, d* low; cls is PROXY label):")
    print(top.to_string(index=False))
    print("\nforgiven-top-100 annotator mix:",
          flat.head(100)["annotator"].value_counts().to_dict())
    print("forgiven-top-100 proxy-class mix:",
          flat.head(100)["cls_proxy"].value_counts().to_dict())

    pd.DataFrame(rows).to_csv(f"{OUT}/pervote_conditioned.csv", index=False)
    pd.DataFrame(prof_rows).to_csv(
        f"{OUT}/pervote_annotator_profiles.csv", index=False)
    top.to_csv(f"{OUT}/pervote_forgiven_top20.csv", index=False)
    print(f"\nsaved {OUT}/pervote_conditioned.csv, "
          f"pervote_annotator_profiles.csv, pervote_forgiven_top20.csv")


if __name__ == "__main__":
    main()
