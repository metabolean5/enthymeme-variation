"""
Colored LaTeX table (tables/failure_two_profiles_table.tex) for the two
consensus-pole failure profiles (paper sec:error_cases): the calibration
no-commitment criterion (probability on the wrong half of the scale or
> .35 from the majority pole, in all four transformers) applied to the
consensus bands 0/5+1/5 and 4/5+5/5, profiled against the committed
tweets of the same bands. 24 v9 dims, conventions of
tables/where_failure_profile_table.tex (cellcolor green/red, intensity
|delta|/.30*60 floor 5 cap 60, p<.001 collapsed, rows ranked by max
|delta| across the two profiles); per-band counts in the headers.
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

RUNS = {"to": "textonly_esl_soft", "hd": "textonly_esl_hard",
        "gt": "gated_v9_fz6_esl_soft", "bb": "betabin_esl_soft"}

TEX = {"cause satellite": r"\textsc{cause} satellite",
       "explanation satellite": r"\textsc{explanation} satellite",
       "condition satellite": r"\textsc{condition} satellite",
       "evaluation satellite": r"\textsc{evaluation} satellite",
       "contrast satellite": r"\textsc{contrast} satellite",
       "comparison satellite": r"\textsc{comparison} satellite",
       "ARG share of satellites": r"\textsc{arg} share of satellites",
       "shallowest-ARG span": r"Shallowest-\textsc{arg} span",
       "SN support-first": "SN support-first",
       "spine ratio": "Spine ratio",
       "NN share": "NN share",
       "elaboration share": r"\textsc{elaboration} share",
       "max-relation share": "Max-relation share",
       "relation diversity": "Relation diversity",
       "topic-comment present": r"\textsc{topic--comment} present",
       "asyndeton": "Asyndeton",
       "joint at root": r"\textsc{joint} at root",
       "embedded joint": r"Embedded \textsc{joint}",
       "attribution share": r"\textsc{attribution} share",
       "attribution present": r"\textsc{attribution} present",
       "judgment w/o reason": "Judgment without reason",
       "judgment AND reason": "Judgment and reason",
       "NS share": "NS share",
       "SN share": "SN share"}
V9 = {f"v9_{i}": n for i, n in enumerate(TEX)}


def num(x):
    s = f"{x:.2f}"
    return s.replace("0.", ".", 1) if s.startswith("0.") else s


def pfmt(p):
    if p < .001:
        return "$<$.001"
    if p > .99:
        return "$>$.99"
    s = f"{p:.3f}" if p < .1 else f"{p:.2f}"
    return s.lstrip("0")


def stats(a, b):
    binary = set(np.unique(np.r_[a, b])) <= {0.0, 1.0}
    if binary:
        p = fisher_exact([[int(a.sum()), int(len(a) - a.sum())],
                          [int(b.sum()), int(len(b) - b.sum())]])[1]
        delta = a.mean() - b.mean()
    else:
        delta = (a[:, None] > b[None, :]).mean() - \
                (a[:, None] < b[None, :]).mean()
        p = mannwhitneyu(a, b).pvalue
    return a.mean(), b.mean(), delta, p


def cells(sm, rm, d, p):
    col = "green" if d >= 0 else "red"
    inten = min(60, max(5, round(abs(d) / .30 * 60)))
    cc = f"\\cellcolor{{{col}!{inten}}}"
    return (f"{cc} {num(sm)} & {cc} {num(rm)} & "
            f"{cc} ${'+' if d >= 0 else '-'}{num(abs(d))}$ & "
            f"{cc} {pfmt(p)}")


def main():
    m = None
    for tag, run in RUNS.items():
        d = pd.read_csv(f"{BASE}/results/{run}/oof_predictions.csv",
                        dtype={"id": str})[["id", "p_soft", "p_enth"]]
        d = d.rename(columns={"p_enth": f"p_{tag}"})
        m = d if m is None else m.merge(d[["id", f"p_{tag}"]], on="id")
    q = m["p_soft"].values
    elig = (q <= 0.2) | (q >= 0.8)
    pole = (q >= 0.8).astype(float)
    fail = np.all([np.where(pole == 1,
                            (m[f"p_{t}"] < 0.5) | (1 - m[f"p_{t}"] > 0.35),
                            (m[f"p_{t}"] >= 0.5) | (m[f"p_{t}"] > 0.35))
                   for t in RUNS], axis=0) & elig
    m["fail"] = fail

    v9 = pd.read_csv(f"{BASE}/rst_features_v9.csv", dtype={"id": str})
    m = m.merge(v9, on="id", how="left").fillna(0.0)

    res, heads = {}, {}
    for side, bands in [("none", [0.0, 0.2]), ("enth", [0.8, 1.0])]:
        sel = m[m["fail"] & m["p_soft"].isin(bands)]
        ref = m[elig & ~m["fail"] & m["p_soft"].isin(bands)]
        vc = (sel["p_soft"] * 5).astype(int).value_counts().sort_index()
        heads[side] = (len(sel),
                       ", ".join(f"{n}$\\times${b}/5"
                                 for b, n in vc.items()), len(ref))
        res[side] = {V9[d]: stats(sel[d].values, ref[d].values)
                     for d in V9}
        print(f"{side}: set {len(sel)} ({dict(vc)}) ref {len(ref)}")

    order = sorted(TEX, key=lambda f: -max(abs(res["none"][f][2]),
                                           abs(res["enth"][f][2])))
    rows = [f"{TEX[f]} & {cells(*res['none'][f])} & "
            f"{cells(*res['enth'][f])} \\\\" for f in order]
    body = "\n".join(rows)

    nn, nb, nr = heads["none"]
    en, eb, er = heads["enth"]
    tex = r"""% requires: \usepackage[table]{xcolor}
\begin{table*}[t]
\centering
\caption{The two consensus-pole failure profiles, extracted from the
nested \textit{depth}, \textit{calibration} and \textit{consistency}
failure sets. Shown is the no-commitment criterion applied to the
consensus bands: tweets on which no system places a probability within
$.35$ of the majority pole, profiled against the committed tweets of the
same bands (conventions as in Table~\ref{tab:easy_profile}; $\delta$ is
Cliff's delta; $p$ is Mann--Whitney / Fisher exact; green marks
enrichment, red depletion, shading proportional to $|\delta|$;
uncorrected screening).}
\label{tab:failure_two_profiles}
\scriptsize
\setlength{\tabcolsep}{7pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} l cccc cccc @{}}
\toprule
""" + (f"& \\multicolumn{{4}}{{c}}{{\\textbf{{Uncommitted consensus "
       f"nones}}}} & \\multicolumn{{4}}{{c}}{{\\textbf{{Uncommitted "
       f"consensus enth.}}}} \\\\\n"
       f"& \\multicolumn{{4}}{{c}}{{{nn} ({nb}) vs.\\ {nr}}} & "
       f"\\multicolumn{{4}}{{c}}{{{en} ({eb}) vs.\\ {er}}} \\\\") + r"""
\cmidrule(lr){2-5} \cmidrule(lr){6-9}
\textbf{Feature} & set & ref & $\delta$ & $p$ & set & ref & $\delta$ & $p$ \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular*}
\end{table*}
"""
    out = f"{BASE}/tables/failure_two_profiles_table.tex"
    with open(out, "w") as fh:
        fh.write(tex)
    print(f"saved {out} ({len(order)} rows)")


if __name__ == "__main__":
    main()
