# Interpretive Variation and Discourse Structure in Detecting Enthymemes in Controversial Political Discourse

This repository contains the code that produces the tables and figures of
the paper. It covers the RST parsing and feature encoding, the classical
and transformer detection models, the disagreement-aware evaluation
metrics, the success and error discourse analysis, and the probing of the
encoder. Only the code needed for the results reported in the paper is
included.

The dataset is the resource of Pastor and Oostdijk (2026). It is not
redistributed here. See `data/README.md` for the file formats and for the
twelve example rows shipped for reference.

## Repository layout

```
enthymeme-variation/
  README.md
  requirements.txt
  code/
    modeling/      RST parsing, feature encoding, training, classical models
    metrics/       disagreement-aware evaluation metrics
    analysis/      success and error discourse profiles, probing
    plots/         figure generators
  data/
    README.md      file formats and dataset reference
    sample/        twelve example rows of each input file
```

Scripts import helpers across these folders, so run them from the
repository root with their folder in the path, for example
`python code/analysis/profile_ids.py`.

At run time the code also uses three directories under the repository
root, which are created on first use.

```
results/           trained-run outputs and intermediate CSV files
figures/           generated figures
tables/            generated LaTeX tables
```

## Data

Place the four full input files at the repository root, namely
`labels.csv`, `rst_features_v9.csv`, `trope_features.csv` and
`rst_trees.jsonl`. Their formats are documented in `data/README.md`. The
tweets, the five votes per item and the gold trope labels come from
Pastor and Oostdijk (2026).

## Installation

```
pip install -r requirements.txt
```

The RST parser used by `code/modeling/parse_rst.py` is the IsaNLP RST parser,
which is installed separately following its own documentation.

## Environment

Every script resolves the repository root from the `ENTH_ROOT`
environment variable, and falls back to the parent of the `code`
directory when the variable is not set. Set it once when the input files
and outputs live somewhere other than the repository root.

```
export ENTH_ROOT=/path/to/working/root
```

## Pipeline stages

The stages run in order. Stages 1 and 2 need the full dataset and a GPU.
Stages 3 to 7 read the outputs written by stages 1 and 2.

### Stage 1, RST trees and features

`code/modeling/parse_rst.py` reads the tweet text and writes `rst_trees.jsonl`.
The 24-dimensional encoding `rst_features_v9.csv` is documented in
Appendix A of the paper and is provided with the dataset.
`code/modeling/rst_features.py` builds the count-based encoding of Chernyavskiy et
al. (2024) used as the starting point in Section 4.1.

### Stage 2, training the detection models

`code/modeling/train_deberta.py` fine-tunes DeBERTa-v3-base. It supports the
text-only baseline under the hard and soft label regimes, the gated
feature-injection architecture with the RST or trope features, and the
betabin vote-count head. The model classes and the training loop live in
`code/modeling/common_train.py`. Each run writes out-of-fold predictions and a
metrics file under `results/`. The subsample runs used for the learning
curves are produced with the same script over stratified subsets of the
pool.

### Stage 3, classical baselines

`code/modeling/classical_baselines.py` trains the Logistic Regression and SVM
models on TF-IDF, the RST features and the trope flags and all their
combinations, out-of-fold and on the test set. `code/modeling/trope_variants.py`
supplies the trope lexicon used by that script.

### Stage 4, disagreement-aware metrics

`code/metrics/soft_metrics_table.py` computes the magnitude and shape metrics.
`code/metrics/pervote_metric.py` computes the annotator-conditioned per-vote
metric of Section 5.3, and `code/metrics/pervote_conditioned.py` builds the
annotator behavioral profiles it uses.
`code/metrics/learning_curve_softmetrics.py` computes the metrics across
training-pool sizes.

### Stage 5, success and error discourse analysis

`code/analysis/easy_set.py` builds the everyone-correct easy set and its discourse
profile. `code/analysis/success_sets.py` and `code/analysis/success_profiles.py` build the
four success sets and their profiles. `code/analysis/failure_sets_variation.py`
and `code/analysis/failure_profiles.py` build the where-failure set and its
profile. `code/analysis/failure_profiles_by_band.py` and
`code/analysis/failure_two_profiles_table.py` build the two consensus-pole failure
profiles. `code/analysis/profile_ids.py` writes the tweet-id lists of every
profile.

### Stage 6, figures

The figure scripts read the outputs of the earlier stages and write to
`figures/`. See the mapping below.

### Stage 7, probing

`code/analysis/probe_rst.py` extracts the pretrained and fine-tuned encoder
representations. `code/analysis/delta_scan.py` runs the binary discourse-signature
probes and writes the fine-tuning shifts. `code/plots/fig_probe_signatures.py`
draws the shifts.

## Mapping from paper artifacts to code

| Artifact | Command | Notes |
|---|---|---|
| Table 1, test results | `code/modeling/classical_baselines.py` and the trained runs of `code/modeling/train_deberta.py` | classical and features-alone rows from the first, transformer rows from the run metrics files |
| Table 2, soft metrics | `code/metrics/soft_metrics_table.py` and `code/metrics/pervote_metric.py` | the per-vote row from the second |
| Table 3, easy profile | `code/analysis/easy_set.py` | |
| Table 4, success profiles | `code/analysis/success_sets.py` then `code/analysis/success_profiles.py` | |
| Table 5, where-failure profile | `code/analysis/failure_sets_variation.py` then `code/analysis/failure_profiles.py` | |
| Table 6, consensus-pole failure profiles | `code/analysis/failure_profiles_by_band.py` then `code/analysis/failure_two_profiles_table.py` | |
| Table 7, RST feature list | none | documented in `data/README.md` |
| Figure 1, learning curve | `code/plots/fig_learning_curve.py` | reads the subsample run metrics |
| Figure 2, F1 blind spot | `code/plots/fig_f1_blindspot.py` | |
| Figure 3, metric curves | `code/plots/fig_metric_curves.py` then `code/plots/fig_curves_by_question.py` | |
| Figure 4, where pole | `code/plots/fig_where_pole.py` | |
| Figure 5, none-pole sets | `code/plots/fig_none_pole_sets.py` | |
| Figure 6, evidence and elaboration | `code/plots/fig_evidence_elaboration.py` | schematic, needs no data |
| Figure 7, probing shifts | `code/analysis/probe_rst.py` then `code/analysis/delta_scan.py` then `code/plots/fig_probe_signatures.py` | |

## Compute and external tools

Stages 1, 2 and 7 need a GPU. The paper used a single NVIDIA V100. The
RST parser is external and is not part of this repository. The transformer
runs are averaged over five seeds, and the learning curves use repeated
stratified subsamples, so the full set of runs takes several GPU-hours.

## Reference

The dataset, the annotation guidelines and the five votes per item come
from Pastor and Oostdijk (2026). The gold trope labels come from
Flaccavento et al. (2025). Please cite the paper and these sources when
using this code.
