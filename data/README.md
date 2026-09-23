# Data

The tweets, the five per-item votes, the gold trope labels and the task
definition come from the resource of Pastor and Oostdijk (2026). That
paper is the source and the reference for the dataset. This repository
does not redistribute the dataset. It ships a small number of example
rows so that the file formats are documented and the code can be read
against concrete inputs.

To run the full pipeline, place the complete files at the repository root
(or point `ENTH_ROOT` at a directory that contains them). The four files
below are read by the code.

## labels.csv

One row per tweet.

| column | meaning |
|---|---|
| id | tweet identifier (string) |
| tweet_text | tweet text |
| split | train, dev or test |
| fold | cross-validation fold 1 to 5 for pool tweets, 0 for test |
| hard | majority label, 0 for none and 1 for enthymeme |
| p_soft | vote fraction, the number of enthymeme votes divided by five |
| p_ds | soft target used for the distillation regime, equal to p_soft here |
| agreement | agreement or disagreement by consensus |
| majority_3class | none, implicit_premise or implicit_conclusion |
| n_edus | number of elementary discourse units in the parsed tree |

## rst_features_v9.csv

One row per tweet. Columns id and v9_0 to v9_23, the 24-dimensional RST
encoding described in Appendix A (Table 7) of the paper. The dimension
names are listed in the analysis scripts. This file is derived from the
parsed RST trees. The 24-dimensional encoding is documented in the paper
and provided with the dataset.

## trope_features.csv

One row per tweet. Columns id and tp_0 to tp_8, the nine gold trope
flags of Flaccavento et al. (2025) as distributed with the dataset.

## rst_trees.jsonl

One JSON object per line, produced by `code/parse_rst.py` from the tweet
text with the IsaNLP RST parser. Fields id, tweet_text, n_edus, edus,
error and rst_tree. The tree is a nested object with relation,
nuclearity, character offsets, text and left and right children.

## sample/

Twelve example rows of each file (ids 0 to 11), for format reference
only. They are not sufficient to reproduce any result in the paper.
