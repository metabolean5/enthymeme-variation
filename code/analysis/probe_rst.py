"""
Linear probing: does the textonly enthymeme model implicitly represent RST
structure? If probes decode tree properties from its frozen representations,
explicit RST features were redundant by construction.

Comparisons per target:
  len-ctrl    — logistic probe on token length alone (structure ≈ size guard)
  pretrained  — frozen microsoft/deberta-v3-base, layer-wise CLS
  finetuned   — same encoder after textonly_soft fine-tuning (dev protocol,
                seed 42, same recipe as the final model), layer-wise CLS

Targets (from rstdt parses): root relation (6-way), presence of key relations,
n_edus bin, SN-root, tree depth bin. 5-fold CV LogisticRegression, macro-F1.
"""

import os
import json
import sys

import numpy as np
import pandas as pd
import torch

_CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in [_CODE] + [os.path.join(_CODE, _s) for _s in
                     ("modeling", "metrics", "analysis", "plots")]:
    if _d not in sys.path:
        sys.path.insert(0, _d)  # reuse Final's lib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from common_train import (DebertaEnth, LLRDTrainer, InMemoryEarlyStopping,
                          make_dataset, MODEL_NAME, MAX_LEN, EPOCHS, BATCH,
                          GRAD_ACCUM, LR, WARMUP)
from train_deberta import get_targets, get_class_weights
from rst_features import canon
from transformers import (AutoConfig, AutoModel, DebertaV2Tokenizer,
                          TrainingArguments)

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))      # data lives in Final
OUT = f"{BASE}/results/repackaged"    # results live here
LAYERS = [0, 3, 6, 9, 12]
TOP_ROOTS = ["elaboration", "evaluation", "topic-comment",
             "textual-organization", "joint"]
HAS_RELS = ["attribution", "evaluation", "contrast", "cause", "joint",
            "background", "elaboration", "explanation"]


def build_targets(ids):
    trees = {}
    with open(f"{BASE}/rst_trees.jsonl") as f:
        for line in f:
            r = json.loads(line)
            trees[str(r["id"])] = r

    def props(tid):
        t = trees.get(tid, {})
        tree = t.get("rst_tree")
        rels, depth = [], [0]

        def w(n, d):
            if n is None or (not n.get("left") and not n.get("right")):
                return
            rels.append(canon(n["relation"]))
            depth[0] = max(depth[0], d)
            w(n["left"], d + 1)
            w(n["right"], d + 1)

        root = None
        sn_root = 0
        if tree and (tree.get("left") or tree.get("right")):
            root = canon(tree["relation"])
            sn_root = int(tree["nuclearity"] == "SN")
        w(tree, 1)
        return rels, root, sn_root, int(t.get("n_edus") or 1), depth[0]

    y = {}
    rows = [props(i) for i in ids]
    roots = [r[1] if r[1] in TOP_ROOTS else "other" for r in rows]
    y["root_rel(6)"] = np.array(roots)
    for rel in HAS_RELS:
        y[f"has_{rel}"] = np.array([int(rel in r[0]) for r in rows])
    y["n_edus_bin(4)"] = np.array(
        [0 if r[3] <= 2 else 1 if r[3] <= 4 else 2 if r[3] <= 6 else 3
         for r in rows])
    y["depth_bin(3)"] = np.array(
        [0 if r[4] <= 1 else 1 if r[4] <= 3 else 2 for r in rows])
    y["sn_root"] = np.array([r[2] for r in rows])
    return y


def finetune(df, tokenizer, device):
    tr = df[df["split"] == "train"]
    dev = df[df["split"] == "dev"]
    cw = get_class_weights(pd.concat([tr, dev]), "soft")
    config = AutoConfig.from_pretrained(MODEL_NAME)
    config.num_labels = 2
    config.cls_dropout = 0.2
    config.class_weights = cw
    config.loss_type = "soft"
    config.extra_feature_size = 0
    config.msd_k = 0
    config.dither = False
    torch.manual_seed(42)
    np.random.seed(42)
    model = DebertaEnth.from_pretrained(MODEL_NAME, config=config)
    train_ds = make_dataset(tr["tweet_text"].tolist(),
                            get_targets(tr, "soft"), tokenizer)
    val_ds = make_dataset(dev["tweet_text"].tolist(),
                          get_targets(dev, "soft"), tokenizer)
    args = TrainingArguments(
        output_dir=f"{BASE}/.probe_tmp/ft",
        num_train_epochs=EPOCHS, per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        evaluation_strategy="epoch", save_strategy="no",
        learning_rate=LR, warmup_ratio=WARMUP, weight_decay=0.01,
        fp16=torch.cuda.is_available(), report_to="none", seed=42,
        logging_steps=9999, dataloader_num_workers=0)
    es = InMemoryEarlyStopping(metric="eval_loss", greater_is_better=False)
    trainer = LLRDTrainer(model=model, args=args, train_dataset=train_ds,
                          eval_dataset=val_ds, callbacks=[es])
    trainer.train()
    es.restore_best(model)
    return model.deberta.to(device).eval()


@torch.no_grad()
def extract(encoder, texts, tokenizer, device):
    """[N, len(LAYERS), hidden] CLS representations."""
    out = []
    for i in range(0, len(texts), 64):
        enc = tokenizer(texts[i:i + 64], max_length=MAX_LEN, padding=True,
                        truncation=True, return_tensors="pt").to(device)
        hs = encoder(**enc, output_hidden_states=True).hidden_states
        out.append(torch.stack([hs[l][:, 0, :] for l in LAYERS], 1)
                   .float().cpu().numpy())
    return np.concatenate(out)


def probe(X, y):
    if len(np.unique(y)) < 2:
        return np.nan
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)
    pred = cross_val_predict(clf, StandardScaler().fit_transform(X), y, cv=skf)
    return f1_score(y, pred, average="macro")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lab = pd.read_csv(f"{BASE}/labels.csv", dtype={"id": str})
    lab["tweet_text"] = lab["tweet_text"].fillna("")
    df = lab[lab["split"].isin(["train", "dev"])].reset_index(drop=True)
    texts = df["tweet_text"].fillna("").tolist()
    tokenizer = DebertaV2Tokenizer.from_pretrained(MODEL_NAME)
    y = build_targets(df["id"].tolist())
    n_tok = np.array([len(tokenizer.encode(t, truncation=True,
                                           max_length=MAX_LEN))
                      for t in texts]).reshape(-1, 1)

    print("== extracting PRETRAINED reps ==", flush=True)
    pre = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
    X_pre = extract(pre, texts, tokenizer, device)
    del pre
    torch.cuda.empty_cache()

    print("== fine-tuning textonly_soft (seed 42) ==", flush=True)
    ft = finetune(lab, tokenizer, device)
    X_ft = extract(ft, texts, tokenizer, device)
    del ft
    torch.cuda.empty_cache()

    print("\n== probe macro-F1 (5-fold CV) ==", flush=True)
    hdr = ["target", "chance", "len"] + \
        [f"pre_L{l}" for l in LAYERS] + [f"ft_L{l}" for l in LAYERS]
    print("\t".join(hdr), flush=True)
    rows = []
    for tgt, yy in y.items():
        classes, counts = np.unique(yy, return_counts=True)
        maj = np.full(len(yy), classes[np.argmax(counts)])
        row = [tgt, f1_score(yy, maj, average='macro'), probe(n_tok, yy)]
        row += [probe(X_pre[:, i, :], yy) for i in range(len(LAYERS))]
        row += [probe(X_ft[:, i, :], yy) for i in range(len(LAYERS))]
        rows.append(row)
        print("\t".join([row[0]] + [f"{v:.3f}" for v in row[1:]]), flush=True)
    pd.DataFrame(rows, columns=hdr).to_csv(f"{OUT}/probe_rst_results.csv",
                                           index=False)
    print("\nsaved probe_rst_results.csv", flush=True)


if __name__ == "__main__":
    main()
