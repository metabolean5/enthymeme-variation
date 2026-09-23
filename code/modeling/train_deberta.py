"""
Architectures A (text-only) and B (discourse-feature concat) of the enthymeme
suite, on the FUNDAMENTAL protocol.

Usage:
  python train_deberta.py --arch textonly --labels hard|soft|ds
  python train_deberta.py --arch disco    --labels hard|soft|ds

Protocol per run:
  1. 5-fold CV over train+dev (folds precomputed in labels.csv) -> OOF logits,
     threshold tuned per fold on that fold's val (canon).
  2. Global threshold tuned on pooled OOF probabilities (used for the test set).
  3. Final model: retrain on all 1334 with a 10% stratified early-stop split,
     evaluate once on the 148 FUNDAMENTAL test ids at the global threshold.
Outputs in Final/results/{arch}_{labels}/: oof_predictions.csv,
test_predictions.csv, metrics.json.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from transformers import DebertaV2Config, DebertaV2Tokenizer, TrainingArguments
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.special import softmax


def softmax_np(x):
    return softmax(x, axis=-1)

from common_train import (
    BATCH, EPOCHS, LLRD, LR, MODEL_NAME, GRAD_ACCUM, SEED, WARMUP,
    DebertaBetaBin, DebertaCLS4, DebertaDistill, DebertaDualPool,
    DebertaEnth, DebertaGatedFusion, DebertaMultiExit, DebertaOrdinal,
    DebertaProto, DebertaReg, DebertaRelEmb, DebertaSelfCF,
    DebertaShuffleAux, DebertaTropeAux, SoftF1Trainer,
    EMACallback, EMAEvalTrainer, InMemoryEarlyStopping,
    LLRDTrainer, PairLLRDTrainer, RDropTrainer, SWACallback, SupConTrainer,
    compute_metrics, make_dataset, set_seed, tune_threshold,
)

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TMP  = os.environ.get("ENTH_TMP", f"{BASE}/.trainer_tmp")


def linearize_tree(node):
    """Compact bracketed RST linearization for structure-as-text, e.g.
    'Attribution-NS( Elaboration-NS( e e ) e )'. Leaves are 'e' placeholders
    (the text itself lives in segment A)."""
    if node is None:
        return ""
    if not node.get("left") and not node.get("right"):
        return "e"
    left  = linearize_tree(node["left"])
    right = linearize_tree(node["right"])
    return f"{node['relation']}-{node['nuclearity']}( {left} {right} )"


def load_structures():
    structs = {}
    with open(f"{BASE}/rst_trees.jsonl") as f:
        for line in f:
            r = json.loads(line)
            structs[r["id"]] = linearize_tree(r["rst_tree"])
    return structs


# relation -> discourse connective, in the encoder's native language
# (rstdt inventory + unirst aliases via canon)
VERBALIZE = {
    "attribution": "according to:", "background": "context:",
    "cause": "because", "explanation": "because", "condition": "if",
    "contrast": "but", "comparison": "compared to",
    "evaluation": "the assessment:", "elaboration": "specifically,",
    "enablement": "in order to", "manner-means": "by", "summary": "in short,",
    "temporal": "when", "topic-comment": "on which:", "topic-change": "also:",
}


def split_claim_support(tree, text, verbalize=False, strict=False):
    """Partition a tweet into (claim, support): claim = EDUs on the
    all-nucleus spine; support = the maximal off-spine subtrees in textual
    order. With verbalize=True each support chunk is prefixed by its
    attachment relation rendered as a discourse connective.
    No tree -> (text, '')."""
    if tree is None or not text:
        return text, ""
    from rst_features import canon
    spine, chunks = [], []

    def walk(node):
        """Follow the all-nucleus spine; off-spine subtrees become chunks."""
        if not node.get("left") and not node.get("right"):
            spine.append((node["start"], node["end"]))
            return
        nuc = node["nuclearity"]
        rel = canon(node["relation"])
        for side, child in (("L", node["left"]), ("R", node["right"])):
            if child is None:
                continue
            on_spine = (nuc == "NS" and side == "L") \
                or (nuc == "SN" and side == "R") \
                or (nuc == "NN" and (side == "L" if strict else True))
            if on_spine:
                walk(child)
            else:
                chunks.append((child["start"], child["end"], rel))

    walk(tree)
    spine.sort(); chunks.sort()
    claim = " ".join(text[s:e + 1].strip() for s, e in spine).strip()
    parts = []
    for s, e, rel in chunks:
        seg = text[s:e + 1].strip()
        if verbalize and rel in VERBALIZE:
            seg = f"{VERBALIZE[rel]} {seg}"
        parts.append(seg)
    return (claim or text), " ".join(parts).strip()


def get_targets(df, mode):
    if mode == "hard":
        return df["hard"].values.astype(np.int64)
    col = {"soft": "p_soft", "ds": "p_ds"}[mode]
    p = df[col].values.astype(np.float32)
    return np.stack([1 - p, p], axis=1)


def get_class_weights(df, mode):
    """Balanced weights from the relevant target over the train+dev pool
    (as in the prior scripts: counts for hard, sum of posteriors for soft/ds)."""
    if mode == "hard":
        n_pos = df["hard"].sum(); n = len(df)
    else:
        col = {"soft": "p_soft", "ds": "p_ds"}[mode]
        n_pos = df[col].sum(); n = len(df)
    return [float(n / (2 * (n - n_pos))), float(n / (2 * n_pos))]


def train_once(tag, train_texts, val_texts, targets_tr, targets_va, tokenizer,
               class_weights, mode, extra_tr=None, extra_va=None, extra_dim=0,
               predict_extra=None, arch="textonly", pairs_tr=None, pairs_va=None,
               max_len=None, seed=SEED, pair_data=None, pair_w=0.5,
               pair_margin=0.3, token_cols_tr=None, token_cols_va=None,
               satdrop=0.0, satdrop_cols=None, distill_w=0.1, ema=False,
               swa=False, rdrop=0.0, supcon=0.0, supcon_fused=False,
               mc_eval=0, supcon_temp=0.1, supcon_proj=False,
               es_metric="f1", freeze_layers=0, msd=0, dither=False,
               conf_floor=None,
               supcon_pre=0, softf1=False, pretrain=None):
    """Train with early stopping on the val set; return dict with 'val' logits
    and logits for each (texts, extra) pair in predict_extra.
    pair_data: optional (texts2, extra2, pair_type) aligned to train rows —
    activates the counterfactual pair loss (PairLLRDTrainer).
    token_cols_*: optional {name: [N, max_len] int array} token-level columns
    (rel_ids/nuc_ids/depth_ids for the relemb arch)."""
    from common_train import MAX_LEN as DEFAULT_MAX_LEN
    max_len = max_len or DEFAULT_MAX_LEN
    set_seed(seed)
    config = DebertaV2Config.from_pretrained(MODEL_NAME)
    config.num_labels         = 2
    config.cls_dropout        = 0.2
    config.class_weights      = class_weights
    config.loss_type          = "hard" if mode == "hard" else "soft"
    config.extra_feature_size = extra_dim

    if arch == "relemb":
        from relemb_utils import MAX_DEPTH, N_REL
        config.n_rel_labels   = N_REL
        config.n_depth_labels = MAX_DEPTH + 1
    if arch == "distill":
        config.distill_w = distill_w
    config.msd_k = msd
    config.dither = dither
    config.conf_floor = conf_floor
    model_cls = {"gated": DebertaGatedFusion,
                 "gatedsplit": DebertaGatedFusion,
                 "gatedverbsplit": DebertaGatedFusion,
                 "dualpool": DebertaDualPool,
                 "regsplit": DebertaReg,
                 "betabinsplit": DebertaBetaBin,
                 "betabin": DebertaBetaBin,
                 "ordinalsplit": DebertaOrdinal,
                 "selfcf": DebertaSelfCF,
                 "cls4split": DebertaCLS4,
                 "shuffleaux": DebertaShuffleAux,
                 "tropeaux": DebertaTropeAux,
                 "relemb": DebertaRelEmb,
                 "distill": DebertaDistill,
                 "proto": DebertaProto,
                 "mxsplit": DebertaMultiExit}.get(arch, DebertaEnth)
    model    = model_cls.from_pretrained(MODEL_NAME, config=config,
                                         ignore_mismatched_sizes=True)
    if freeze_layers:
        for p in model.deberta.embeddings.parameters():
            p.requires_grad = False
        for layer in model.deberta.encoder.layer[:freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False
    tok_tt = arch == "dualpool"
    tp_tr, tp_va = (None, None) if arch in ("selfcf", "shuffleaux") \
        else (pairs_tr, pairs_va)
    train_ds = make_dataset(train_texts, targets_tr, tokenizer, extra_tr,
                            text_pairs=tp_tr, max_len=max_len,
                            include_token_type=tok_tt)
    val_ds   = make_dataset(val_texts,   targets_va, tokenizer, extra_va,
                            text_pairs=tp_va, max_len=max_len,
                            include_token_type=tok_tt)
    if arch in ("selfcf", "shuffleaux"):
        # pairs_* carry the second texts (claim-only / EDU-shuffled)
        for ds_name, texts2 in (("train", pairs_tr), ("val", pairs_va)):
            enc2 = tokenizer(list(texts2), max_length=max_len,
                             padding="max_length", truncation=True,
                             return_tensors="np")
            ds = train_ds if ds_name == "train" else val_ds
            ds = ds.add_column("input_ids2", enc2["input_ids"].tolist())
            ds = ds.add_column("attention_mask2",
                               enc2["attention_mask"].tolist())
            ds.set_format("torch")
            if ds_name == "train":
                train_ds = ds
            else:
                val_ds = ds
    if satdrop and satdrop_cols:
        token_cols_tr = {**(token_cols_tr or {}), **satdrop_cols}
    for ds_name, cols in (("train", token_cols_tr), ("val", token_cols_va)):
        if cols:
            ds = train_ds if ds_name == "train" else val_ds
            for k, v in cols.items():
                ds = ds.add_column(k, np.asarray(v, dtype=np.int64).tolist())
            ds.set_format("torch")
            if ds_name == "train":
                train_ds = ds
            else:
                val_ds = ds
    if pair_data is not None:
        texts2, extra2, ptype = pair_data
        enc2 = tokenizer(list(texts2), max_length=max_len,
                         padding="max_length", truncation=True,
                         return_tensors="np")
        cols = {"input_ids2": enc2["input_ids"].tolist(),
                "attention_mask2": enc2["attention_mask"].tolist(),
                "pair_type": np.asarray(ptype, dtype=np.int64).tolist()}
        if extra2 is not None:
            cols["extra_features2"] = np.asarray(extra2, dtype=np.float32).tolist()
        for k, v in cols.items():
            train_ds = train_ds.add_column(k, v)
        train_ds.set_format("torch")

    args = TrainingArguments(
        output_dir=f"{TMP}/{tag}",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        evaluation_strategy="epoch",
        save_strategy="no",
        load_best_model_at_end=False,
        learning_rate=LR,
        warmup_ratio=WARMUP,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=seed,
        logging_steps=9999,
        dataloader_num_workers=0,
        remove_unused_columns=pair_data is None and not (satdrop and satdrop_cols),
    )
    early_stop = InMemoryEarlyStopping(
        metric="eval_loss" if es_metric == "loss" else "eval_f1",
        greater_is_better=es_metric != "loss")
    trainer_cls = LLRDTrainer if pair_data is None else PairLLRDTrainer
    extra_kw = {} if pair_data is None else \
        {"pair_w": pair_w, "pair_margin": pair_margin}
    if satdrop and satdrop_cols:
        from common_train import SatDropCollator
        extra_kw["data_collator"] = SatDropCollator(p=satdrop, mode=mode)
    callbacks = [early_stop]
    ema_cb = None
    if ema:
        ema_cb = EMACallback(decay=float(ema))
        callbacks.append(ema_cb)
        trainer_cls = EMAEvalTrainer
        extra_kw["ema_callback"] = ema_cb
    if rdrop:
        trainer_cls = RDropTrainer
        extra_kw["rdrop_w"] = rdrop
    if supcon:
        trainer_cls = SupConTrainer
        extra_kw["supcon_w"] = abs(supcon)
        extra_kw["soft_pairs"] = supcon < 0   # negative weight = soft pairs
        extra_kw["supcon_fused"] = supcon_fused
        extra_kw["temp"] = supcon_temp
        extra_kw["supcon_proj"] = supcon_proj
        extra_kw["supcon_pre"] = supcon_pre
    if softf1:
        trainer_cls = SoftF1Trainer
    swa_cb = None
    if swa:
        swa_cb = SWACallback(skip=3)
        callbacks.append(swa_cb)
    trainer = trainer_cls(
        llrd_factor=LLRD, base_lr=LR, **extra_kw,
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=val_ds,
        tokenizer=tokenizer, compute_metrics=compute_metrics,
        callbacks=callbacks,
    )
    if pretrain is not None:
        ptexts, ptargets, pextra, ppairs = pretrain
        pds = make_dataset(ptexts, ptargets, tokenizer, pextra,
                           text_pairs=ppairs, max_len=max_len)
        pargs = TrainingArguments(
            output_dir=f"{TMP}/{tag}_pre", num_train_epochs=2,
            per_device_train_batch_size=BATCH,
            gradient_accumulation_steps=GRAD_ACCUM,
            evaluation_strategy="no", save_strategy="no",
            learning_rate=LR, warmup_ratio=WARMUP, weight_decay=0.01,
            fp16=torch.cuda.is_available(), report_to="none", seed=seed,
            logging_steps=9999, dataloader_num_workers=0)
        LLRDTrainer(llrd_factor=LLRD, base_lr=LR, model=model, args=pargs,
                    train_dataset=pds, tokenizer=tokenizer).train()
        print("  [pretrain] external stage done", flush=True)
    trainer.train()
    if swa_cb is not None and swa_cb.apply(model):
        print(f"[swa] evaluating average of {swa_cb.n} plateau epochs",
              flush=True)
    else:
        early_stop.restore_best(model)
    if ema_cb is not None:
        ema_cb.shadow = None   # best EMA snapshot restored; no more swapping

    if mc_eval:
        # MC-dropout inference: dropout re-enabled on every forward via a
        # pre-hook (Trainer.predict force-sets eval mode once per call)
        def _mc_pre(m, i):
            for mm in m.modules():
                if "Dropout" in mm.__class__.__name__:
                    mm.train()
        h = model.register_forward_pre_hook(_mc_pre)
        ps = []
        for _ in range(mc_eval):
            lg = trainer.predict(val_ds).predictions
            ps.append(softmax_np(lg))
        h.remove()
        p = np.mean(ps, axis=0)
        out = {"val": np.log(np.clip(p, 1e-9, 1.0))}
    else:
        out = {"val": trainer.predict(val_ds).predictions}
    for name, spec in (predict_extra or {}).items():
        texts, extra = spec[0], spec[1]
        pairs = spec[2] if len(spec) > 2 else None
        dummy = np.zeros(len(texts), dtype=np.int64) if mode == "hard" \
            else np.zeros((len(texts), 2), dtype=np.float32)
        ds = make_dataset(texts, dummy, tokenizer, extra,
                          text_pairs=pairs, max_len=max_len,
                          include_token_type=tok_tt)
        out[name] = trainer.predict(ds).predictions

    del trainer, model
    torch.cuda.empty_cache()
    return out


AUG_FILES = {"rstdt": "augmented_train.csv",
             "gumrrg": "augmented_train_gumrrg.csv",
             "unirst": "augmented_train_unirst.csv",
             # RST deletions + enth2none — ABANDONED (negative result,
             # see RESULTS.md); artifacts archived under attic/e2n/
             "synthqwen": "synth_rst_train.csv",
             "synthclaude": "synth_claude_train.csv",
             "flipnone": "augmented_train_flipnone.csv",
             "flipnone2": "augmented_train_flipnone2.csv",
             "smm4hcut": "augmented_train_smm4hcut.csv",
             "smm4hcutvax": "augmented_train_smm4hcutvax.csv",
             "smm4hcutpure": "augmented_train_smm4hcutpure.csv",
             "rstdt_e2n": "attic/e2n/augmented_train_rstdt_e2n.csv",
             "unirst_e2n": "attic/e2n/augmented_train_unirst_e2n.csv"}

TROPE_NAMES = ["time will tell", "distrust experts", "too fast development",
               "natural is better", "liberty and freedom", "hidden motives",
               "scapegoat", "defend the weak", "wicked fairness"]


def apply_tropetext(*frames):
    """arch tropetext: verbalize the gold trope flags into the input text —
    simplest possible trope conditioning, no fusion parameters."""
    tdf = pd.read_csv(f"{BASE}/trope_features.csv",
                      dtype={"id": str}).set_index("id")
    for frame in frames:
        if frame is None:
            continue
        out = []
        for i, t in zip(frame["id"], frame["tweet_text"]):
            row = tdf.loc[str(i)] if str(i) in tdf.index else None
            names = [] if row is None else \
                [TROPE_NAMES[k] for k in range(9) if row[f"tp_{k}"] == 1]
            out.append(f"{t} || tropes: "
                       f"{', '.join(names) if names else 'none'}")
        frame["tweet_text"] = out


def run_dev_protocol(args, df, fdf, run_name=None):
    """Train on the FUNDAMENTAL train split (1186), evaluate on dev (148).
    No CV, test untouched. Outputs in Final/results_dev/{run}/.
    fdf: id-keyed feature DataFrame (or None) — must contain augmented ids too
    when augmentation is combined with a feature-using arch."""
    run_name = run_name or f"{args.arch}_{args.labels}"
    outdir   = f"{BASE}/results_dev/{run_name}"
    os.makedirs(outdir, exist_ok=True)

    tr  = df[df["split"] == "train"].copy()
    dev = df[df["split"] == "dev"].copy()
    test = df[df["split"] == "test"].copy() \
        if getattr(args, "eval_test", False) else None
    if getattr(args, "exclude_train", None):
        excl = set(pd.read_csv(f"{BASE}/{args.exclude_train}",
                               dtype={"id": str})["id"])
        n0 = len(tr)
        tr = tr[~tr["id"].isin(excl)]
        print(f"exclude_train: dropped {n0 - len(tr)} rows "
              f"(list {len(excl)})", flush=True)
    if args.arch == "tropetext":
        apply_tropetext(tr, dev, test)
        print("  [tropetext] trope flags verbalized into inputs", flush=True)
    aug = None
    if getattr(args, "augment", None):
        aug = pd.read_csv(f"{BASE}/{AUG_FILES[args.augment]}", dtype={"id": str})
        if getattr(args, "flip_target", None):
            n_flip = aug["source"].str.startswith("argflip").sum()
            aug.loc[aug["source"].str.startswith("argflip"), "p_soft"] = \
                args.flip_target
            print(f"flip_target={args.flip_target} on {n_flip} argflip rows",
                  flush=True)
        aug["p_ds"] = aug["p_soft"]     # synthetic examples: ds target = soft target
        aug["split"] = "train"
        tr = pd.concat([tr, aug], ignore_index=True)
        print(f"augmented train: +{len(aug)} -> {len(tr)}", flush=True)

    # counterfactual pair loss: attach one aug counterpart per ORIGINAL row
    # (argflip preferred: directed signal; else elabkeep: match signal)
    pair_ids = pair_texts = pair_types = None
    if getattr(args, "pair_loss", 0) and aug is not None:
        aug_texts = dict(zip(aug["id"], aug["tweet_text"]))
        pair_ids, pair_texts, pair_types = [], [], []
        for rid in tr["id"]:
            fid, eid = f"{rid}_argflip", f"{rid}_elabkeep"
            if fid in aug_texts:
                pair_ids.append(fid); pair_texts.append(aug_texts[fid]); pair_types.append(2)
            elif eid in aug_texts:
                pair_ids.append(eid); pair_texts.append(aug_texts[eid]); pair_types.append(1)
            else:
                pair_ids.append(""); pair_texts.append(""); pair_types.append(0)
        n2, n1 = pair_types.count(2), pair_types.count(1)
        print(f"pair loss: {n2} argflip + {n1} elabkeep pairs "
              f"(w={args.pair_loss}, margin={args.pair_margin})", flush=True)
    class_weights = get_class_weights(tr, args.labels)
    if args.arch in ("relemb", "distill") or getattr(args, "satdrop", 0):
        # fast tokenizer: needed for offset mapping, and used for input_ids too
        # so token-level structure spans stay aligned
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    else:
        tokenizer = DebertaV2Tokenizer.from_pretrained(MODEL_NAME)
    print(f"RUN {run_name} [dev protocol] | n_train={len(tr)} n_dev={len(dev)} | "
          f"cw={[round(w, 3) for w in class_weights]}", flush=True)

    extra_tr = extra_dev = extra_test = None
    used_dim = 0
    if fdf is not None:
        def lookup(frame):
            m = frame[["id"]].merge(fdf, on="id", how="left")
            missing = m.iloc[:, 1].isna().sum()
            if missing:
                print(f"  [feats] {missing} ids without features -> zeros", flush=True)
            return m.drop(columns="id").fillna(0.0).values.astype(np.float32)
        f_tr, f_dev = lookup(tr), lookup(dev)
        if args.arch == "tropeaux":
            extra_tr, extra_dev = f_tr, f_dev   # binary aux targets, unscaled
            used_dim = extra_tr.shape[1]
        else:
            if args.arch in ("gated", "gatedsplit", "gatedverbsplit"):
                # original gated script drops dead features (std==0 on train)
                live = f_tr.std(axis=0) > 0
                f_tr, f_dev = f_tr[:, live], f_dev[:, live]
                print(f"RST features: {(~live).sum()} dead dropped -> {live.sum()} kept",
                      flush=True)
            scaler    = StandardScaler().fit(f_tr)
            extra_tr  = scaler.transform(f_tr)
            extra_dev = scaler.transform(f_dev)
            used_dim  = extra_tr.shape[1]
        if test is not None:
            f_te = lookup(test)
            if args.arch == "tropeaux":
                extra_test = f_te
            else:
                if args.arch in ("gated", "gatedsplit", "gatedverbsplit"):
                    f_te = f_te[:, live]
                extra_test = scaler.transform(f_te)
        if pair_ids is not None:
            f2 = lookup(pd.DataFrame({"id": pair_ids}))
            if args.arch in ("gated", "gatedsplit", "gatedverbsplit"):
                f2 = f2[:, live]
            pair_extra = scaler.transform(f2)

    pairs_tr = pairs_dev = pairs_test = None
    max_len = None
    if args.arch in ("segsplit", "verbsplit", "mxsplit", "gatedsplit",
                     "gatedverbsplit", "dualpool", "regsplit"):
        # claim [SEP] support: RST used only for segmentation; cross-segment
        # attention then models the claim<->support relation directly.
        # verbsplit additionally renders each support chunk's attachment
        # relation as a discourse connective.
        tree_files = [f"{BASE}/rst_trees.jsonl"]
        if getattr(args, "augment", None) == "rstdt":
            tree_files.append(f"{BASE}/rst_trees_rstdt_aug.jsonl")
        elif getattr(args, "augment", None) == "unirst":
            tree_files.append(f"{BASE}/rst_trees_unirst_aug.jsonl")
        trees = {}
        for tf in tree_files:
            with open(tf) as f:
                for line in f:
                    r = json.loads(line)
                    trees[str(r["id"])] = r.get("rst_tree")
        frames = [(tr, "tr"), (dev, "dev")] + \
            ([(test, "test")] if test is not None else [])
        for frame, name in frames:
            cs = [split_claim_support(trees.get(i), str(t),
                                      verbalize=args.arch in ("verbsplit", "gatedverbsplit"))
                  for i, t in zip(frame["id"], frame["tweet_text"])]
            frame["tweet_text"] = [c for c, _ in cs]
            if frame is tr:
                pairs_tr = [s for _, s in cs]
            elif frame is dev:
                pairs_dev = [s for _, s in cs]
            else:
                pairs_test = [s for _, s in cs]
            n_supp = sum(bool(s) for _, s in cs)
            print(f"  [segsplit] {name}: {n_supp}/{len(cs)} rows have a "
                  "support segment", flush=True)
    if args.arch == "structext":
        structs = load_structures()
        pairs_tr  = [structs.get(i) or "e" for i in tr["id"]]
        pairs_dev = [structs.get(i) or "e" for i in dev["id"]]
        max_len = 192   # room for tweet + linearized structure

    token_cols_tr = token_cols_va = None
    if args.arch == "distill":
        from common_train import MAX_LEN
        from relemb_utils import load_struct_map, token_struct_ids
        tree_files = [f"{BASE}/rst_trees.jsonl"]
        v3_files   = ["rst_features_v3.csv"]
        if getattr(args, "augment", None):
            tree_files.append(f"{BASE}/rst_trees_rstdt_aug.jsonl")
            v3_files.append("rst_features_v3_aug.csv")
        smap = load_struct_map(*tree_files)
        _, n, _, cov = token_struct_ids(tr["tweet_text"].tolist(),
                                        tr["id"].tolist(), smap,
                                        tokenizer, MAX_LEN)
        v3 = pd.concat([pd.read_csv(f"{BASE}/{f}", dtype={"id": str})
                        for f in v3_files], ignore_index=True)
        has_arg = tr[["id"]].merge(v3[["id", "v3_6"]], on="id", how="left") \
                            ["v3_6"].fillna(0).astype(np.int64).values
        print(f"  [distill] nuc targets {cov}/{len(tr)} rows, "
              f"has_arg pos {int(has_arg.sum())}/{len(tr)}", flush=True)
        token_cols_tr = {"nuc_ids": n, "has_arg": has_arg}
    if args.arch == "relemb":
        from common_train import MAX_LEN
        from relemb_utils import load_struct_map, token_struct_ids
        tree_files = [f"{BASE}/rst_trees.jsonl"]
        if getattr(args, "augment", None):
            tree_files.append(f"{BASE}/rst_trees_rstdt_aug.jsonl")
        smap = load_struct_map(*tree_files)
        cols = {}
        for name, frame in (("tr", tr), ("dev", dev)):
            r, n, d, cov = token_struct_ids(frame["tweet_text"].tolist(),
                                            frame["id"].tolist(), smap,
                                            tokenizer, MAX_LEN)
            cols[name] = {"rel_ids": r, "nuc_ids": n, "depth_ids": d}
            print(f"  [relemb] {name}: structure for {cov}/{len(frame)} rows",
                  flush=True)
        token_cols_tr, token_cols_va = cols["tr"], cols["dev"]

    satdrop_cols = None
    if getattr(args, "satdrop", 0):
        from common_train import MAX_LEN
        from satdrop_utils import satdrop_arrays
        tree_files = [f"{BASE}/rst_trees.jsonl"]
        if getattr(args, "augment", None):
            tree_files.append(f"{BASE}/rst_trees_rstdt_aug.jsonl")
        trees = {}
        for tf in tree_files:
            with open(tf) as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("rst_tree"):
                        trees[str(r["id"])] = r["rst_tree"]
        a, e, c = satdrop_arrays(tr["tweet_text"].tolist(), tr["id"].tolist(),
                                 tr["hard"].values, tr["p_soft"].values,
                                 trees, tokenizer, MAX_LEN)
        satdrop_cols = {"arg_span": a, "elab_span": e, "can_flip": c}

    pair_data = None
    if pair_ids is not None:
        pair_data = (pair_texts,
                     pair_extra if fdf is not None else None,
                     pair_types)
    predict_extra = None
    if test is not None:
        predict_extra = {"test": (test["tweet_text"].tolist(), extra_test,
                                  pairs_test)}
    res = train_once(f"{run_name}_dev",
                     tr["tweet_text"].tolist(), dev["tweet_text"].tolist(),
                     get_targets(tr, args.labels), get_targets(dev, args.labels),
                     tokenizer, class_weights, args.labels,
                     extra_tr, extra_dev, used_dim, arch=args.arch,
                     predict_extra=predict_extra,
                     pairs_tr=pairs_tr, pairs_va=pairs_dev, max_len=max_len,
                     seed=args.seed, pair_data=pair_data,
                     pair_w=getattr(args, "pair_loss", 0.5) or 0.5,
                     pair_margin=getattr(args, "pair_margin", 0.3),
                     token_cols_tr=token_cols_tr, token_cols_va=token_cols_va,
                     satdrop=getattr(args, "satdrop", 0.0),
                     satdrop_cols=satdrop_cols,
                     distill_w=getattr(args, "distill_w", 0.1),
                     ema=getattr(args, "ema", False),
                     swa=getattr(args, "swa", False),
                     rdrop=getattr(args, "rdrop", 0.0),
                     supcon=getattr(args, "supcon", 0.0),
                     supcon_fused=getattr(args, "supcon_fused", False),
                     supcon_temp=getattr(args, "supcon_temp", 0.1),
                     supcon_proj=getattr(args, "supcon_proj", False),
                     freeze_layers=getattr(args, "freeze_layers", 0),
                     es_metric=getattr(args, "es_metric", "f1"),
                     conf_floor=getattr(args, "conf_floor", None),
                     mc_eval=getattr(args, "mc_eval", 0))
    logits = res["val"]
    labels = dev["hard"].values
    probs  = softmax(logits, axis=-1)[:, 1]
    preds_05 = (probs >= 0.5).astype(int)
    acc_05 = float(accuracy_score(labels, preds_05))
    f1_05  = float(f1_score(labels, preds_05, average="macro"))
    thresh, f1_t = tune_threshold(logits, labels)
    preds_t = (probs >= thresh).astype(int)
    acc_t = float(accuracy_score(labels, preds_t))
    print(f"\nDEV (n={len(dev)}): @0.5 acc={acc_05:.4f} macroF1={f1_05:.4f} | "
          f"@t={thresh:.2f} acc={acc_t:.4f} macroF1={f1_t:.4f}", flush=True)
    print(classification_report(labels, preds_t,
                                target_names=["none", "enthymeme"], digits=4),
          flush=True)

    ddf = dev[["id", "hard", "p_soft", "p_ds", "agreement", "majority_3class",
               "n_edus"]].copy()
    ddf["p_enth"] = probs
    ddf["pred_05"] = preds_05
    ddf["pred_tuned"] = preds_t
    ddf.to_csv(f"{outdir}/dev_predictions.csv", index=False)
    metrics = {"run": run_name, "protocol": "dev",
               "dev": {"acc_at_05": acc_05, "macro_f1_at_05": f1_05,
                       "threshold": float(thresh), "acc_at_t": acc_t,
                       "macro_f1_at_t": float(f1_t)},
               "class_weights": class_weights, "extra_dim": used_dim}

    if test is not None:
        t_probs = softmax(res["test"], axis=-1)[:, 1]
        t_lab   = test["hard"].values
        t_05    = (t_probs >= 0.5).astype(int)
        t_tuned = (t_probs >= thresh).astype(int)   # dev-frozen threshold
        t_f1_05 = float(f1_score(t_lab, t_05, average="macro"))
        t_f1_t  = float(f1_score(t_lab, t_tuned, average="macro"))
        print(f"TEST (n={len(test)}): @0.5 acc="
              f"{accuracy_score(t_lab, t_05):.4f} macroF1={t_f1_05:.4f} | "
              f"@dev-t={thresh:.2f} macroF1={t_f1_t:.4f}", flush=True)
        tdf = test[["id", "hard", "p_soft"]].copy()
        tdf["p_enth"] = t_probs
        tdf.to_csv(f"{outdir}/test_predictions.csv", index=False)
        metrics["test"] = {"macro_f1_at_05": t_f1_05,
                           "acc_at_05": float(accuracy_score(t_lab, t_05)),
                           "macro_f1_at_dev_t": t_f1_t,
                           "dev_threshold": float(thresh)}

    with open(f"{outdir}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved {outdir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["textonly", "disco", "gated", "structext",
                                       "relemb", "distill", "segsplit",
                                       "verbsplit", "proto", "mxsplit", "gatedsplit",
                                       "gatedverbsplit", "dualpool", "regsplit",
                                       "betabinsplit", "betabin", "ordinalsplit",
                                       "selfcf", "cls4split", "strictsplit",
                                       "edumark", "reorder", "claimonly", "supponly",
                                       "dmsplit", "shuffleaux", "tropeaux",
                                       "tropetext"],
                    required=True)
    ap.add_argument("--cv_full1482", action="store_true",
                    help="protocol cv: assign the 148 test tweets into the 5 "
                         "folds (stratified by hard, seed 42) so OOF covers "
                         "all 1482. ERROR-ANALYSIS ONLY — numbers from such "
                         "runs are contaminated w.r.t. the frozen test shots "
                         "and must never be compared to them.")
    ap.add_argument("--cv_skip_test", action="store_true",
                    help="protocol cv: stop after OOF (no final model, test "
                         "untouched) — default mode for CV research")
    ap.add_argument("--subsample", type=int, default=0,
                    help="learning curve: stratified subsample of the CV "
                         "pool to this size (protocol cv only)")
    ap.add_argument("--subsample_seed", type=int, default=SEED,
                    help="draw seed for --subsample (repeat-draw curves)")
    ap.add_argument("--conf_floor", type=float, default=None,
                    help="annotator-confidence example weighting: weight = "
                         "floor + (1-floor)*|2p-1| (soft labels only)")
    ap.add_argument("--cw_pos", type=float, default=1.0,
                    help="multiplier on the positive class weight (FP-skew "
                         "rebalance)")
    ap.add_argument("--eval_test", action="store_true",
                    help="ALSO predict the 148 held-out test tweets (frozen "
                         "thresholds; consolidation shot only)")
    ap.add_argument("--swa", action="store_true",
                    help="final model = average of epoch-end weights after "
                         "epoch 3 (plateau SWA) instead of best-epoch restore")
    ap.add_argument("--rdrop", type=float, default=0.0,
                    help="R-Drop weight: two dropout forwards + symmetric KL")
    ap.add_argument("--external_mode", choices=["mix", "pretrain"],
                    default="mix",
                    help="mix: concat external rows into each fold's train; "
                         "pretrain: 2-epoch external stage, then real-only")
    ap.add_argument("--external", choices=["smm4h"], default=None,
                    help="append external training rows (never in eval folds) "
                         "from external_<name>.csv")
    ap.add_argument("--supcon_pre", type=int, default=0,
                    help="two-stage: contrastive-only for E epochs, then pure CE")
    ap.add_argument("--softf1", action="store_true",
                    help="train with a differentiable macro-F1 surrogate loss")
    ap.add_argument("--freeze_layers", type=int, default=0,
                    help="freeze embeddings + this many bottom encoder layers")
    ap.add_argument("--msd", type=int, default=0,
                    help="multi-sample dropout: average loss over K head draws")
    ap.add_argument("--dither", action="store_true",
                    help="per-step stochastic hard labels y~Bernoulli(p_soft)")
    ap.add_argument("--exclude_train", default=None,
                    help="csv with an 'id' column: drop these rows from CV "
                         "TRAINING folds only (eval folds untouched)")
    ap.add_argument("--cv_es_subset", type=int, default=0,
                    help="CV: early-stop each fold on a stratified subset of "
                         "this size (OOF still scored on the full fold val)")
    ap.add_argument("--es_metric", choices=["f1", "loss"], default="f1",
                    help="early-stopping metric")
    ap.add_argument("--supcon_temp", type=float, default=0.1,
                    help="supcon temperature")
    ap.add_argument("--supcon_proj", action="store_true",
                    help="SimCLR-style projection head for the supcon loss")
    ap.add_argument("--mc_eval", type=int, default=0,
                    help="MC-dropout inference: average N dropout-active forward passes")
    ap.add_argument("--supcon_fused", action="store_true",
                    help="hook the supcon loss on the fused (post-gate) representation")
    ap.add_argument("--supcon", type=float, default=0.0,
                    help="auxiliary supervised-contrastive loss weight on the "
                         "pooled representation")
    ap.add_argument("--distill_w", type=float, default=0.1,
                    help="weight of the parser-distillation aux losses "
                         "(arch distill)")
    ap.add_argument("--labels", choices=["hard", "soft", "ds"], required=True)
    ap.add_argument("--protocol", choices=["cv", "dev"], default="cv")
    ap.add_argument("--rst_feats", choices=["v1", "v2", "v3", "v4", "v5", "v8", "v9", "v10", "v3dm", "v3both", "v3r", "unirst", "tropes", "v3tropes"], default="v1",
                    help="feature file for disco/gated (v2 = +argumentative/spine; "
                         "v3 = 16-dim mechanism-targeted length-free; "
                         "unirst = features from unirst trees)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--ema", type=float, nargs="?", const=0.999, default=0.0,
                    help="evaluate an EMA of the weights with this decay "
                         "(flag alone = 0.999; 0 = off)")
    ap.add_argument("--satdrop", type=float, default=0.0,
                    help="satellite-dropout probability (0 = off): stochastic "
                         "attention-masking of satellite spans during training; "
                         "elab drops keep the label, arg drops on confident "
                         "'none' rows flip the soft target to 0.75")
    ap.add_argument("--flip_target", type=float, default=None,
                    help="override the argflip soft target (default: as in the "
                         "augmentation csv, 0.75)")
    ap.add_argument("--pair_loss", type=float, default=0.0,
                    help="weight of the counterfactual pair loss (0 = off); "
                         "requires --augment and --protocol dev")
    ap.add_argument("--pair_margin", type=float, default=0.3,
                    help="argflip margin: p_enth(aug) - p_enth(orig) >= margin")
    ap.add_argument("--augment", nargs="?", const="rstdt",
                    choices=["rstdt", "gumrrg", "unirst", "synthqwen",
                             "synthclaude", "flipnone", "flipnone2",
                             "smm4hcut", "smm4hcutvax", "smm4hcutpure",
                             "rstdt_e2n", "unirst_e2n"], default=None,
                    help="append RST-guided augmented examples; value picks which "
                         "parser's trees generated them")
    args = ap.parse_args()
    if args.augment and args.arch not in ("textonly", "gated", "relemb",
                                          "distill", "segsplit", "verbsplit",
                                          "proto", "mxsplit"):
        raise SystemExit("--augment supports textonly, gated, relemb, "
                         "distill, segsplit, verbsplit, proto or mxsplit")
    if args.arch in ("relemb", "distill") and args.protocol == "cv" and \
            args.augment is not None:
        raise SystemExit(f"{args.arch} on cv supports no augment")
    if args.arch in ("relemb", "distill") and args.protocol == "dev" and \
            args.augment not in (None, "rstdt"):
        raise SystemExit(f"{args.arch} on dev supports --augment rstdt|none")
    if args.arch in ("mxsplit", "proto") and args.protocol != "dev":
        raise SystemExit(f"{args.arch} supports --protocol dev only")
    if args.arch in ("segsplit", "verbsplit", "gatedsplit", "gatedverbsplit",
                     "dualpool", "regsplit", "betabinsplit", "ordinalsplit",
                     "selfcf", "cls4split", "strictsplit", "dmsplit", "shuffleaux") and \
            args.augment is not None:
        raise SystemExit(f"{args.arch} supports --augment rstdt|unirst|none")
    # gated + augment needs features for the augmented texts; available for:
    GATED_AUG_FEATS = {("rstdt", "v1"): "rst_features_rstdt_aug.csv",
                       ("rstdt", "v3"): "rst_features_v3_aug.csv",
                       ("unirst", "unirst"): "rst_features_unirst_aug.csv",
                       ("rstdt_e2n", "v1"):
                           "attic/e2n/rst_features_rstdt_e2n_aug.csv",
                       ("unirst_e2n", "unirst"):
                           "attic/e2n/rst_features_unirst_e2n_aug.csv"}
    if args.protocol == "dev" and args.augment and args.arch == "gated" \
            and (args.augment, args.rst_feats) not in GATED_AUG_FEATS:
        raise SystemExit(f"gated + augment supports {list(GATED_AUG_FEATS)} "
                         "(augment, rst_feats) combinations on dev protocol")

    feat_sfx = {"v1": "", "v2": "_v2", "v3": "_v3", "v4": "_v4", "v5": "_v5", "v8": "_v8", "v9": "_v9", "v10": "_v10",
                "v3dm": "_v3dm", "v3both": "_v3both", "v3r": "_v3r",
                "unirst": "_uni", "tropes": "_tropes",
                "v3tropes": "_v3tropes"}[args.rst_feats] \
        if args.arch in ("disco", "gated", "gatedsplit", "gatedverbsplit",
                         "tropeaux") else ""
    aug_sfx  = {"rstdt": "_aug", "gumrrg": "_auggum", "unirst": "_auguni",
                "synthqwen": "_augsq", "synthclaude": "_augsc",
                "flipnone": "_augfn",
                "flipnone2": "_augfn2",
                "smm4hcut": "_augsmc",
                "smm4hcutvax": "_augsmcv",
                "smm4hcutpure": "_augsmcp",
                "rstdt_e2n": "_aug_e2n", "unirst_e2n": "_auguni_e2n",
                None: ""}[args.augment]
    seed_sfx = f"_s{args.seed}" if args.seed != SEED else ""
    pair_sfx = "_pair" if args.pair_loss else ""
    if args.flip_target:
        pair_sfx += f"_ft{int(round(args.flip_target * 100))}"
    if args.satdrop:
        pair_sfx += f"_sd{int(round(args.satdrop * 100))}"
        if args.protocol != "dev":
            raise SystemExit("--satdrop requires --protocol dev")
    if args.arch == "distill":
        pair_sfx += f"_dw{int(round(args.distill_w * 100))}"
    if args.freeze_layers:
        pair_sfx += f"_fz{args.freeze_layers}"
    if args.msd:
        pair_sfx += f"_msd{args.msd}"
    if args.dither:
        pair_sfx += "_dith"
    if args.softf1:
        pair_sfx += "_sf1"
    if args.supcon_pre:
        pair_sfx += f"_pre{args.supcon_pre}"
    if getattr(args, "external", None):
        pair_sfx += f"_ext{args.external}"
        if args.external_mode == "pretrain":
            pair_sfx += "P"
    if getattr(args, "exclude_train", None):
        import os as _os
        pair_sfx += "_x" + _os.path.splitext(
            _os.path.basename(args.exclude_train))[0][:12]
    if getattr(args, "subsample", 0):
        pair_sfx += f"_ss{args.subsample}"
        if getattr(args, "subsample_seed", SEED) != SEED:
            pair_sfx += f"d{args.subsample_seed}"
    if getattr(args, "cv_full1482", False):
        pair_sfx += "_full1482"
    if getattr(args, "conf_floor", None) is not None:
        pair_sfx += f"_cf{int(round(args.conf_floor * 100))}"
    if getattr(args, "cw_pos", 1.0) != 1.0:
        pair_sfx += f"_cwp{int(round(args.cw_pos * 100))}"
    if args.es_metric == "loss":
        pair_sfx += "_esl"
    if args.ema:
        pair_sfx += "_ema" if args.ema == 0.999 else \
            f"_ema{int(round(args.ema * 100))}"
    if args.swa:
        pair_sfx += "_swa"
    if args.rdrop:
        pair_sfx += f"_rd{int(round(args.rdrop * 10))}"
    if args.supcon:
        tag = int(round(abs(args.supcon) * 100))
        pair_sfx += f"_scs{tag}" if args.supcon < 0 else f"_sc{tag}"
        if args.supcon_temp != 0.1:
            pair_sfx += f"_t{int(round(args.supcon_temp * 100)):02d}"
        if args.supcon_proj:
            pair_sfx += "_proj"
    if args.pair_loss and (not args.augment or args.protocol != "dev"):
        raise SystemExit("--pair_loss requires --augment and --protocol dev")
    run_name = f"{args.arch}{feat_sfx}{aug_sfx}{pair_sfx}_{args.labels}{seed_sfx}"
    if "large" in MODEL_NAME:
        run_name += "_lg"
    outdir   = f"{BASE}/results/{run_name}"

    set_seed(SEED)
    df = pd.read_csv(f"{BASE}/labels.csv", dtype={"id": str})
    df["tweet_text"] = df["tweet_text"].fillna("")

    fdf = None
    if args.arch in ("disco", "gated", "gatedsplit", "gatedverbsplit",
                     "tropeaux"):
        feat_file = {"v1": "rst_features.csv", "v2": "rst_features_v2.csv",
                     "v5": "rst_features_v5.csv",
                     "v8": "rst_features_v8.csv",
                     "v9": "rst_features_v9.csv",
                     "v10": "rst_features_v10.csv",
                     "v3": "rst_features_v3.csv", "v4": "rst_features_v4.csv",
                     "v3dm": "rst_features_v3dm.csv",
                     "v3both": "rst_features_v3both.csv",
                     "v3r": "rst_features_v3r.csv",
                     "unirst": "rst_features_unirst.csv",
                     "tropes": "trope_features.csv",
                     "v3tropes": "trope_features_v3.csv"}[args.rst_feats]
        fdf = pd.read_csv(f"{BASE}/{feat_file}", dtype={"id": str})
        if getattr(args, "external", None) and args.rst_feats == "v3":
            fdf = pd.concat([fdf, pd.read_csv(
                f"{BASE}/rst_features_v3_{args.external}.csv",
                dtype={"id": str})], ignore_index=True) \
                .drop_duplicates(subset="id")
        if args.augment and args.arch == "gated" and \
                (args.augment, args.rst_feats) in GATED_AUG_FEATS:
            aug_fdf = pd.read_csv(
                f"{BASE}/{GATED_AUG_FEATS[(args.augment, args.rst_feats)]}",
                dtype={"id": str})
            fdf = pd.concat([fdf, aug_fdf], ignore_index=True)
        # combos without an aug-feature file (e.g. synthetics): aug rows
        # simply get zero features via the merge fillna

    if args.protocol == "dev":
        run_dev_protocol(args, df, fdf, run_name=run_name)
        return
    os.makedirs(outdir, exist_ok=True)

    # CV path below still uses a positional feature matrix aligned to df rows
    feats_all = None
    extra_dim = 0
    if fdf is not None:
        merged = df[["id"]].merge(fdf, on="id", how="left").fillna(0.0)
        feats_all = merged.drop(columns="id").values.astype(np.float32)
        extra_dim = feats_all.shape[1]

    if getattr(args, "cv_full1482", False):
        # error-analysis mode: fold-assign the test rows too (stratified)
        from sklearn.model_selection import StratifiedKFold as _SKF
        tmask = df["split"] == "test"
        tsub = df[tmask]
        skf = _SKF(5, shuffle=True, random_state=SEED)
        for k, (_, va) in enumerate(
                skf.split(tsub, tsub["hard"]), start=1):
            df.loc[tsub.index[va], "fold"] = k
        print(f"cv_full1482: test rows folded in -> pool "
              f"{int((df['fold'] > 0).sum())}", flush=True)
    pool = df[df["fold"] > 0].copy()                 # 1334 train+dev
    if getattr(args, "subsample", 0):
        # learning-curve mode: stratified (fold x hard) subsample of the pool
        frac = args.subsample / len(pool)
        pool = pool.groupby(["fold", "hard"], group_keys=False).apply(
            lambda g: g.sample(max(1, round(len(g) * frac)),
                               random_state=getattr(args, "subsample_seed",
                                                    SEED)))
        pool = pool.sort_index()
        print(f"subsample: pool -> {len(pool)} "
              f"(target {args.subsample})", flush=True)
    test = df[df["split"] == "test"].copy()          # 148
    pool_pos = pool.index.values                     # df row positions
    test_pos = test.index.values

    # ── claim/support transform (pool, test, and augmented rows) ──
    split_arch = args.arch in ("segsplit", "verbsplit", "gatedsplit",
                               "gatedverbsplit", "dualpool", "regsplit",
                               "betabinsplit", "ordinalsplit", "selfcf",
                               "cls4split", "strictsplit", "dmsplit",
                               "shuffleaux")
    seg_trees = {}
    dm_text = {}
    if split_arch:
        tree_files = [f"{BASE}/rst_trees_dmrst.jsonl"] \
            if args.arch == "dmsplit" else [f"{BASE}/rst_trees.jsonl"]
        if getattr(args, "external", None):
            tree_files.append(f"{BASE}/rst_trees_{args.external}.jsonl")
        if getattr(args, "augment", None) == "rstdt":
            tree_files.append(f"{BASE}/rst_trees_rstdt_aug.jsonl")
        elif getattr(args, "augment", None) == "unirst":
            tree_files.append(f"{BASE}/rst_trees_unirst_aug.jsonl")
        shuffle_edus = {}
        for tf in tree_files:
            with open(tf) as f:
                for line in f:
                    r = json.loads(line)
                    seg_trees[str(r["id"])] = r.get("rst_tree")
                    if args.arch == "dmsplit":
                        dm_text[str(r["id"])] = r.get("tweet_text")
                    if args.arch == "shuffleaux":
                        shuffle_edus[str(r["id"])] = r.get("edus") or []

    structs = load_structures() if args.arch == "structext" else None

    def apply_split(frame):
        if structs is not None:
            frame["seg_pair"] = [structs.get(i) or "e" for i in frame["id"]]
            return
        if not split_arch:
            frame["seg_pair"] = ""
            return
        cs = [split_claim_support(seg_trees.get(i),
                                  dm_text.get(str(i), str(t))
                                  if args.arch == "dmsplit" else str(t),
                                  verbalize=args.arch in ("verbsplit", "gatedverbsplit"),
                                  strict=args.arch == "strictsplit")
              for i, t in zip(frame["id"], frame["tweet_text"])]
        if args.arch == "shuffleaux":
            import numpy as _np
            shuf = []
            for i, t in zip(frame["id"], frame["tweet_text"]):
                r = shuffle_edus.get(str(i))
                if r and len(r) > 1:
                    rng = _np.random.default_rng(hash(str(i)) % (2**31))
                    order = rng.permutation(len(r))
                    shuf.append(" ".join(r[j] for j in order))
                else:
                    shuf.append(str(t))
            frame["seg_pair"] = shuf                 # shuffled; text stays
        elif args.arch == "selfcf":
            frame["seg_pair"] = [c for c, _ in cs]   # claim; text stays full
        else:
            frame["tweet_text"] = [c for c, _ in cs]
            frame["seg_pair"] = [s for _, s in cs]

    apply_split(pool)
    apply_split(test)

    # ── fold-aware augmentation pool ──
    aug_pool = None
    if getattr(args, "augment", None):
        aug_pool = pd.read_csv(f"{BASE}/{AUG_FILES[args.augment]}",
                               dtype={"id": str})
        aug_pool["p_ds"] = aug_pool["p_soft"]
        if "src" not in aug_pool.columns:
            aug_pool["src"] = aug_pool["id"].str.rsplit("_", n=1).str[0]
        aug_pool["src"] = aug_pool["src"].astype(str)
        apply_split(aug_pool)
        print(f"augmentation pool: {len(aug_pool)} rows (fold-aware)",
              flush=True)

    class_weights = get_class_weights(pool, args.labels)
    if getattr(args, "cw_pos", 1.0) != 1.0:
        class_weights = [class_weights[0], class_weights[1] * args.cw_pos]
        print(f"cw_pos {args.cw_pos}: class_weights -> "
              f"{[round(w, 3) for w in class_weights]}", flush=True)
    if args.arch in ("relemb", "distill"):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    else:
        tokenizer = DebertaV2Tokenizer.from_pretrained(MODEL_NAME)
    print(f"RUN {run_name} | n_pool={len(pool)} n_test={len(test)} | "
          f"cw={[round(w, 3) for w in class_weights]} | extra_dim={extra_dim}",
          flush=True)

    # ── 5-fold CV -> OOF ──
    oof = pool[["id", "fold", "hard", "p_soft", "p_ds", "agreement",
                "majority_3class", "n_edus"]].copy()
    oof["p_enth"] = np.nan
    oof["pred"]   = -1
    fold_results  = []

    def feat_lookup(frame):
        m = frame[["id"]].merge(fdf, on="id", how="left")
        return m.drop(columns="id").fillna(0.0).values.astype(np.float32)

    excl_ids = set()
    if getattr(args, "exclude_train", None):
        excl_ids = set(pd.read_csv(f"{BASE}/{args.exclude_train}",
                                   dtype={"id": str})["id"])
        print(f"exclude_train: {len(excl_ids)} ids", flush=True)

    ext_pool = None
    if getattr(args, "external", None):
        ext_pool = pd.read_csv(f"{BASE}/external_{args.external}.csv",
                               dtype={"id": str})
        ext_pool["p_ds"] = ext_pool["p_soft"]
        apply_split(ext_pool)   # split archs: uses trees when parsed, else
                                # falls back to claim=full text, support=""
        print(f"external pool ({args.external}): {len(ext_pool)} rows",
              flush=True)

    # RST text transforms (single-sequence): edumark / reorder
    if args.arch in ("edumark", "reorder", "claimonly", "supponly"):
        recs = {}
        with open(f"{BASE}/rst_trees.jsonl") as f:
            for line in f:
                r = json.loads(line)
                recs[str(r["id"])] = r

        def transform(frame):
            out = []
            for i, t in zip(frame["id"], frame["tweet_text"]):
                r = recs.get(str(i))
                t = str(t)
                if not r:
                    out.append(t); continue
                if args.arch == "edumark":
                    edus = r.get("edus") or []
                    out.append(" | ".join(edus) if len(edus) > 1 else t)
                    continue
                c, s = split_claim_support(r.get("rst_tree"), t)
                if args.arch == "claimonly":
                    out.append(c)
                elif args.arch == "supponly":
                    out.append(s if s else "(no support stated)")
                else:
                    out.append(f"{c} || {s}" if s else c)
            frame["tweet_text"] = out
        transform(pool)
        transform(test)
        print(f"  [{args.arch}] texts transformed", flush=True)

    if args.arch == "tropetext":
        apply_tropetext(pool, test)
        print("  [tropetext] trope flags verbalized into inputs", flush=True)

    # token-level structure targets/inputs for relemb / distill on CV
    tok_smap = tok_v3 = None
    if args.arch in ("relemb", "distill"):
        from common_train import MAX_LEN
        from relemb_utils import load_struct_map, token_struct_ids
        tok_smap = load_struct_map(f"{BASE}/rst_trees.jsonl")
        if args.arch == "distill":
            tok_v3 = pd.read_csv(f"{BASE}/rst_features_v3.csv",
                                 dtype={"id": str})[["id", "v3_6"]]

    def token_cols_for(frame, with_targets):
        from common_train import MAX_LEN
        from relemb_utils import token_struct_ids
        r, n, d, cov = token_struct_ids(frame["tweet_text"].tolist(),
                                        frame["id"].tolist(), tok_smap,
                                        tokenizer, MAX_LEN)
        if args.arch == "relemb":
            return {"rel_ids": r, "nuc_ids": n, "depth_ids": d}
        has_arg = frame[["id"]].merge(tok_v3, on="id", how="left")                                ["v3_6"].fillna(0).astype(np.int64).values
        return {"nuc_ids": n, "has_arg": has_arg} if with_targets else None

    for fold in sorted(pool["fold"].unique()):
        tr_mask = pool["fold"] != fold
        tr, va  = pool[tr_mask], pool[~tr_mask]
        if aug_pool is not None:
            # in-pool srcs: only when the source tweet is in the training
            # folds (leakage guard); external srcs (e.g. smm4h_*): always
            pool_ids = set(pool["id"])
            fold_aug = aug_pool[aug_pool["src"].isin(set(tr["id"])) |
                                ~aug_pool["src"].isin(pool_ids)]
            tr = pd.concat([tr, fold_aug], ignore_index=True)
        ext_mix = ext_pool is not None and \
            getattr(args, "external_mode", "mix") == "mix"
        if getattr(args, "exclude_train", None):
            n0 = len(tr)
            tr = tr[~tr["id"].isin(excl_ids)]
            if fold == 1:
                print(f"  [exclude_train] dropped {n0 - len(tr)} rows "
                      f"from training fold", flush=True)
        if ext_mix:
            tr = pd.concat([tr, ext_pool], ignore_index=True)
        cw = get_class_weights(tr, args.labels) \
            if (aug_pool is not None or ext_mix) else class_weights
        pretrain_data = None
        if ext_pool is not None and not ext_mix:
            pretrain_data = [ext_pool["tweet_text"].tolist(),
                             get_targets(ext_pool, args.labels),
                             None,
                             ext_pool["seg_pair"].tolist()
                             if split_arch else None]

        extra_tr = extra_va = None
        used_dim = extra_dim
        if fdf is not None:
            f_tr, f_va = feat_lookup(tr), feat_lookup(va)
            if args.arch == "tropeaux":
                # binary aux TARGETS, not inputs: no scaling, no dead-drop
                extra_tr, extra_va = f_tr, f_va
                used_dim = extra_tr.shape[1]
            else:
                if args.arch in ("gated", "gatedsplit", "gatedverbsplit"):
                    live = f_tr.std(axis=0) > 0
                    f_tr, f_va = f_tr[:, live], f_va[:, live]
                scaler   = StandardScaler().fit(f_tr)
                extra_tr = scaler.transform(f_tr)
                extra_va = scaler.transform(f_va)
                used_dim = extra_tr.shape[1]
            if pretrain_data is not None:
                f_p = feat_lookup(ext_pool)
                if args.arch in ("gated", "gatedsplit", "gatedverbsplit"):
                    f_p = f_p[:, live]
                pretrain_data[2] = scaler.transform(f_p)

        es, extra_es_ = va, extra_va
        pairs_va_full = va["seg_pair"].tolist() \
            if split_arch or structs is not None else None
        oof_extra = None
        if args.cv_es_subset and args.cv_es_subset < len(va):
            es_i, _ = train_test_split(np.arange(len(va)),
                                       train_size=args.cv_es_subset,
                                       stratify=va["hard"], random_state=SEED)
            es = va.iloc[es_i]
            extra_es_ = extra_va[es_i] if extra_va is not None else None
            oof_extra = {"oof": (va["tweet_text"].tolist(), extra_va,
                                 pairs_va_full)}
        print(f"\nFold {fold}/5 | train={len(tr)} val={len(va)} "
              f"es={len(es)}", flush=True)
        res = train_once(f"{run_name}_f{fold}",
                         tr["tweet_text"].tolist(), es["tweet_text"].tolist(),
                         get_targets(tr, args.labels), get_targets(es, args.labels),
                         tokenizer, cw, args.labels,
                         extra_tr, extra_es_, used_dim, arch=args.arch,
                         predict_extra=oof_extra,
                         pairs_tr=tr["seg_pair"].tolist()
                         if split_arch or structs is not None else None,
                         pairs_va=es["seg_pair"].tolist()
                         if split_arch or structs is not None else None,
                         rdrop=getattr(args, "rdrop", 0.0),
                         supcon=getattr(args, "supcon", 0.0),
                         supcon_fused=getattr(args, "supcon_fused", False),
                         mc_eval=getattr(args, "mc_eval", 0),
                         supcon_temp=getattr(args, "supcon_temp", 0.1),
                         supcon_proj=getattr(args, "supcon_proj", False),
                         max_len=192 if args.arch == "structext" else None,
                         token_cols_tr=token_cols_for(tr, True)
                         if tok_smap is not None else None,
                         token_cols_va=token_cols_for(va, False)
                         if args.arch == "relemb" else None,
                         distill_w=getattr(args, "distill_w", 0.1),
                         es_metric=getattr(args, "es_metric", "f1"),
                         conf_floor=getattr(args, "conf_floor", None),
                         freeze_layers=getattr(args, "freeze_layers", 0),
                         msd=getattr(args, "msd", 0),
                         dither=getattr(args, "dither", False),
                         supcon_pre=getattr(args, "supcon_pre", 0),
                         softf1=getattr(args, "softf1", False),
                         pretrain=tuple(pretrain_data)
                         if pretrain_data is not None else None)
        logits = res["oof"] if oof_extra is not None else res["val"]
        labels = va["hard"].values
        probs  = softmax(logits, axis=-1)[:, 1]
        thresh, _ = tune_threshold(logits, labels)
        preds  = (probs >= thresh).astype(int)
        acc, f1 = accuracy_score(labels, preds), f1_score(labels, preds, average="macro")
        fold_results.append({"fold": int(fold), "acc": float(acc), "f1": float(f1),
                             "threshold": float(thresh)})
        oof.loc[va.index, "p_enth"] = probs
        oof.loc[va.index, "pred"]   = preds
        print(f"  t={thresh:.2f} acc={acc:.4f} macroF1={f1:.4f}", flush=True)

    agg_f1  = float(f1_score(oof["hard"], oof["pred"], average="macro"))
    agg_acc = float(accuracy_score(oof["hard"], oof["pred"]))
    glob_t, glob_f1 = 0.5, 0.0
    for t in np.arange(0.25, 0.76, 0.01):
        f1 = f1_score(oof["hard"], (oof["p_enth"] >= t).astype(int), average="macro")
        if f1 > glob_f1:
            glob_f1, glob_t = float(f1), float(t)
    print(f"\nOOF aggregated: acc={agg_acc:.4f} macroF1={agg_f1:.4f} | "
          f"global_t={glob_t:.2f} (OOF F1@global_t={glob_f1:.4f})", flush=True)
    print(classification_report(oof["hard"], oof["pred"],
                                target_names=["none", "enthymeme"], digits=4), flush=True)
    oof.to_csv(f"{outdir}/oof_predictions.csv", index=False)

    if getattr(args, "cv_skip_test", False):
        with open(f"{outdir}/metrics.json", "w") as f:
            json.dump({"run": run_name, "protocol": "cv",
                       "folds": fold_results,
                       "oof": {"acc": agg_acc, "macro_f1": agg_f1,
                               "global_t": glob_t,
                               "macro_f1_at_global_t": glob_f1}}, f, indent=2)
        print(f"Saved {outdir} (CV only — test untouched)", flush=True)
        return

    # ── final model: train on all 1334 (10% early-stop split), eval on test ──
    print("\nFinal model on full pool -> test", flush=True)
    tr_i, es_i = train_test_split(np.arange(len(pool)), test_size=0.1,
                                  stratify=pool["hard"], random_state=SEED)
    tr = pool.iloc[tr_i]
    es = pool.iloc[es_i]
    if aug_pool is not None:
        pool_ids = set(pool["id"])
        tr = pd.concat([tr, aug_pool[aug_pool["src"].isin(set(tr["id"])) |
                                     ~aug_pool["src"].isin(pool_ids)]],
                       ignore_index=True)
    cw_final = get_class_weights(tr, args.labels) if aug_pool is not None \
        else class_weights

    extra_tr = extra_es = extra_te = None
    used_dim = extra_dim
    if fdf is not None:
        f_tr, f_es, f_te = feat_lookup(tr), feat_lookup(es), feat_lookup(test)
        if args.arch in ("gated", "gatedsplit", "gatedverbsplit"):
            live = f_tr.std(axis=0) > 0
            f_tr, f_es, f_te = f_tr[:, live], f_es[:, live], f_te[:, live]
        scaler   = StandardScaler().fit(f_tr)
        extra_tr = scaler.transform(f_tr)
        extra_es = scaler.transform(f_es)
        extra_te = scaler.transform(f_te)
        used_dim = extra_tr.shape[1]

    res = train_once(f"{run_name}_final",
                     tr["tweet_text"].tolist(), es["tweet_text"].tolist(),
                     get_targets(tr, args.labels), get_targets(es, args.labels),
                     tokenizer, cw_final, args.labels,
                     extra_tr, extra_es, used_dim, arch=args.arch,
                     pairs_tr=tr["seg_pair"].tolist() if split_arch else None,
                     pairs_va=es["seg_pair"].tolist() if split_arch else None,
                     rdrop=getattr(args, "rdrop", 0.0),
                     supcon=getattr(args, "supcon", 0.0),
                     supcon_fused=getattr(args, "supcon_fused", False),
                     predict_extra={"test": (test["tweet_text"].tolist(),
                                            extra_te,
                                            test["seg_pair"].tolist()
                                            if split_arch else None)})

    test_probs = softmax(res["test"], axis=-1)[:, 1]
    test_preds = (test_probs >= glob_t).astype(int)
    test_labels = test["hard"].values
    test_f1  = float(f1_score(test_labels, test_preds, average="macro"))
    test_acc = float(accuracy_score(test_labels, test_preds))
    print(f"\nTEST (n={len(test)}, t={glob_t:.2f}): acc={test_acc:.4f} "
          f"macroF1={test_f1:.4f}", flush=True)
    test_report = classification_report(test_labels, test_preds,
                                        target_names=["none", "enthymeme"],
                                        digits=4, output_dict=True)
    print(classification_report(test_labels, test_preds,
                                target_names=["none", "enthymeme"], digits=4),
          flush=True)

    tdf = test[["id", "hard", "p_soft", "agreement", "majority_3class", "n_edus"]].copy()
    tdf["p_enth"] = test_probs
    tdf["pred"]   = test_preds
    tdf.to_csv(f"{outdir}/test_predictions.csv", index=False)

    with open(f"{outdir}/metrics.json", "w") as f:
        json.dump({
            "run": run_name,
            "fold_results": fold_results,
            "oof": {"acc": agg_acc, "macro_f1": agg_f1,
                    "global_threshold": glob_t, "f1_at_global_t": glob_f1},
            "test": {"acc": test_acc, "macro_f1": test_f1,
                     "threshold": glob_t, "report": test_report},
            "class_weights": class_weights,
            "extra_dim": extra_dim,
        }, f, indent=2)
    print(f"\nSaved {outdir}/{{oof_predictions,test_predictions,metrics}}",
          flush=True)


if __name__ == "__main__":
    main()
