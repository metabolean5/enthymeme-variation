"""
Canon training components for the enthymeme suite, copied from the proven
tropes2/ scripts (deberta-softlabel-cv.py / deberta-ds-cv.py) with one
extension: optional discourse-feature concatenation at the pooled output
(Chernyavskiy et al. EACL 2024 injection, repos/discourse_propagada_detection).
"""

import copy
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import (
    DebertaV2PreTrainedModel, DebertaV2Model,
    Trainer, TrainerCallback,
)
from transformers.models.deberta_v2.modeling_deberta_v2 import ContextPooler, StableDropout
from transformers.modeling_outputs import SequenceClassifierOutput
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from scipy.special import softmax

# canon recipe (identical across all prior DeBERTa scripts).
# BATCH/GRAD_ACCUM overridable via env to fit contended GPUs; the effective
# batch (BATCH * GRAD_ACCUM = 32) must stay canon.
EPOCHS     = 20
BATCH      = int(os.environ.get("ENTH_BATCH", 16))
GRAD_ACCUM = int(os.environ.get("ENTH_ACCUM", 2))
MAX_LEN    = 128
LR         = float(os.environ.get("ENTH_LR", 2e-5))
WARMUP     = 0.1
PATIENCE   = 5
LLRD       = 0.9
SEED       = 42
MODEL_NAME = os.environ.get("ENTH_MODEL", "microsoft/deberta-v3-base")


def set_seed(s=SEED):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ── Losses (verbatim from deberta-softlabel-cv.py) ───────────────────────────

class SoftFocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0, conf_floor=None):
        super().__init__()
        self.weight = weight
        self.gamma  = gamma
        self.conf_floor = conf_floor   # per-example annotator-confidence wt

    def forward(self, logits, soft_labels):
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        p_t   = (soft_labels * probs).sum(dim=-1)
        focal = (1 - p_t) ** self.gamma
        ce    = -(soft_labels * log_probs).sum(dim=-1)
        per = focal * ce
        if self.weight is not None:
            per = (soft_labels * self.weight.unsqueeze(0)).sum(dim=-1) * per
        if self.conf_floor is not None:
            # weight = floor at maximal disagreement (p=0.5), 1.0 at consensus
            conf = (2 * soft_labels[..., 1] - 1).abs()
            per = (self.conf_floor + (1 - self.conf_floor) * conf) * per
        return per.mean()


# ── Model: canon head + optional extra-feature concat ────────────────────────

class DebertaEnth(DebertaV2PreTrainedModel):
    """Canon DeBERTa classifier. If config.extra_feature_size > 0, concatenates
    a discourse feature vector to the pooled output and projects back to
    hidden size through a 2-layer MLP (Chernyavskiy-style injection).
    config.msd_k > 0: multi-sample dropout (Inoue 2019) — average the loss
    over k dropout draws of the head during training (single pass at eval).
    config.dither: per-step stochastic hard labels y ~ Bernoulli(p_soft)."""

    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        self.pooler  = ContextPooler(config)
        out_dim      = self.pooler.output_dim
        self.extra_feature_size = getattr(config, "extra_feature_size", 0)
        if self.extra_feature_size > 0:
            self.feature_proj = nn.Sequential(
                nn.Linear(out_dim + self.extra_feature_size, out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim),
            )
        self.dropout    = StableDropout(getattr(config, "cls_dropout", config.hidden_dropout_prob))
        self.classifier = nn.Linear(out_dim, 2)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                extra_features=None, **kwargs):
        out    = self.deberta(input_ids, attention_mask=attention_mask)
        pooled = self.pooler(out[0])
        if self.extra_feature_size > 0 and extra_features is not None:
            pooled = self.feature_proj(torch.cat([pooled, extra_features.float()], dim=-1))
        msd_k = getattr(self.config, "msd_k", 0)
        logits = self.classifier(self.dropout(pooled))
        loss   = None
        if labels is not None:
            cw = torch.tensor(self.config.class_weights, dtype=torch.float,
                              device=logits.device)
            if getattr(self.config, "dither", False) and labels.dim() > 1:
                if self.training:
                    y = torch.bernoulli(labels[:, 1].float())
                    soft = torch.stack([1 - y, y], -1)
                else:
                    soft = labels.float()
                labels = soft
            if self.config.loss_type == "hard":
                loss = nn.CrossEntropyLoss(weight=cw)(logits, labels.long())
            else:  # soft / ds targets: [B, 2]
                if labels.dim() == 1:
                    soft = torch.zeros(labels.shape[0], 2, device=logits.device)
                    soft.scatter_(1, labels.long().unsqueeze(1), 1.0)
                    labels = soft
                lf = SoftFocalLoss(weight=cw, gamma=2.0,
                                   conf_floor=getattr(self.config,
                                                      "conf_floor", None))
                if msd_k and self.training:
                    losses = [lf(self.classifier(self.dropout(pooled)),
                                 labels.float()) for _ in range(msd_k)]
                    loss = torch.stack(losses).mean()
                else:
                    loss = lf(logits, labels.float())
        return SequenceClassifierOutput(loss=loss, logits=logits)


class DebertaRelEmb(DebertaV2PreTrainedModel):
    """Canon DeBERTa classifier + token-level discourse-structure embeddings
    (Chernyavskiy et al. EACL 2024): each token's EDU (rel2par, nuclearity,
    depth) embedding is ADDED to its word embedding before the encoder.
    All structure embeddings are zero-initialized -> the model starts exactly
    at canon behavior and learns to use structure only if useful.
    Expects config.n_rel_labels / n_depth_labels."""

    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        self.pooler  = ContextPooler(config)
        H = config.hidden_size
        self.rel_emb   = nn.Embedding(config.n_rel_labels, H)
        self.nuc_emb   = nn.Embedding(3, H)
        self.depth_emb = nn.Embedding(config.n_depth_labels, H)
        self.dropout    = StableDropout(getattr(config, "cls_dropout", config.hidden_dropout_prob))
        self.classifier = nn.Linear(self.pooler.output_dim, 2)
        self.post_init()
        for emb in (self.rel_emb, self.nuc_emb, self.depth_emb):
            nn.init.zeros_(emb.weight)

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                rel_ids=None, nuc_ids=None, depth_ids=None, **kwargs):
        we = self.deberta.embeddings.word_embeddings(input_ids)
        if rel_ids is not None:
            we = we + self.rel_emb(rel_ids) + self.nuc_emb(nuc_ids) \
                    + self.depth_emb(depth_ids)
        out    = self.deberta(inputs_embeds=we, attention_mask=attention_mask)
        pooled = self.dropout(self.pooler(out[0]))
        logits = self.classifier(pooled)
        loss   = None
        if labels is not None:
            cw = torch.tensor(self.config.class_weights, dtype=torch.float,
                              device=logits.device)
            if self.config.loss_type == "hard":
                loss = nn.CrossEntropyLoss(weight=cw)(logits, labels.long())
            else:
                if labels.dim() == 1:
                    soft = torch.zeros(labels.shape[0], 2, device=logits.device)
                    soft.scatter_(1, labels.long().unsqueeze(1), 1.0)
                    labels = soft
                loss = SoftFocalLoss(weight=cw, gamma=2.0)(logits, labels.float())
        return SequenceClassifierOutput(loss=loss, logits=logits)


class DebertaDistill(DebertaV2PreTrainedModel):
    """Canon DeBERTa classifier + parser-distillation auxiliary heads.
    Structure is a training TARGET, never an input: (1) token head predicts
    nucleus-vs-satellite for tokens inside EDUs (from nuc_ids: 0 none/pad,
    1 nucleus, 2 satellite); (2) global head predicts has-ARG-satellite.
    Aux losses weighted by config.distill_w; inference is exactly canon."""

    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        self.pooler  = ContextPooler(config)
        out_dim      = self.pooler.output_dim
        self.dropout    = StableDropout(getattr(config, "cls_dropout", config.hidden_dropout_prob))
        self.classifier = nn.Linear(out_dim, 2)
        self.token_head = nn.Linear(config.hidden_size, 2)
        self.glob_head  = nn.Linear(out_dim, 1)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                nuc_ids=None, has_arg=None, **kwargs):
        out    = self.deberta(input_ids, attention_mask=attention_mask)
        seq    = out[0]
        pooled = self.pooler(seq)
        logits = self.classifier(self.dropout(pooled))
        loss   = None
        if labels is not None:
            cw = torch.tensor(self.config.class_weights, dtype=torch.float,
                              device=logits.device)
            if self.config.loss_type == "hard":
                loss = nn.CrossEntropyLoss(weight=cw)(logits, labels.long())
            else:
                if labels.dim() == 1:
                    soft = torch.zeros(labels.shape[0], 2, device=logits.device)
                    soft.scatter_(1, labels.long().unsqueeze(1), 1.0)
                    labels = soft
                loss = SoftFocalLoss(weight=cw, gamma=2.0)(logits, labels.float())
            w = getattr(self.config, "distill_w", 0.1)
            if nuc_ids is not None:
                m = (nuc_ids > 0) & attention_mask.bool()
                if m.any():
                    tok_logits = self.token_head(seq)
                    loss = loss + w * nn.CrossEntropyLoss()(
                        tok_logits[m], (nuc_ids[m] - 1).long())
            if has_arg is not None:
                loss = loss + w * nn.BCEWithLogitsLoss()(
                    self.glob_head(pooled).squeeze(-1), has_arg.float())
        return SequenceClassifierOutput(loss=loss, logits=logits)


class DebertaGatedFusion(DebertaV2PreTrainedModel):
    """Gated late fusion (ported from tropes2/deberta-rst-gated.py): dedicated
    RST encoder branch + learned per-dimension gate, residual fusion with the
    text branch. Loss handling matches DebertaEnth (hard CE / SoftFocal)."""

    PROJ_DIM = 256

    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        self.pooler  = ContextPooler(config)
        dim      = self.pooler.output_dim
        rst_size = config.extra_feature_size
        P        = self.PROJ_DIM

        self.text_proj = nn.Sequential(
            nn.Linear(dim, P), nn.LayerNorm(P))
        self.rst_encoder = nn.Sequential(
            nn.Linear(rst_size, P), nn.LayerNorm(P), nn.GELU(),
            nn.Linear(P, P), nn.LayerNorm(P), nn.GELU())
        self.gate = nn.Sequential(
            nn.Linear(P * 2, P), nn.GELU(),
            nn.Linear(P, P), nn.Sigmoid())
        self.fusion_norm = nn.LayerNorm(P)
        self.classifier  = nn.Linear(P, 2)
        self.dropout = StableDropout(getattr(config, "cls_dropout", config.hidden_dropout_prob))
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                extra_features=None, **kwargs):
        out    = self.deberta(input_ids, attention_mask=attention_mask)
        text_h = self.text_proj(self.pooler(out[0]))
        if extra_features is not None:
            rst_h = self.rst_encoder(extra_features.float())
            gate  = self.gate(torch.cat([text_h, rst_h], dim=-1))
            fused = self.fusion_norm(text_h + gate * rst_h)
        else:
            fused = self.fusion_norm(text_h)
        logits = self.classifier(self.dropout(fused))
        loss = None
        if labels is not None:
            cw = torch.tensor(self.config.class_weights, dtype=torch.float,
                              device=logits.device)
            if self.config.loss_type == "hard":
                loss = nn.CrossEntropyLoss(weight=cw)(logits, labels.long())
            else:
                if labels.dim() == 1:
                    soft = torch.zeros(labels.shape[0], 2, device=logits.device)
                    soft.scatter_(1, labels.long().unsqueeze(1), 1.0)
                    labels = soft
                loss = SoftFocalLoss(weight=cw, gamma=2.0)(logits, labels.float())
        return SequenceClassifierOutput(loss=loss, logits=logits)


# ── LLRD Trainer (verbatim) ──────────────────────────────────────────────────

class LLRDTrainer(Trainer):
    def __init__(self, llrd_factor=LLRD, base_lr=LR, **kwargs):
        self.llrd_factor = llrd_factor; self.base_lr = base_lr
        super().__init__(**kwargs)

    def create_optimizer(self):
        model    = self.model
        no_decay = ["bias", "LayerNorm.weight"]
        n        = model.config.num_hidden_layers
        groups   = []
        emb_lr   = self.base_lr * (self.llrd_factor ** n)
        groups  += [
            {"params": [p for nm, p in model.deberta.embeddings.named_parameters()
                        if not any(nd in nm for nd in no_decay)], "lr": emb_lr, "weight_decay": 0.01},
            {"params": [p for nm, p in model.deberta.embeddings.named_parameters()
                        if any(nd in nm for nd in no_decay)],     "lr": emb_lr, "weight_decay": 0.0},
        ]
        for i, layer in enumerate(model.deberta.encoder.layer):
            lr_i = self.base_lr * (self.llrd_factor ** (n - i - 1))
            groups += [
                {"params": [p for nm, p in layer.named_parameters()
                            if not any(nd in nm for nd in no_decay)], "lr": lr_i, "weight_decay": 0.01},
                {"params": [p for nm, p in layer.named_parameters()
                            if any(nd in nm for nd in no_decay)],     "lr": lr_i, "weight_decay": 0.0},
            ]
        groups.append({"params": [p for nm, p in model.named_parameters() if "deberta" not in nm],
                       "lr": self.base_lr, "weight_decay": 0.01})
        self.optimizer = AdamW(groups, lr=self.base_lr)
        return self.optimizer


# ── Satellite-dropout collator ───────────────────────────────────────────────

class SatDropCollator:
    """Stochastic structural masking (training batches only; eval batches lack
    the span columns and pass through untouched).

    Per row, independent draws:
      - elab_span present, prob p: zero its attention-mask tokens (label kept)
      - arg_span present + can_flip, prob p: zero its tokens AND set the
        soft target to flip_target (hard target to 1) — dynamic argflip.
    """

    def __init__(self, p=0.5, flip_target=0.75, mode="soft"):
        self.p = p; self.flip_target = flip_target; self.mode = mode

    def __call__(self, features):
        keys = features[0].keys()
        batch = {k: torch.stack([f[k] for f in features])
                 for k in keys if k not in ("arg_span", "elab_span", "can_flip")}
        if "arg_span" not in keys:
            return batch
        for i, f in enumerate(features):
            es = f["elab_span"]
            if es[0] >= 0 and random.random() < self.p:
                batch["attention_mask"][i, es[0]:es[1]] = 0
            asp = f["arg_span"]
            if asp[0] >= 0 and f["can_flip"] and random.random() < self.p:
                batch["attention_mask"][i, asp[0]:asp[1]] = 0
                if self.mode == "hard":
                    batch["labels"][i] = 1
                else:
                    batch["labels"][i, 0] = 1.0 - self.flip_target
                    batch["labels"][i, 1] = self.flip_target
        return batch


# ── Pair-consistency Trainer ─────────────────────────────────────────────────

class PairLLRDTrainer(LLRDTrainer):
    """LLRDTrainer + counterfactual pair loss over augmentation pairs.

    Train batches may carry a counterpart example per row (input_ids2 /
    attention_mask2 / extra_features2 / pair_type). pair_type: 0 = no pair,
    1 = elabkeep (label-preserving deletion -> predictions should MATCH),
    2 = argflip (support deleted -> counterpart should be MORE enthymeme by
    at least `pair_margin`). Eval batches carry none of these -> canon loss."""

    def __init__(self, pair_w=0.5, pair_margin=0.3, **kwargs):
        self.pair_w = pair_w; self.pair_margin = pair_margin
        super().__init__(**kwargs)

    def compute_loss(self, model, inputs, return_outputs=False):
        p_ids   = inputs.pop("input_ids2", None)
        p_mask  = inputs.pop("attention_mask2", None)
        p_extra = inputs.pop("extra_features2", None)
        p_type  = inputs.pop("pair_type", None)
        outputs = model(**inputs)
        loss    = outputs.loss
        if p_ids is not None and p_type is not None and (p_type > 0).any():
            valid = p_type > 0
            kw = {"extra_features": p_extra[valid]} if p_extra is not None else {}
            out2 = model(input_ids=p_ids[valid],
                         attention_mask=p_mask[valid], **kw)
            # detach the original side: SoftFocal anchors it to its target;
            # the pair terms only shape the counterfactual RELATIVE to it
            p1 = torch.softmax(outputs.logits[valid].float(), -1)[:, 1].detach()
            p2 = torch.softmax(out2.logits.float(), -1)[:, 1]
            t  = p_type[valid]
            pair_loss = 0.0
            if (t == 1).any():
                pair_loss = pair_loss + ((p1[t == 1] - p2[t == 1]) ** 2).mean()
            if (t == 2).any():
                pair_loss = pair_loss + torch.relu(
                    self.pair_margin - (p2[t == 2] - p1[t == 2])).mean()
            loss = loss + self.pair_w * pair_loss
        return (loss, outputs) if return_outputs else loss


# ── Strategy S4: prototype-similarity classifier ─────────────────────────────

class DebertaProto(DebertaV2PreTrainedModel):
    """Representation-based decision rule: no linear head — classify by cosine
    similarity of the pooled representation to two learned class prototypes,
    scaled by a learnable temperature."""

    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        self.pooler  = ContextPooler(config)
        d = self.pooler.output_dim
        self.prototypes = nn.Parameter(torch.randn(2, d) * 0.02)
        self.log_tau    = nn.Parameter(torch.tensor(2.3))   # tau ≈ 10
        self.dropout = StableDropout(getattr(config, "cls_dropout", config.hidden_dropout_prob))
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kw):
        out    = self.deberta(input_ids, attention_mask=attention_mask)
        pooled = self.dropout(self.pooler(out[0]))
        z = nn.functional.normalize(pooled.float(), dim=-1)
        P = nn.functional.normalize(self.prototypes.float(), dim=-1)
        logits = (z @ P.T) * self.log_tau.exp()
        loss = None
        if labels is not None:
            cw = torch.tensor(self.config.class_weights, dtype=torch.float,
                              device=logits.device)
            if self.config.loss_type == "hard":
                loss = nn.CrossEntropyLoss(weight=cw)(logits, labels.long())
            else:
                if labels.dim() == 1:
                    soft = torch.zeros(labels.shape[0], 2, device=logits.device)
                    soft.scatter_(1, labels.long().unsqueeze(1), 1.0)
                    labels = soft
                loss = SoftFocalLoss(weight=cw, gamma=2.0)(logits, labels.float())
        return SequenceClassifierOutput(loss=loss, logits=logits)


# ── Strategy S5: multi-exit readout (depth-averaged classification) ──────────

class DebertaMultiExit(DebertaV2PreTrainedModel):
    """Average the logits of independent classifiers on the pooled outputs of
    the last N_EXITS layers — an in-model depth ensemble."""

    N_EXITS = 3

    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        self.poolers = nn.ModuleList(ContextPooler(config)
                                     for _ in range(self.N_EXITS))
        self.heads   = nn.ModuleList(nn.Linear(self.poolers[0].output_dim, 2)
                                     for _ in range(self.N_EXITS))
        self.dropout = StableDropout(getattr(config, "cls_dropout", config.hidden_dropout_prob))
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kw):
        out = self.deberta(input_ids, attention_mask=attention_mask,
                           output_hidden_states=True)
        hs = out.hidden_states[-self.N_EXITS:]
        logits = torch.stack(
            [h_(self.dropout(p_(h))) for h, p_, h_ in
             zip(hs, self.poolers, self.heads)]).mean(0)
        loss = None
        if labels is not None:
            cw = torch.tensor(self.config.class_weights, dtype=torch.float,
                              device=logits.device)
            if self.config.loss_type == "hard":
                loss = nn.CrossEntropyLoss(weight=cw)(logits, labels.long())
            else:
                if labels.dim() == 1:
                    soft = torch.zeros(labels.shape[0], 2, device=logits.device)
                    soft.scatter_(1, labels.long().unsqueeze(1), 1.0)
                    labels = soft
                loss = SoftFocalLoss(weight=cw, gamma=2.0)(logits, labels.float())
        return SequenceClassifierOutput(loss=loss, logits=logits)


# ── Dual-segment interaction pooling (claim vs support, ESIM-style) ─────────

class DebertaDualPool(DebertaV2PreTrainedModel):
    """Mean-pool claim tokens (segment 0) and support tokens (segment 1)
    separately, classify from [c; s; c-s; c*s] — the head computes the
    claim<->support relation explicitly."""

    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        H = config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(4 * H, H), nn.GELU(),
            StableDropout(getattr(config, "cls_dropout", config.hidden_dropout_prob)),
            nn.Linear(H, 2))
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                token_type_ids=None, **kw):
        seq = self.deberta(input_ids, attention_mask=attention_mask)[0]
        am = attention_mask.unsqueeze(-1).float()
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        m0 = am * (token_type_ids == 0).unsqueeze(-1).float()
        m1 = am * (token_type_ids == 1).unsqueeze(-1).float()
        c = (seq * m0).sum(1) / m0.sum(1).clamp(min=1)
        s = (seq * m1).sum(1) / m1.sum(1).clamp(min=1)
        logits = self.head(torch.cat([c, s, c - s, c * s], -1))
        loss = None
        if labels is not None:
            cw = torch.tensor(self.config.class_weights, dtype=torch.float,
                              device=logits.device)
            if self.config.loss_type == "hard":
                loss = nn.CrossEntropyLoss(weight=cw)(logits, labels.long())
            else:
                if labels.dim() == 1:
                    soft = torch.zeros(labels.shape[0], 2, device=logits.device)
                    soft.scatter_(1, labels.long().unsqueeze(1), 1.0)
                    labels = soft
                loss = SoftFocalLoss(weight=cw, gamma=2.0)(logits, labels.float())
        return SequenceClassifierOutput(loss=loss, logits=logits)


# ── Direct soft-target regression ────────────────────────────────────────────

class DebertaReg(DebertaV2PreTrainedModel):
    """Scalar head regressing p_soft (MSE on sigmoid(score)); logits exposed
    as [-score, score] so downstream argmax/softmax@0.5 machinery still works
    (softmax(2z') recovers sigmoid ordering)."""

    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        self.pooler  = ContextPooler(config)
        self.dropout = StableDropout(getattr(config, "cls_dropout", config.hidden_dropout_prob))
        self.score   = nn.Linear(self.pooler.output_dim, 1)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kw):
        out = self.deberta(input_ids, attention_mask=attention_mask)
        z = self.score(self.dropout(self.pooler(out[0]))).squeeze(-1)
        logits = torch.stack([-z, z], -1)
        loss = None
        if labels is not None:
            p = labels[:, 1].float() if labels.dim() > 1 else labels.float()
            loss = nn.functional.mse_loss(torch.sigmoid(z.float()), p)
        return SequenceClassifierOutput(loss=loss, logits=logits)


# ── Last-4-layer CLS concat readout ──────────────────────────────────────────

class DebertaCLS4(DebertaV2PreTrainedModel):
    """Concat the first-token hidden state of the last 4 layers, project to
    hidden size (module named 'pooler' so SupConTrainer's hook applies),
    classify. Classic multi-depth readout."""

    N_LAYERS = 4

    class _Proj(nn.Module):
        def __init__(self, H):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(4 * H, H), nn.GELU())
            self.output_dim = H

        def forward(self, x):
            return self.net(x)

    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        H = config.hidden_size
        self.pooler = self._Proj(H)
        self.dropout = StableDropout(getattr(config, "cls_dropout", config.hidden_dropout_prob))
        self.classifier = nn.Linear(H, 2)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kw):
        out = self.deberta(input_ids, attention_mask=attention_mask,
                           output_hidden_states=True)
        cls4 = torch.cat([h[:, 0] for h in out.hidden_states[-self.N_LAYERS:]],
                         -1)
        pooled = self.dropout(self.pooler(cls4))
        logits = self.classifier(pooled)
        loss = None
        if labels is not None:
            cw = torch.tensor(self.config.class_weights, dtype=torch.float,
                              device=logits.device)
            if self.config.loss_type == "hard":
                loss = nn.CrossEntropyLoss(weight=cw)(logits, labels.long())
            else:
                if labels.dim() == 1:
                    soft = torch.zeros(labels.shape[0], 2, device=logits.device)
                    soft.scatter_(1, labels.long().unsqueeze(1), 1.0)
                    labels = soft
                loss = SoftFocalLoss(weight=cw, gamma=2.0)(logits, labels.float())
        return SequenceClassifierOutput(loss=loss, logits=logits)


# ── Beta-Binomial evidential head (models the 5-annotator vote count) ───────

class DebertaBetaBin(DebertaV2PreTrainedModel):
    """Predicts Beta(alpha, beta); loss = -log BetaBinomial(k; n=5, a, b)
    where k = round(p_soft * 5) — the actual annotator vote count.
    Eval logits [log(1-p), log p] with p = a/(a+b)."""

    N_ANN = 5

    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        self.pooler  = ContextPooler(config)
        self.dropout = StableDropout(getattr(config, "cls_dropout", config.hidden_dropout_prob))
        self.ab_head = nn.Linear(self.pooler.output_dim, 2)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kw):
        out = self.deberta(input_ids, attention_mask=attention_mask)
        ab = nn.functional.softplus(
            self.ab_head(self.dropout(self.pooler(out[0]))).float()) + 1e-3
        a, b = ab[:, 0], ab[:, 1]
        p = (a / (a + b)).clamp(1e-4, 1 - 1e-4)
        logits = torch.stack([torch.log1p(-p), torch.log(p)], -1)
        loss = None
        if labels is not None:
            pt = labels[:, 1].float() if labels.dim() > 1 else labels.float()
            k = (pt * self.N_ANN).round()
            n = torch.full_like(k, float(self.N_ANN))
            loss = -(torch.lgamma(n + 1) - torch.lgamma(k + 1)
                     - torch.lgamma(n - k + 1)
                     + torch.lgamma(k + a) + torch.lgamma(n - k + b)
                     - torch.lgamma(n + a + b)
                     + torch.lgamma(a + b) - torch.lgamma(a)
                     - torch.lgamma(b)).mean()
        return SequenceClassifierOutput(loss=loss, logits=logits)


# ── Self-counterfactual dual forward (full vs claim-only) ────────────────────

class DebertaSelfCF(DebertaV2PreTrainedModel):
    """Encodes the full tweet AND its claim-only version (input_ids2) with the
    shared encoder; classifies from [full; claim; full-claim]. The model
    represents its own support-ablation effect — the counterfactual signal
    without synthetic labels."""

    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        self.pooler  = ContextPooler(config)
        d = self.pooler.output_dim
        self.dropout = StableDropout(getattr(config, "cls_dropout", config.hidden_dropout_prob))
        self.classifier = nn.Sequential(
            nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 2))
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                input_ids2=None, attention_mask2=None, **kw):
        h_full = self.pooler(self.deberta(input_ids,
                                          attention_mask=attention_mask)[0])
        if input_ids2 is not None:
            h_cl = self.pooler(self.deberta(input_ids2,
                                            attention_mask=attention_mask2)[0])
        else:
            h_cl = h_full
        z = self.dropout(torch.cat([h_full, h_cl, h_full - h_cl], -1))
        logits = self.classifier(z)
        loss = None
        if labels is not None:
            cw = torch.tensor(self.config.class_weights, dtype=torch.float,
                              device=logits.device)
            if self.config.loss_type == "hard":
                loss = nn.CrossEntropyLoss(weight=cw)(logits, labels.long())
            else:
                if labels.dim() == 1:
                    soft = torch.zeros(labels.shape[0], 2, device=logits.device)
                    soft.scatter_(1, labels.long().unsqueeze(1), 1.0)
                    labels = soft
                loss = SoftFocalLoss(weight=cw, gamma=2.0)(logits, labels.float())
        return SequenceClassifierOutput(loss=loss, logits=logits)


# ── CORAL ordinal head over the 6 p_soft levels ──────────────────────────────

class DebertaOrdinal(DebertaV2PreTrainedModel):
    """CORAL: shared scalar + 5 ordered thresholds; targets y_k = (level > k)
    for level = round(p_soft*5) in 0..5. p_hat = mean sigmoid over thresholds."""

    K = 5

    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        self.pooler  = ContextPooler(config)
        self.dropout = StableDropout(getattr(config, "cls_dropout", config.hidden_dropout_prob))
        self.score   = nn.Linear(self.pooler.output_dim, 1)
        self.thresh  = nn.Parameter(torch.linspace(-1.0, 1.0, self.K))
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kw):
        out = self.deberta(input_ids, attention_mask=attention_mask)
        z = self.score(self.dropout(self.pooler(out[0]))).float()   # [B,1]
        lg = z - self.thresh.unsqueeze(0)                           # [B,K]
        p = torch.sigmoid(lg).mean(-1).clamp(1e-4, 1 - 1e-4)
        logits = torch.stack([torch.log1p(-p), torch.log(p)], -1)
        loss = None
        if labels is not None:
            pt = labels[:, 1].float() if labels.dim() > 1 else labels.float()
            level = (pt * self.K).round().unsqueeze(1)              # [B,1]
            targ = (level > torch.arange(self.K, device=z.device)
                    .unsqueeze(0)).float()
            loss = nn.functional.binary_cross_entropy_with_logits(lg, targ)
        return SequenceClassifierOutput(loss=loss, logits=logits)


# ── Strategy S1: SWA (plateau weight averaging) ──────────────────────────────

class SWACallback(TrainerCallback):
    """Running average of the weights snapshotted at each epoch-end eval,
    skipping the first `skip` epochs (average the plateau, not the ramp)."""

    def __init__(self, skip=3):
        self.skip = skip; self.n = 0; self.avg = None; self.seen = 0

    def on_evaluate(self, args, state, control, model=None, **kw):
        self.seen += 1
        if self.seen <= self.skip:
            return
        with torch.no_grad():
            sd = {k: v.detach().float() for k, v in model.state_dict().items()
                  if v.dtype.is_floating_point}
            if self.avg is None:
                self.avg = {k: v.clone() for k, v in sd.items()}; self.n = 1
            else:
                self.n += 1
                for k in self.avg:
                    self.avg[k].add_((sd[k] - self.avg[k]) / self.n)

    def apply(self, model):
        if self.avg is None:
            return False
        sd = model.state_dict()
        for k, a in self.avg.items():
            sd[k].copy_(a.to(sd[k].dtype))
        return True


# ── Soft-F1 surrogate loss trainer ───────────────────────────────────────────

class SoftF1Trainer(LLRDTrainer):
    """loss = 1 - mean over classes of differentiable F1 computed from
    predicted probabilities against (soft) targets."""

    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs["labels"]
        out = model(**inputs)
        p = torch.softmax(out.logits.float(), -1)
        y = labels.float() if labels.dim() > 1 else \
            nn.functional.one_hot(labels.long(), 2).float()
        tp = (p * y).sum(0)
        fp = (p * (1 - y)).sum(0)
        fn = ((1 - p) * y).sum(0)
        f1 = (2 * tp) / (2 * tp + fp + fn + 1e-8)
        loss = 1.0 - f1.mean()
        return (loss, out) if return_outputs else loss


# ── EDU-shuffle self-supervised auxiliary ────────────────────────────────────

class DebertaShuffleAux(DebertaV2PreTrainedModel):
    """Canon classifier + coherence head: given the original tweet AND an
    EDU-shuffled version (input_ids2), an aux head must tell them apart.
    Discourse coherence as a label-free RST-grounded training signal."""

    AUX_W = 0.3

    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        self.pooler  = ContextPooler(config)
        d = self.pooler.output_dim
        self.dropout = StableDropout(getattr(config, "cls_dropout", config.hidden_dropout_prob))
        self.classifier = nn.Linear(d, 2)
        self.coh_head   = nn.Linear(d, 1)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                input_ids2=None, attention_mask2=None, **kw):
        pooled = self.pooler(self.deberta(input_ids,
                                          attention_mask=attention_mask)[0])
        logits = self.classifier(self.dropout(pooled))
        loss = None
        if labels is not None:
            cw = torch.tensor(self.config.class_weights, dtype=torch.float,
                              device=logits.device)
            if labels.dim() == 1:
                soft = torch.zeros(labels.shape[0], 2, device=logits.device)
                soft.scatter_(1, labels.long().unsqueeze(1), 1.0)
                labels = soft
            loss = SoftFocalLoss(weight=cw, gamma=2.0)(logits, labels.float())
            if input_ids2 is not None and self.training:
                pooled_sh = self.pooler(self.deberta(
                    input_ids2, attention_mask=attention_mask2)[0])
                z = torch.cat([self.coh_head(pooled).squeeze(-1),
                               self.coh_head(pooled_sh).squeeze(-1)])
                t = torch.cat([torch.ones(pooled.size(0)),
                               torch.zeros(pooled_sh.size(0))]).to(z.device)
                loss = loss + self.AUX_W * \
                    nn.functional.binary_cross_entropy_with_logits(z, t)
        return SequenceClassifierOutput(loss=loss, logits=logits)


# ── Trope-prediction auxiliary head ──────────────────────────────────────────

class DebertaTropeAux(DebertaV2PreTrainedModel):
    """Textonly classifier + trope-prediction aux head: the 9-dim gold trope
    vector arrives through the extra_features pathway but is used as an
    auxiliary BCE TARGET (multi-task), never as an input feature. Aux loss
    train-time only, so eval_loss (early stopping) stays main-task-comparable."""

    AUX_W = 0.2

    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        self.pooler  = ContextPooler(config)
        d = self.pooler.output_dim
        self.dropout = StableDropout(getattr(config, "cls_dropout", config.hidden_dropout_prob))
        self.classifier = nn.Linear(d, 2)
        self.trope_head = nn.Linear(d, config.extra_feature_size)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                extra_features=None, **kw):
        pooled = self.pooler(self.deberta(input_ids,
                                          attention_mask=attention_mask)[0])
        logits = self.classifier(self.dropout(pooled))
        loss = None
        if labels is not None:
            cw = torch.tensor(self.config.class_weights, dtype=torch.float,
                              device=logits.device)
            if labels.dim() == 1:
                soft = torch.zeros(labels.shape[0], 2, device=logits.device)
                soft.scatter_(1, labels.long().unsqueeze(1), 1.0)
                labels = soft
            loss = SoftFocalLoss(weight=cw, gamma=2.0)(logits, labels.float())
            if extra_features is not None and self.training:
                loss = loss + self.AUX_W * \
                    nn.functional.binary_cross_entropy_with_logits(
                        self.trope_head(pooled), extra_features.float())
        return SequenceClassifierOutput(loss=loss, logits=logits)


# ── Strategy S2: R-Drop consistency ──────────────────────────────────────────

class RDropTrainer(LLRDTrainer):
    """Two dropout forwards per batch; canon loss on both + symmetric KL
    between their predictive distributions."""

    def __init__(self, rdrop_w=1.0, **kwargs):
        self.rdrop_w = rdrop_w
        super().__init__(**kwargs)

    def compute_loss(self, model, inputs, return_outputs=False):
        out1 = model(**inputs)
        out2 = model(**inputs)
        lp1 = torch.log_softmax(out1.logits.float(), -1)
        lp2 = torch.log_softmax(out2.logits.float(), -1)
        kl = 0.5 * (
            nn.functional.kl_div(lp1, lp2.exp(), reduction="batchmean") +
            nn.functional.kl_div(lp2, lp1.exp(), reduction="batchmean"))
        loss = 0.5 * (out1.loss + out2.loss) + self.rdrop_w * kl
        return (loss, out1) if return_outputs else loss


# ── Strategy S3: supervised-contrastive representation shaping ───────────────

class SupConTrainer(LLRDTrainer):
    """Canon loss + auxiliary supervised contrastive loss on the pooled
    representation (hard-label positives, temperature temp)."""

    def __init__(self, supcon_w=0.1, temp=0.1, soft_pairs=False,
                 supcon_fused=False, supcon_proj=False, supcon_pre=0,
                 **kwargs):
        self.supcon_w = supcon_w; self.temp = temp; self.soft_pairs = soft_pairs
        self.supcon_fused = supcon_fused
        self.supcon_pre = supcon_pre   # >0: contrastive-only for E epochs
        super().__init__(**kwargs)
        if supcon_proj and not hasattr(self.model, "supcon_proj_head"):
            d = self.model.pooler.output_dim
            # attached BEFORE create_optimizer -> its params are trained
            self.model.add_module("supcon_proj_head", nn.Sequential(
                nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 128)))
        self.supcon_proj = supcon_proj

    def compute_loss(self, model, inputs, return_outputs=False):
        cap = {}
        target = model.fusion_norm if self.supcon_fused and \
            hasattr(model, "fusion_norm") else model.pooler
        hook = target.register_forward_hook(
            lambda m, i, o: cap.__setitem__("z", o))
        out = model(**inputs)
        hook.remove()
        labels = inputs["labels"]
        rep = cap["z"]
        if self.supcon_proj:
            # fp16 activations under amp vs fp32 proj weights
            rep = model.supcon_proj_head(rep.float())
        z = nn.functional.normalize(rep.float(), dim=-1)
        sim = (z @ z.T) / self.temp
        B = z.size(0)
        eye = torch.eye(B, dtype=torch.bool, device=z.device)
        logdenom = torch.logsumexp(sim.masked_fill(eye, -1e9), dim=1)
        logp = sim - logdenom.unsqueeze(1)
        if self.soft_pairs and labels.dim() > 1:
            # positive weight = label agreement 1 - |p_i - p_j|, off-diagonal
            p = labels[:, 1].float()
            w = (1.0 - (p.unsqueeze(0) - p.unsqueeze(1)).abs()) \
                .masked_fill(eye, 0.0)
            per = -(w * logp).sum(1) / w.sum(1).clamp(min=1e-6)
            lsc = per.mean()
        else:
            hard = labels.argmax(-1) if labels.dim() > 1 else labels.long()
            pos = (hard.unsqueeze(0) == hard.unsqueeze(1)) & ~eye
            npos = pos.sum(1)
            per = -(logp * pos).sum(1) / npos.clamp(min=1)
            lsc = per[npos > 0].mean() if (npos > 0).any() \
                else sim.new_zeros(())
        if self.supcon_pre and self.state.epoch is not None \
                and self.state.epoch < self.supcon_pre:
            loss = lsc                      # stage 1: contrastive only
        elif self.supcon_pre:
            loss = out.loss                 # stage 2: pure CE
        else:
            loss = out.loss + self.supcon_w * lsc
        return (loss, out) if return_outputs else loss


# ── EMA of weights (evaluated in place of the raw weights) ──────────────────

class EMACallback(TrainerCallback):
    """Keeps an exponential moving average of all parameters; swaps the EMA
    weights in for every evaluation (and leaves them in when training ends,
    so InMemoryEarlyStopping snapshots/restores EMA weights throughout).
    Touches no gradients — pure trajectory smoothing."""

    def __init__(self, decay=0.999):
        self.decay = decay
        self.shadow = None
        self.backup = None

    def on_step_end(self, args, state, control, model=None, **kwargs):
        with torch.no_grad():
            if self.shadow is None:
                self.shadow = {k: v.detach().clone().float()
                               for k, v in model.state_dict().items()
                               if v.dtype.is_floating_point}
                return
            d = min(self.decay, (state.global_step + 1) / (state.global_step + 10))
            for k, v in model.state_dict().items():
                if k in self.shadow:
                    self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1 - d)

    def _swap_in(self, model):
        self.backup = {k: v.detach().clone()
                       for k, v in model.state_dict().items()
                       if k in self.shadow}
        sd = model.state_dict()
        for k, s in self.shadow.items():
            sd[k].copy_(s.to(sd[k].dtype))

    def _swap_out(self, model):
        sd = model.state_dict()
        for k, b in self.backup.items():
            sd[k].copy_(b)
        self.backup = None

    def on_evaluate(self, args, state, control, model=None, **kwargs):
        # runs AFTER eval — too late; swapping handled in on_prediction_step
        pass

    def on_prediction_step(self, args, state, control, **kwargs):
        pass


class EMAEvalTrainer(LLRDTrainer):
    """LLRDTrainer that evaluates/predicts with EMA weights (swap-in around
    each evaluate/predict call). The EMA state lives in the attached
    EMACallback instance."""

    def __init__(self, ema_callback=None, **kwargs):
        self.ema_callback = ema_callback
        super().__init__(**kwargs)

    def evaluate(self, *a, **kw):
        cb = self.ema_callback
        if cb is not None and cb.shadow is not None:
            cb._swap_in(self.model)
            try:
                return super().evaluate(*a, **kw)
            finally:
                cb._swap_out(self.model)
        return super().evaluate(*a, **kw)

    def predict(self, *a, **kw):
        cb = self.ema_callback
        if cb is not None and cb.shadow is not None:
            cb._swap_in(self.model)
            try:
                return super().predict(*a, **kw)
            finally:
                cb._swap_out(self.model)
        return super().predict(*a, **kw)


# ── Early stopping (verbatim) ────────────────────────────────────────────────

class InMemoryEarlyStopping(TrainerCallback):
    def __init__(self, patience=PATIENCE, metric="eval_f1", greater_is_better=True):
        self.patience = patience; self.metric = metric
        self.greater_is_better = greater_is_better
        self.best_score = None; self.best_weights = None; self.wait = 0

    def on_evaluate(self, args, state, control, model, metrics, **kwargs):
        score = metrics.get(self.metric)
        if score is None: return
        improved = (self.best_score is None or
                    (self.greater_is_better and score > self.best_score) or
                    (not self.greater_is_better and score < self.best_score))
        if improved:
            self.best_score = score
            self.best_weights = copy.deepcopy(model.state_dict())
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                control.should_training_stop = True

    def restore_best(self, model):
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)


# ── Dataset / metrics / threshold ────────────────────────────────────────────

def make_dataset(texts, targets, tokenizer, extra=None, text_pairs=None,
                 max_len=MAX_LEN, include_token_type=False):
    """targets: [N] ints (hard) or [N,2] floats (soft). extra: [N,F] or None.
    text_pairs: optional second segment (e.g. linearized RST structure).
    include_token_type: keep segment ids (needed by dualpool)."""
    if text_pairs is not None:
        enc = tokenizer(list(texts), list(text_pairs), max_length=max_len,
                        padding="max_length", truncation=True, return_tensors="np")
    else:
        enc = tokenizer(list(texts), max_length=max_len,
                        padding="max_length", truncation=True, return_tensors="np")
    d = {
        "input_ids":      enc["input_ids"].tolist(),
        "attention_mask": enc["attention_mask"].tolist(),
        "labels":         np.asarray(targets).tolist(),
    }
    if include_token_type and "token_type_ids" in enc:
        d["token_type_ids"] = enc["token_type_ids"].tolist()
    if extra is not None:
        d["extra_features"] = np.asarray(extra, dtype=np.float32).tolist()
    ds = Dataset.from_dict(d)
    ds.set_format("torch")
    return ds


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    if labels.ndim > 1:
        labels = np.argmax(labels, axis=-1)
    return {"accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds, average="macro")}


def tune_threshold(logits, labels):
    probs = softmax(logits, axis=-1)[:, 1]
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.25, 0.76, 0.01):
        f1 = f1_score(labels, (probs >= t).astype(int), average="macro")
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1
