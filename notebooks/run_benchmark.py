"""Offline HBN benchmark runner — registry + CLI + notebook loader.

Three concerns in one file:

1. ``BENCHMARKS`` — the 15 training runs the notebook previously executed
   inline. One entry per ``evaluate_hbn`` call.
2. CLI (``python notebooks/run_benchmark.py --index N`` or ``--name NAME``) —
   trains one benchmark and persists everything under
   ``<out-root>/<name>/``: checkpoint, metrics.csv, parsed history.json,
   y_true.npy, y_pred.npy, summary.json, args.json, plus pre-rendered
   training_curves.png and classification/regression.png.
3. ``load_results(name)`` — returns the saved artefacts as a dict for the
   notebook to plot.

The training loop is lifted verbatim from the notebook's cell 3
``evaluate_hbn``; plots are lifted from the same cell but parametrised with
an optional ``save_path`` so the script can render headless.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Optional

# Headless — must run before pyplot import.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import h5py
import numpy as np
import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from sklearn.metrics import confusion_matrix, roc_curve
from torch.utils.data import DataLoader, Subset

# Make the repo importable when this file is run directly from notebooks/.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from speed.dataloader import (
    DownstreamDataset,
    SUBJECT_EXTRACTORS,
    list_targets,
    subject_wise_split,
)
from speed.metrics import classification_report

warnings.filterwarnings("ignore", "Can't initialize NVML")
warnings.filterwarnings("ignore", category=FutureWarning)

DEFAULT_MERGED_ROOT = Path("/scratch/agjma/HBN_SPEED_downstream_merged")
DEFAULT_OUT_ROOT = Path("/scratch/agjma/HBN_SPEED_benchmarks")
DEFAULT_MAX_EPOCHS = 50

# Per-epoch sampling caps. Each epoch a fresh random subset of the full train /
# val sets is drawn (via RandomSampler), so over many epochs the model still
# sees the full population — the caps only bound per-epoch wall time and give
# val metrics tight, comparable error bars across the 35 benchmarks.
TRAIN_CAP_DEEP = 50000   # ~1.5 min/epoch even on cbcl; >5 epochs covers full set
VAL_CAP        = 8000    # ~1000/class for 8-class targets — finer error bars


# =============================================================================
# Per-bucket metadata for notebook plotting (signal type + window length).
# Pure documentation: nothing in the training path reads these; they only
# group the cross-cutting summary plots so the user can spot redundancy
# across signal categories when curating a foundation-model probing suite.
# =============================================================================

SIGNAL_TYPE = {
    "ccd":          "erp",            # 3 s, time-locked CCD trial
    "cbcl":         "psychopathology",# 4 s rest, broadcast CBCL factors
    "movies":       "narrative",      # 30 s movie state
    "rest_ec_eo":   "oscillation",    # 2 s rest (Berger alpha)
    "seqlearning6": "erp",            # 1 s dot-onset
    "seqlearning8": "erp",            # 1 s dot-onset
    "surroundsupp": "erp",            # 2.4 s grating onset
    "symbolsearch": "erp",            # 2 s search trial
}

WINDOW_SEC = {
    "ccd": 3.0, "cbcl": 4.0, "movies": 30.0, "rest_ec_eo": 2.0,
    "seqlearning6": 1.0, "seqlearning8": 1.0,
    "surroundsupp": 2.4, "symbolsearch": 2.0,
}

# Targets broadcast from participants.tsv to every window — same value
# regardless of bucket. The target wins over the bucket default so e.g.
# `targets/age` on the ccd bucket is tagged "biometric", not "erp", and
# `targets/p_factor` on the movies bucket is "psychopathology", not "narrative".
BIOMETRIC_TARGETS = {"targets/age", "targets/sex", "targets/ehq_total"}
PSYCHOPATH_TARGETS = {"targets/attention", "targets/p_factor",
                      "targets/internalizing", "targets/externalizing"}


def benchmark_signal_type(b: dict) -> str:
    """Return the signal-type tag for a benchmark registry entry."""
    tk = b.get("target_key")
    if tk in BIOMETRIC_TARGETS:
        return "biometric"
    if tk in PSYCHOPATH_TARGETS:
        return "psychopathology"
    return SIGNAL_TYPE[b["path_rel"]]


# =============================================================================
# Registry — one entry per training run
# =============================================================================

BENCHMARKS: list[dict] = [
    # ---- ccd (3-class, 3 s window) ----
    {"name": "HBN-CCD-Feedback", "path_rel": "ccd", "n_classes": 3,
     "batch_size": 128,
     "class_names": ["incorrect", "correct", "non_target"]},
    {"name": "HBN-CCD-Correct", "path_rel": "ccd", "n_classes": 2,
     "target_key": "targets/ccd_correct", "label_filter": [0, 1],
     "balanced": True, "batch_size": 128,
     "class_names": ["incorrect", "correct"]},
    {"name": "HBN-CCD-RT", "path_rel": "ccd", "n_targets": 1,
     "target_key": "targets/ccd_rt", "batch_size": 128},
    {"name": "HBN-CCD-TargetSide", "path_rel": "ccd", "n_classes": 2,
     "target_key": "targets/ccd_target_side", "batch_size": 128,
     "class_names": ["left", "right"]},
    {"name": "HBN-CCD-ButtonSide", "path_rel": "ccd", "n_classes": 2,
     "target_key": "targets/ccd_button_side", "label_filter": [0, 1],
     "batch_size": 128, "class_names": ["left", "right"]},
    {"name": "HBN-CCD-Age", "path_rel": "ccd", "n_targets": 1,
     "target_key": "targets/age", "batch_size": 128},
    {"name": "HBN-CCD-Sex", "path_rel": "ccd", "n_classes": 2,
     "target_key": "targets/sex", "balanced": True, "batch_size": 128,
     "class_names": ["female", "male"]},

    # ---- cbcl (4-D regression, 4 s window) ----
    {"name": "HBN-CBCL-PFactor", "path_rel": "cbcl", "n_targets": 1,
     "target_key": "targets/p_factor", "batch_size": 64},
    {"name": "HBN-CBCL-Attention", "path_rel": "cbcl", "n_targets": 1,
     "target_key": "targets/attention", "batch_size": 64},
    {"name": "HBN-CBCL-Internalizing", "path_rel": "cbcl", "n_targets": 1,
     "target_key": "targets/internalizing", "batch_size": 64},
    {"name": "HBN-CBCL-Externalizing", "path_rel": "cbcl", "n_targets": 1,
     "target_key": "targets/externalizing", "batch_size": 64},
    {"name": "HBN-CBCL-Age", "path_rel": "cbcl", "n_targets": 1,
     "target_key": "targets/age", "batch_size": 64},
    {"name": "HBN-CBCL-Sex", "path_rel": "cbcl", "n_classes": 2,
     "target_key": "targets/sex", "balanced": True, "batch_size": 64,
     "class_names": ["female", "male"]},

    # ---- movies (4-class, 30 s window) ----
    {"name": "HBN-Movies-Identity", "path_rel": "movies", "n_classes": 4,
     "batch_size": 16,
     "class_names": ["DespicableMe", "FunwithFractals", "ThePresent",
                     "DiaryOfAWimpyKid"]},
    {"name": "HBN-Movies-Offset", "path_rel": "movies", "n_targets": 1,
     "target_key": "targets/movie_window_offset_sec", "batch_size": 16},
    {"name": "HBN-Movies-Age", "path_rel": "movies", "n_targets": 1,
     "target_key": "targets/age", "batch_size": 16},
    {"name": "HBN-Movies-Sex", "path_rel": "movies", "n_classes": 2,
     "target_key": "targets/sex", "balanced": True, "batch_size": 16,
     "class_names": ["female", "male"]},

    # ---- rest_ec_eo (2-class, 2 s window) ----
    {"name": "HBN-Rest-EC-EO", "path_rel": "rest_ec_eo", "n_classes": 2,
     "batch_size": 128, "class_names": ["closed", "open"]},
    # HBN-Rest-DotOnOff removed — `targets/rest_dot_on_off` is a placeholder
    # (always −1) because rest_ec_eo windows are instruction-locked, not
    # dot-locked. See speed/downstream_targets.py:hbn_rest_ec_eo_targets.
    {"name": "HBN-Rest-Age", "path_rel": "rest_ec_eo", "n_targets": 1,
     "target_key": "targets/age", "batch_size": 128},
    {"name": "HBN-Rest-Sex", "path_rel": "rest_ec_eo", "n_classes": 2,
     "target_key": "targets/sex", "balanced": True, "batch_size": 128,
     "class_names": ["female", "male"]},

    # ---- seqlearning6 (6-class, 1 s window) ----
    {"name": "HBN-SeqLearn6-Position", "path_rel": "seqlearning6",
     "n_classes": 6, "batch_size": 128,
     "class_names": ["dot_1", "dot_2", "dot_3", "dot_4", "dot_5", "dot_6"]},
    # n_classes=6 leaves an unused output slot for the (non-existent) class 0;
    # the data labels are 1-indexed (block IDs 1..5).
    {"name": "HBN-SeqLearn6-Block", "path_rel": "seqlearning6",
     "n_classes": 6, "target_key": "targets/seq_learning_block",
     "label_filter": [1, 2, 3, 4, 5], "batch_size": 128,
     "class_names": ["—", "block_1", "block_2", "block_3", "block_4", "block_5"]},
    {"name": "HBN-SeqLearn6-Hamming", "path_rel": "seqlearning6",
     "n_targets": 1, "target_key": "targets/seq_sequence_hamming_acc",
     "batch_size": 128},

    # ---- seqlearning8 (8-class, 1 s window) ----
    {"name": "HBN-SeqLearn8-Position", "path_rel": "seqlearning8",
     "n_classes": 8, "batch_size": 128,
     "class_names": ["dot_1", "dot_2", "dot_3", "dot_4", "dot_5", "dot_6",
                     "dot_7", "dot_8"]},
    # n_classes=6 leaves an unused output slot for class 0; data is 1-indexed.
    {"name": "HBN-SeqLearn8-Block", "path_rel": "seqlearning8",
     "n_classes": 6, "target_key": "targets/seq_learning_block",
     "label_filter": [1, 2, 3, 4, 5], "batch_size": 128,
     "class_names": ["—", "block_1", "block_2", "block_3", "block_4", "block_5"]},
    {"name": "HBN-SeqLearn8-Hamming", "path_rel": "seqlearning8",
     "n_targets": 1, "target_key": "targets/seq_sequence_hamming_acc",
     "batch_size": 128},

    # ---- surroundsupp (3-class, 2.4 s window) ----
    {"name": "HBN-SurroundSupp-Cond", "path_rel": "surroundsupp",
     "n_classes": 3, "batch_size": 128,
     "class_names": ["cond_1", "cond_2", "cond_3"]},
    {"name": "HBN-SurroundSupp-FGContrast", "path_rel": "surroundsupp",
     "n_classes": 4, "target_key": "targets/surr_fg_contrast_class",
     "batch_size": 128, "class_names": ["0.0", "0.3", "0.6", "1.0"]},
    {"name": "HBN-SurroundSupp-Background", "path_rel": "surroundsupp",
     "n_classes": 2, "target_key": "targets/surr_background",
     "balanced": True, "batch_size": 128,
     "class_names": ["no_bg", "with_bg"]},
    {"name": "HBN-SurroundSupp-Age", "path_rel": "surroundsupp",
     "n_targets": 1, "target_key": "targets/age", "batch_size": 128},

    # ---- symbolsearch (2-class, 2 s window) ----
    {"name": "HBN-SymbolSearch-Correct", "path_rel": "symbolsearch",
     "n_classes": 2, "balanced": True, "batch_size": 128,
     "class_names": ["incorrect", "correct"]},
    {"name": "HBN-SymbolSearch-TargetPresent", "path_rel": "symbolsearch",
     "n_classes": 2, "target_key": "targets/sym_target_present",
     "batch_size": 128, "class_names": ["absent", "present"]},
    {"name": "HBN-SymbolSearch-UserAnswer", "path_rel": "symbolsearch",
     "n_classes": 2, "target_key": "targets/sym_user_answer",
     "batch_size": 128, "class_names": ["no", "yes"]},
    {"name": "HBN-SymbolSearch-Age", "path_rel": "symbolsearch",
     "n_targets": 1, "target_key": "targets/age", "batch_size": 128},
]


# =============================================================================
# Broadcast-target sweep — one entry per (bucket × subject-level target).
# Subject-level targets exist on every bucket; filling out the 8 × 7 grid lets
# us probe every (window-context, attribute) pairing under one architecture.
# Hand-written entries above (e.g. HBN-CCD-Age) are kept verbatim and skipped
# here so existing trained dirs / SLURM indices stay stable.
# =============================================================================

_BROADCAST = [
    ("age",            {"n_targets": 1}),
    ("sex",            {"n_classes": 2, "balanced": True,
                        "class_names": ["female", "male"]}),
    ("attention",      {"n_targets": 1}),
    ("p_factor",       {"n_targets": 1}),
    ("internalizing",  {"n_targets": 1}),
    ("externalizing",  {"n_targets": 1}),
    ("ehq_total",      {"n_targets": 1}),
]
_BUCKET_SHORT = {
    "ccd": "CCD", "cbcl": "CBCL", "movies": "Movies",
    "rest_ec_eo": "Rest", "seqlearning6": "SeqLearn6",
    "seqlearning8": "SeqLearn8", "surroundsupp": "SurroundSupp",
    "symbolsearch": "SymbolSearch",
}
_TARGET_SHORT = {
    "age": "Age", "sex": "Sex", "attention": "Attention",
    "p_factor": "PFactor", "internalizing": "Internalizing",
    "externalizing": "Externalizing", "ehq_total": "EHQ",
}
# Per-bucket batch size matches the hand-written sections above.
_BUCKET_BATCH = {"ccd": 128, "cbcl": 64, "movies": 16, "rest_ec_eo": 128,
                 "seqlearning6": 128, "seqlearning8": 128,
                 "surroundsupp": 128, "symbolsearch": 128}

_existing_names = {b["name"] for b in BENCHMARKS}
for _bucket in ["ccd", "cbcl", "movies", "rest_ec_eo",
                "seqlearning6", "seqlearning8", "surroundsupp", "symbolsearch"]:
    for _target, _spec in _BROADCAST:
        _name = f"HBN-{_BUCKET_SHORT[_bucket]}-{_TARGET_SHORT[_target]}"
        if _name in _existing_names:
            continue
        BENCHMARKS.append({
            "name": _name, "path_rel": _bucket,
            "target_key": f"targets/{_target}",
            "batch_size": _BUCKET_BATCH[_bucket],
            **_spec,
        })


def _find_benchmark(index: Optional[int], name: Optional[str]) -> dict:
    if (index is None) == (name is None):
        raise ValueError("Pass exactly one of --index or --name")
    if index is not None:
        if index < 0 or index >= len(BENCHMARKS):
            raise ValueError(f"--index {index} out of range [0, {len(BENCHMARKS) - 1}]")
        return BENCHMARKS[index]
    for b in BENCHMARKS:
        if b["name"] == name:
            return b
    names = ", ".join(b["name"] for b in BENCHMARKS)
    raise ValueError(f"No benchmark named {name!r}. Available: {names}")


# =============================================================================
# Model (lifted from notebook cell 2)
# =============================================================================

def z_normalize(x):
    return (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-8)


class SimpleEEG(pl.LightningModule):
    def __init__(self, n_channels, n_outputs, task="classification", n_samples=400,
                 class_weights=None, label_smoothing=0.1):
        super().__init__()
        self.save_hyperparameters()
        self.task = task
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, 16, 25, padding=12), nn.BatchNorm1d(16), nn.ELU(),
            nn.Conv1d(16, 32, 1), nn.BatchNorm1d(32), nn.ELU(),
            nn.AvgPool1d(4),
            nn.Conv1d(32, 32, 15, padding=7, groups=32),
            nn.Conv1d(32, 64, 1), nn.BatchNorm1d(64), nn.ELU(),
            nn.AvgPool1d(4),
            nn.Dropout(0.4),
            nn.Flatten(),
        )
        out_t = n_samples // 16
        self.head = nn.Linear(64 * out_t, n_outputs)
        if task == "classification":
            w = torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None
            self.loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=label_smoothing)
        else:
            self.loss_fn = nn.MSELoss()
        self._val_logits: list = []
        self._val_targets: list = []

    def forward(self, x):
        return self.head(self.net(x))

    def _step(self, batch, prefix):
        x, y = batch
        logits = self(x)
        if self.task == "regression" and logits.shape[-1] == 1 and y.dim() == 1:
            logits = logits.squeeze(-1)
        loss = self.loss_fn(logits, y)
        self.log(f"{prefix}_loss", loss, on_epoch=True, on_step=False, prog_bar=True)
        if self.task == "classification":
            acc = (logits.argmax(1) == y).float().mean()
            self.log(f"{prefix}_acc", acc, on_epoch=True, on_step=False, prog_bar=True)
            if prefix == "val":
                self._val_logits.append(logits.detach().cpu())
                self._val_targets.append(y.detach().cpu())
        return loss

    def training_step(self, batch, _):
        return self._step(batch, "train")

    def validation_step(self, batch, _):
        self._step(batch, "val")

    def on_validation_epoch_end(self):
        if self.task == "classification" and self._val_logits:
            yl = torch.cat(self._val_logits).numpy()
            yt = torch.cat(self._val_targets).numpy()
            yp = yl.argmax(1)
            probs = torch.softmax(torch.from_numpy(yl), dim=1).numpy()
            y_score = probs[:, 1] if yl.shape[1] == 2 else probs
            rpt = classification_report(yt, yp, y_score=y_score)
            self.log("val_bal_acc", rpt["balanced_accuracy"], prog_bar=True)
            self.log("val_auroc", rpt.get("auroc", float("nan")), prog_bar=True)
        self._val_logits.clear()
        self._val_targets.clear()

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=0.5)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "monitor": "val_loss"}}


# =============================================================================
# Dataset helpers (lifted from notebook cell 3)
# =============================================================================

def _read_all_labels(ds, source_key=None):
    if source_key is None:
        source_key = getattr(ds, "target_key", "labels")
    labels = np.empty(len(ds), dtype=np.float32)
    cache = {}
    for i, (fi, li) in enumerate(ds.index):
        if fi not in cache:
            with h5py.File(ds.paths[fi], "r") as f:
                src = source_key if source_key in f else ("labels" if "labels" in f else None)
                if src is None:
                    cache[fi] = np.full(f["data"].shape[0], -1, dtype=np.float32)
                else:
                    cache[fi] = f[src][:]
        labels[i] = cache[fi][li]
    return labels


def _subset_indices(sub):
    if isinstance(sub, Subset) and isinstance(sub.dataset, Subset):
        parent = sub.dataset
        return [parent.indices[i] for i in sub.indices]
    if isinstance(sub, Subset):
        return list(sub.indices)
    return list(range(len(sub)))


def _read_csv_metrics(path):
    history: dict = {}
    if not os.path.exists(path):
        return history
    with open(path) as f:
        for row in csv.DictReader(f):
            ep = row.get("epoch", "")
            if ep == "":
                continue
            ep = int(ep)
            for k, v in row.items():
                if k in ("epoch", "step") or v == "":
                    continue
                history.setdefault(k, []).append((ep, float(v)))
    return history


# =============================================================================
# Plot helpers — lifted + parametrised with save_path for headless render.
# =============================================================================

def plot_training_curves(history, name, save_path=None):
    def series(key):
        if key not in history:
            return [], []
        by_epoch = {}
        for ep, v in history[key]:
            by_epoch[ep] = v
        eps = sorted(by_epoch)
        return eps, [by_epoch[e] for e in eps]

    has_cls = "val_bal_acc" in history or "val_auroc" in history
    n_panels = 2 if has_cls else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(9 if has_cls else 4.5, 4), squeeze=False)

    ax_loss = axes[0, 0]
    for key, lbl in [("train_loss", "train"), ("val_loss", "val")]:
        e, v = series(key)
        if e:
            ax_loss.plot(e, v, lw=1.5, marker="o", ms=3, label=lbl)
    ax_loss.set(xlabel="Epoch", ylabel="Loss", title="Loss")
    ax_loss.legend(frameon=False)
    ax_loss.spines[["top", "right"]].set_visible(False)

    if has_cls:
        ax_met = axes[0, 1]
        for key, lbl in [("val_bal_acc", "val_bal_acc"), ("val_auroc", "val_auroc")]:
            e, v = series(key)
            if e:
                ax_met.plot(e, v, lw=1.5, marker="o", ms=3, label=lbl)
        ax_met.axhline(0.5, color="k", linestyle="--", lw=1, alpha=0.4, label="chance")
        ax_met.set(xlabel="Epoch", ylabel="Score", ylim=(0.3, 1.0),
                   title="Val class-balanced metrics")
        ax_met.legend(frameon=False, loc="lower right")
        ax_met.spines[["top", "right"]].set_visible(False)

    fig.suptitle(name, y=1.02)
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close(fig)


def plot_regression(y_true, y_pred, name, save_path=None):
    r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.scatter(y_true, y_pred, s=10, alpha=0.25, edgecolor="none")
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=0.5)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal",
           xlabel="Observed", ylabel="Predicted",
           title=f"{name}   R² = {r2:.3f}")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
    return {"r2": float(r2)}


def plot_classification(y_true, y_logits, name, class_names=None, save_path=None):
    y_pred = y_logits.argmax(1)
    probs = torch.softmax(torch.from_numpy(y_logits), dim=1).numpy()
    n_cls = y_logits.shape[1]
    class_names = class_names or [str(i) for i in range(n_cls)]

    y_score = probs[:, 1] if n_cls == 2 else probs
    rpt = classification_report(y_true, y_pred, label_names=class_names, y_score=y_score)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    # Force labels=range(n_cls) so cm shape matches the model's output dim,
    # even when y_true / y_pred don't cover every class (e.g. label_filter
    # drops a class, or the model never predicts a particular class).
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_cls)))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    axes[0].imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(n_cls):
        for j in range(n_cls):
            axes[0].text(j, i, f"{cm_norm[i,j]:.2f}\n({cm[i,j]})",
                         ha="center", va="center",
                         color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=9)
    axes[0].set(xticks=range(n_cls), yticks=range(n_cls),
                xticklabels=class_names, yticklabels=class_names,
                xlabel="Predicted", ylabel="True",
                title="Confusion matrix (row-normalized)")

    if n_cls == 2:
        fpr, tpr, _ = roc_curve(y_true, probs[:, 1])
        axes[1].plot(fpr, tpr, lw=1.5, label=f"AUROC = {rpt['auroc']:.3f}")
        axes[1].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
        axes[1].set(xlim=(0, 1), ylim=(0, 1), aspect="equal",
                    xlabel="False positive rate", ylabel="True positive rate",
                    title="ROC")
        axes[1].legend(loc="lower right", frameon=False)
    else:
        axes[1].text(0.5, 0.5, "(multi-class ROC\nnot plotted)", ha="center", va="center")
        axes[1].set_axis_off()

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(name, y=1.02)
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
    return rpt


# =============================================================================
# Training — lifted from evaluate_hbn, extended with artefact persistence
# =============================================================================

def train_benchmark(cfg: dict, merged_root: Path, out_dir: Path,
                    max_epochs: int = DEFAULT_MAX_EPOCHS) -> dict:
    """Train one benchmark and save every artefact to ``out_dir``.

    Returns the summary dict (also written to ``summary.json``).
    """
    name = cfg["name"]
    path = str(merged_root / cfg["path_rel"])
    n_classes = cfg.get("n_classes")
    n_targets = cfg.get("n_targets")
    target_key = cfg.get("target_key")
    label_filter = cfg.get("label_filter")
    balanced = cfg.get("balanced", False)
    batch_size = cfg.get("batch_size", 64)
    class_names = cfg.get("class_names")

    task = "regression" if n_targets else "classification"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---- dataset ----------------------------------------------------------
    ds_kwargs = dict(transform=z_normalize)
    if target_key is not None:
        ds_kwargs["target_key"] = target_key
    if label_filter is not None:
        ds_kwargs["label_filter"] = label_filter
    # Broadcast subject-level targets (CBCL factors, EHQ) are NaN for the few
    # subjects without that questionnaire. NaN targets crash the regression
    # loop (NaN loss → NaN gradients → all-NaN model), so always drop them
    # for regression. Classification targets use sentinel values handled by
    # label_filter, so we only enable the NaN drop on the regression path.
    if task == "regression":
        ds_kwargs["drop_nan_targets"] = True
    ds = DownstreamDataset(path, **ds_kwargs)
    if len(ds) == 0:
        raise RuntimeError(
            f"{name}: dataset is empty after applying label_filter={label_filter} "
            f"to target_key={target_key!r}. The target column likely contains only "
            f"sentinel values — check the target generator for placeholder paths."
        )
    x, _ = ds[0]
    n_ch, n_t = x.shape
    print(f"  Total samples: {len(ds):,} | Shape: ({n_ch}, {n_t}) | "
          f"target_key={getattr(ds, 'target_key', 'labels')}"
          + (f" | label_filter={label_filter}" if label_filter else ""))

    if task == "classification":
        cls_counts_all = ds.get_label_counts()
        desc = ds.label_descriptions or [str(k) for k in sorted(cls_counts_all.keys())]
        for i, d in enumerate(desc):
            print(f"    {d}: {cls_counts_all.get(i, 0):,}")

    train_ds, val_ds, _ = subject_wise_split(
        ds, train_ratio=0.8, val_ratio=0.2, test_ratio=0.0,
        subject_extractor=SUBJECT_EXTRACTORS["hbn"],
    )
    train_per_epoch = min(len(train_ds), TRAIN_CAP_DEEP)
    val_per_epoch = min(len(val_ds), VAL_CAP)
    print(f"  Subject-wise split: train={len(train_ds):,}  val={len(val_ds):,}  "
          f"(per-epoch random subset: train={train_per_epoch:,}  val={val_per_epoch:,})")

    all_labels = _read_all_labels(ds)
    train_idx = _subset_indices(train_ds)
    val_idx = _subset_indices(val_ds)

    if task == "regression":
        train_y = all_labels[train_idx]
        val_y = all_labels[val_idx]
        base_mse = float(np.mean((val_y - train_y.mean()) ** 2))
        base_r2 = 1.0 - base_mse / float(np.var(val_y))
        print(f"  Baseline (predict train mean): val_mse={base_mse:.4f}  R²={base_r2:+.4f}")

    class_weights = None
    if task == "classification" and balanced:
        train_lbl = all_labels[train_idx].astype(int)
        valid = train_lbl >= 0
        if not valid.all():
            print(f"  Dropping {(~valid).sum()} train windows with sentinel label (-1)")
            train_lbl = train_lbl[valid]
        cls_counts = np.bincount(train_lbl)
        class_weights = cls_counts.sum() / (len(cls_counts) * np.maximum(cls_counts, 1))
        val_lbl = all_labels[val_idx].astype(int)
        val_counts = np.bincount(val_lbl[val_lbl >= 0], minlength=len(cls_counts))
        print(f"  Train class counts={cls_counts.tolist()}, CE weights={class_weights.round(3).tolist()}")
        print(f"  Val   class counts={val_counts.tolist()}  "
              f"(majority baseline acc={val_counts.max()/val_counts.sum():.3f}, bal_acc=0.500)")

    pin = torch.cuda.is_available()
    # RandomSampler(replacement=False, num_samples=N) draws a fresh permutation
    # of N indices each time DataLoader iterates the sampler — i.e. each epoch.
    # When the dataset is smaller than the cap we use plain shuffle for the
    # train loader and no sampler for the val loader (one full pass per epoch).
    if len(train_ds) > TRAIN_CAP_DEEP:
        train_sampler = torch.utils.data.RandomSampler(
            train_ds, replacement=False, num_samples=TRAIN_CAP_DEEP)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=train_sampler,
            num_workers=4, pin_memory=pin, persistent_workers=True,
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=4,
            pin_memory=pin, persistent_workers=True,
        )

    if len(val_ds) > VAL_CAP:
        val_sampler = torch.utils.data.RandomSampler(
            val_ds, replacement=False, num_samples=VAL_CAP)
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, sampler=val_sampler, num_workers=4,
            pin_memory=pin, persistent_workers=True,
        )
    else:
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, num_workers=4,
            pin_memory=pin, persistent_workers=True,
        )

    n_out = n_targets if n_targets else n_classes
    model = SimpleEEG(
        n_ch, n_out, task, n_samples=n_t,
        class_weights=class_weights.tolist() if class_weights is not None else None,
    )

    if task == "classification":
        monitor, mode, patience = "val_bal_acc", "max", 20
    else:
        monitor, mode, patience = "val_loss", "min", 15

    # All artefacts live under out_dir. Lightning adds a "version_0/" subdir
    # below it; we read metrics.csv from there after fit().
    ckpt_dir = out_dir / "checkpoints"
    log_dir = out_dir / "lightning_logs"
    ckpt_cb = ModelCheckpoint(
        dirpath=ckpt_dir, monitor=monitor, mode=mode,
        save_top_k=1, filename="best",
    )
    csv_logger = CSVLogger(save_dir=str(log_dir))
    trainer = pl.Trainer(
        max_epochs=max_epochs, accelerator="auto", devices=1,
        precision="16-mixed" if torch.cuda.is_available() else 32,
        gradient_clip_val=1.0,
        callbacks=[
            EarlyStopping(monitor=monitor, patience=patience, mode=mode, verbose=False),
            ckpt_cb,
        ],
        enable_model_summary=False, enable_progress_bar=True, logger=csv_logger,
    )
    pl.seed_everything(42, workers=True)
    trainer.fit(model, train_loader, val_loader)

    best_path = ckpt_cb.best_model_path
    if best_path:
        device = model.device
        model = SimpleEEG.load_from_checkpoint(best_path).to(device)
        print(f"  Loaded best checkpoint: {os.path.basename(best_path)}  "
              f"({monitor}={ckpt_cb.best_model_score:.4f})")

    m = trainer.callback_metrics
    stopped = trainer.current_epoch + 1

    # Parse CSVLogger history and copy metrics.csv into the out_dir root.
    metrics_src = Path(csv_logger.log_dir) / "metrics.csv"
    history = _read_csv_metrics(str(metrics_src))
    if metrics_src.exists():
        (out_dir / "metrics.csv").write_bytes(metrics_src.read_bytes())

    # Collect val predictions.
    model.eval()
    yt, yp = [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            out = model(xb.to(model.device))
            if task == "regression" and out.shape[-1] == 1:
                out = out.squeeze(-1)
            yt.append(yb.numpy())
            yp.append(out.cpu().numpy())
    y_true = np.concatenate(yt)
    y_pred = np.concatenate(yp)

    # Save plots + numerical artefacts.
    np.save(out_dir / "y_true.npy", y_true)
    np.save(out_dir / "y_pred.npy", y_pred)
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    plot_training_curves(history, name, save_path=str(out_dir / "training_curves.png"))

    metrics_out: dict = {}
    if task == "classification":
        rpt = plot_classification(
            y_true, y_pred, name, class_names=class_names,
            save_path=str(out_dir / "classification.png"),
        )
        metrics_out = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                       for k, v in rpt.items()
                       if isinstance(v, (int, float, np.floating))}
        print(f"\n  {name}: bal_acc={metrics_out.get('balanced_accuracy', 0):.3f} "
              f"auroc={metrics_out.get('auroc', 0):.3f} "
              f"acc={metrics_out.get('accuracy', 0):.3f} (epoch {stopped})")
    else:
        r = plot_regression(y_true, y_pred, name,
                            save_path=str(out_dir / "regression.png"))
        metrics_out = {
            "r2": r["r2"],
            "val_mse": float(m.get("val_loss", 0)),
            "train_mse": float(m.get("train_loss", 0)),
        }
        print(f"\n  {name}: R²={metrics_out['r2']:+.4f} "
              f"val_mse={metrics_out['val_mse']:.4f} (epoch {stopped})")

    summary = {
        "name": name,
        "status": "ok",
        "task": task,
        "n_classes": n_classes,
        "n_targets": n_targets,
        "target_key": target_key or "labels",
        "balanced": balanced,
        "label_filter": label_filter,
        "class_names": class_names,
        "path": path,
        "best_checkpoint": str(best_path) if best_path else None,
        "best_score": float(ckpt_cb.best_model_score) if ckpt_cb.best_model_score is not None else None,
        "monitor": monitor,
        "epochs_run": stopped,
        "max_epochs": max_epochs,
        "batch_size": batch_size,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "n_channels": n_ch,
        "n_samples": n_t,
        "metrics": metrics_out,
        "run_time_sec": round(time.time() - t0, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out_dir / "args.json").write_text(json.dumps(cfg, indent=2))
    return summary


# =============================================================================
# CPU baseline — log-bandpower → LogReg / Ridge. Runs on the SLURM-allocated
# CPUs after deep training so the notebook never has to recompute it.
# =============================================================================

from scipy.signal import welch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BANDS_HZ = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 50)]   # delta..gamma
SFREQ_HZ = 200      # all modern HBN configs resample to 200 Hz
NPERSEG  = 256      # 0.78 Hz freq resolution at 200 Hz
TRAIN_CAP = 10000


def extract_bandpower(X, sfreq=SFREQ_HZ):
    """Log-bandpower features for a batch of EEG windows. Shape (N, n_ch*5)."""
    n_t = X.shape[-1]
    f, Pxx = welch(X, fs=sfreq, nperseg=min(n_t, NPERSEG), axis=-1)
    feats = np.empty((X.shape[0], X.shape[1], len(BANDS_HZ)), dtype=np.float32)
    for i, (lo, hi) in enumerate(BANDS_HZ):
        mask = (f >= lo) & (f < hi)
        feats[..., i] = np.log10(Pxx[..., mask].mean(axis=-1) + 1e-12)
    return feats.reshape(X.shape[0], -1)


def _flat_indices(sub):
    if isinstance(sub, Subset) and isinstance(sub.dataset, Subset):
        parent = sub.dataset
        return [parent.indices[i] for i in sub.indices]
    if isinstance(sub, Subset):
        return list(sub.indices)
    return list(range(len(sub)))


def _collect_features(ds, indices, sfreq=SFREQ_HZ, batch_size=256, num_workers=2):
    sub = Subset(ds, list(indices))
    loader = DataLoader(sub, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    chunks_X, chunks_y = [], []
    for X, y in loader:
        X_np = X.numpy() if hasattr(X, "numpy") else np.asarray(X)
        chunks_X.append(extract_bandpower(X_np, sfreq=sfreq))
        chunks_y.append(y.numpy() if hasattr(y, "numpy") else np.asarray(y))
    return np.vstack(chunks_X), np.concatenate(chunks_y)


def compute_baseline(cfg: dict, merged_root: Path, sfreq=SFREQ_HZ, seed=42) -> dict:
    """Subject-wise log-bandpower baseline. CPU-only; ~30 s per benchmark."""
    pl.seed_everything(seed, workers=True)

    path = str(Path(merged_root) / cfg["path_rel"])
    target_key = cfg.get("target_key")
    label_filter = cfg.get("label_filter")
    balanced = cfg.get("balanced", False)
    task = "regression" if cfg.get("n_targets") else "classification"

    ds_kwargs: dict = {}
    if target_key is not None:
        ds_kwargs["target_key"] = target_key
    if label_filter is not None:
        ds_kwargs["label_filter"] = label_filter
    # Mirror train_benchmark: drop NaN-target windows for regression so the
    # Ridge fit doesn't trip over `Input y contains NaN.` from a small
    # fraction of subjects without questionnaire data.
    if task == "regression":
        ds_kwargs["drop_nan_targets"] = True
    ds = DownstreamDataset(path, **ds_kwargs)

    train_ds, val_ds, _ = subject_wise_split(
        ds, train_ratio=0.8, val_ratio=0.2, test_ratio=0.0,
        subject_extractor=SUBJECT_EXTRACTORS["hbn"],
    )
    if len(val_ds) > VAL_CAP:
        idx = torch.randperm(len(val_ds))[:VAL_CAP].tolist()
        val_ds = Subset(val_ds, idx)

    train_idx = _flat_indices(train_ds)
    val_idx = _flat_indices(val_ds)
    if len(train_idx) > TRAIN_CAP:
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(train_idx), TRAIN_CAP, replace=False)
        train_idx = [train_idx[int(i)] for i in keep]

    X_tr, y_tr = _collect_features(ds, train_idx, sfreq=sfreq)
    X_va, y_va = _collect_features(ds, val_idx, sfreq=sfreq)

    if task == "classification":
        mask_tr = y_tr >= 0
        mask_va = y_va >= 0
        cw = "balanced" if balanced else None
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=300, tol=1e-3, class_weight=cw, n_jobs=-1),
        )
        clf.fit(X_tr[mask_tr], y_tr[mask_tr].astype(int))
        probs = clf.predict_proba(X_va[mask_va]).astype(np.float32)
        truth = y_va[mask_va].astype(np.int32)
        preds = probs.argmax(1)
        y_score = probs[:, 1] if probs.shape[1] == 2 else probs
        rpt = classification_report(truth, preds, y_score=y_score)
        metrics = {k: float(v) for k, v in rpt.items()
                   if isinstance(v, (int, float, np.floating))}
        return {"task": "classification", "metrics": metrics,
                "y_true": truth, "y_pred": probs,
                "n_train": int(mask_tr.sum()), "n_val": int(mask_va.sum()),
                "n_features": int(X_tr.shape[1])}

    reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    reg.fit(X_tr, y_tr)
    preds = reg.predict(X_va).astype(np.float32)
    denom = float(np.var(y_va))
    r2 = 1.0 - float(np.mean((y_va - preds) ** 2)) / denom if denom > 0 else float("nan")
    metrics = {"r2": float(r2), "val_mse": float(np.mean((y_va - preds) ** 2))}
    return {"task": "regression", "metrics": metrics,
            "y_true": y_va.astype(np.float32), "y_pred": preds,
            "n_train": len(train_idx), "n_val": len(val_idx),
            "n_features": int(X_tr.shape[1])}


def save_baseline(out_dir: Path, baseline: dict) -> None:
    np.save(out_dir / "baseline_y_true.npy", baseline["y_true"])
    np.save(out_dir / "baseline_y_pred.npy", baseline["y_pred"])
    payload = {
        "task": baseline["task"],
        "metrics": baseline["metrics"],
        "n_train": baseline["n_train"],
        "n_val": baseline["n_val"],
        "n_features": baseline["n_features"],
    }
    (out_dir / "baseline.json").write_text(json.dumps(payload, indent=2))


# =============================================================================
# Loader (used by the notebook)
# =============================================================================

def load_results(name: str, out_root: Path = DEFAULT_OUT_ROOT) -> Optional[dict]:
    """Return ``{y_true, y_pred, history, summary, class_names, baseline}`` or ``None``.

    ``None`` means the benchmark hasn't been run yet — the notebook should
    print a short note and move on, not attempt to retrain. ``baseline`` is
    ``None`` when the CPU baseline hasn't been computed for this benchmark
    (i.e. trained with ``--skip-baseline`` or before baseline was wired in).
    """
    out_dir = Path(out_root) / name
    summary_path = out_dir / "summary.json"
    if not summary_path.exists():
        return None
    summary = json.loads(summary_path.read_text())
    if summary.get("status") != "ok":
        return {"status": summary.get("status", "unknown"), "summary": summary}
    y_true = np.load(out_dir / "y_true.npy")
    y_pred = np.load(out_dir / "y_pred.npy")
    history_raw = json.loads((out_dir / "history.json").read_text())
    # JSON turns tuples into lists — plot helpers expect tuples-of-(ep, val) but
    # actually iterate pairs, so lists work equally well.
    history = {k: [tuple(pair) for pair in v] for k, v in history_raw.items()}

    baseline = None
    bp = out_dir / "baseline.json"
    if bp.exists():
        baseline = json.loads(bp.read_text())
        baseline["y_true"] = np.load(out_dir / "baseline_y_true.npy")
        baseline["y_pred"] = np.load(out_dir / "baseline_y_pred.npy")

    return {
        "status": "ok",
        "y_true": y_true,
        "y_pred": y_pred,
        "history": history,
        "summary": summary,
        "class_names": summary.get("class_names"),
        "baseline": baseline,
    }


# =============================================================================
# CLI
# =============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sel = parser.add_mutually_exclusive_group()
    sel.add_argument("--index", type=int, help="Pick BENCHMARKS[N]")
    sel.add_argument("--name", type=str, help="Pick benchmark by name")
    parser.add_argument("--merged-root", type=Path, default=DEFAULT_MERGED_ROOT,
                        help=f"Parent of per-task HDF5 buckets (default: {DEFAULT_MERGED_ROOT})")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT,
                        help=f"Parent of per-benchmark artefact dirs (default: {DEFAULT_OUT_ROOT})")
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    parser.add_argument("--force", action="store_true",
                        help="Retrain (and recompute baseline) even if artefacts exist")
    parser.add_argument("--skip-baseline", action="store_true",
                        help="Skip the CPU log-bandpower baseline (saves ~30 s)")
    parser.add_argument("--baseline-only", action="store_true",
                        help="Skip deep training; only (re-)compute the CPU baseline")
    parser.add_argument("--list", action="store_true",
                        help="Print the benchmark registry and exit")
    args = parser.parse_args()

    if args.list:
        for i, b in enumerate(BENCHMARKS):
            print(f"{i:2d}  {b['name']:38s}  bucket={b['path_rel']}")
        return 0

    if args.index is None and args.name is None:
        parser.error("one of --index, --name, or --list is required")

    # Stale SLURM array tasks (e.g. an array submitted with --array=0-N before
    # the registry shrank) hit indices that no longer exist. Exit 0 so SLURM
    # marks the task complete and the rest of the array proceeds — this
    # benchmark genuinely doesn't exist, there's nothing to do.
    if args.index is not None and args.index >= len(BENCHMARKS):
        print(f"--index {args.index} ≥ len(BENCHMARKS)={len(BENCHMARKS)}: "
              f"stale array slot, nothing to do — exiting cleanly.")
        return 0

    cfg = _find_benchmark(args.index, args.name)
    out_dir = args.out_root / cfg["name"]
    summary_path = out_dir / "summary.json"
    baseline_path = out_dir / "baseline.json"

    torch.set_float32_matmul_precision("medium")
    print(f"=== {cfg['name']} ===")
    print(f"  out_dir: {out_dir}")

    # ---- deep training -----------------------------------------------------
    if args.baseline_only:
        print("  --baseline-only: skipping deep training")
    elif summary_path.exists() and not args.force:
        print(f"  summary.json exists — skipping deep (pass --force to retrain)")
    else:
        summary = train_benchmark(cfg, args.merged_root, out_dir,
                                  max_epochs=args.max_epochs)
        print(f"  deep done in {summary['run_time_sec']:.1f}s")

    # ---- CPU baseline ------------------------------------------------------
    if args.skip_baseline:
        return 0
    if baseline_path.exists() and not args.force:
        print(f"  baseline.json exists — skipping baseline (pass --force to recompute)")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    print("  computing CPU baseline ...")
    t0 = time.time()
    baseline = compute_baseline(cfg, args.merged_root)
    save_baseline(out_dir, baseline)
    print(f"  baseline done in {time.time() - t0:.0f}s "
          f"(n_train={baseline['n_train']:,}, n_val={baseline['n_val']:,})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
