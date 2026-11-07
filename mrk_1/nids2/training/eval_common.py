"""
eval_common.py — shared helpers for evaluate_{edge,node,bipartite}.py

Layout assumed:
  nids/
    netgenfeature_schema.py
    netgen_mac_*_graph.pt, *.npy      (graph files, from preprocessing)
    models/                           (checkpoints, from train_*.py)
    eval_results/                     (JSON output, created here)
    training/                         (this file, models.py, train_*.py, evaluate_*.py)
"""

import json
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)   # netgenfeature_schema.py lives one level up

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

from netgenfeature_schema import CANONICAL_DIM

DEFAULT_DATASET = "netgen_mac"
RESULTS_DIR = Path(ROOT) / "eval_results"
RESULTS_DIR.mkdir(exist_ok=True)


def resolve(path) -> Path:
    """Use the path as given if it exists, else try relative to nids/."""
    p = Path(path)
    if p.exists():
        return p
    q = Path(ROOT) / path
    return q if q.exists() else p


def node_split(labels_np, seed=42, test_frac=0.2):
    """Node split that guarantees >=1 malicious node in test (when >=2 exist)."""
    rng = np.random.default_rng(seed)
    mal = np.where(labels_np == 1)[0]
    ben = np.where(labels_np == 0)[0]
    n_mal_test = max(1, round(len(mal) * test_frac)) if len(mal) > 1 else 0
    n_ben_test = max(1, round(len(ben) * test_frac))
    test = np.concatenate([rng.choice(mal, n_mal_test, replace=False),
                           rng.choice(ben, n_ben_test, replace=False)])
    train = np.setdiff1d(np.arange(len(labels_np)), test)
    return np.sort(train), np.sort(test)

def default_model(kind: str) -> str:
    return str(Path(ROOT) / "models" / f"{DEFAULT_DATASET}_{kind}_trained.pth")


def model_base_from(model_file: str, kind: str) -> str:
    """'.../netgen_mac_edge_trained.pth' -> 'netgen_mac'"""
    return Path(model_file).stem.replace("_trained", "").replace(f"_{kind}", "")


def load_graph(dataset: str, kind: str):
    path = resolve(f"{dataset}_{kind}_graph.pt")
    if not path.exists():
        sys.exit(f"[ERROR] graph file not found: {dataset}_{kind}_graph.pt "
                 f"(looked in cwd and {ROOT})")
    print(f"Loading graph: {path}", flush=True)
    graph = torch.load(path, map_location="cpu", weights_only=False)
    gdim = graph.get("canonical_dim")
    if gdim is not None and gdim != CANONICAL_DIM:
        sys.exit(f"[ERROR] graph canonical_dim={gdim} != CANONICAL_DIM={CANONICAL_DIM}. "
                 f"Rebuild the graph.")
    return graph, path


def load_edge_arrays(graph, graph_path: Path, dataset: str):
    """Edge features/labels from inline tensors or the .npy files next to the graph."""
    if "edge_features" in graph and "edge_labels" in graph:
        return graph["edge_features"].float(), graph["edge_labels"].long()
    gdir = graph_path.parent
    feat = graph.get("edge_features_file", f"{dataset}_edge_features.npy")
    lab  = graph.get("edge_labels_file",   f"{dataset}_edge_labels.npy")
    feat = feat if os.path.isabs(feat) else str(gdir / feat)
    lab  = lab  if os.path.isabs(lab)  else str(gdir / lab)
    print(f"Loading edge features: {feat}", flush=True)
    return (torch.from_numpy(np.load(feat)).float(),
            torch.from_numpy(np.load(lab)).long())


def load_state(model, model_file: str, device):
    path = resolve(model_file)
    if not path.exists():
        sys.exit(f"[ERROR] model file not found: {model_file}")
    print(f"Loading model: {path}", flush=True)
    state = torch.load(path, map_location=device)
    try:
        model.load_state_dict(state)
    except RuntimeError as e:
        print("\n[ERROR] state_dict size mismatch:", flush=True)
        print(e, flush=True)
        sys.exit(1)
    model.eval()
    print("Model loaded successfully.", flush=True)


def select_eval_indices(labels_np: np.ndarray, model_base: str, dataset: str):
    """
    If the model was trained on this same dataset, evaluate only on the held-out
    20% test split (same seed/stratification as train_*.py). Otherwise (true
    cross-dataset eval) use every sample.
    """
    n = len(labels_np)
    if model_base == dataset:
        counts = np.bincount(labels_np, minlength=2)
        _, test_idx = train_test_split(
            np.arange(n), test_size=0.2, random_state=42,
            stratify=labels_np if counts.min() >= 2 else None,
        )
        print(f"Model trained on '{dataset}' -> evaluating on held-out test split "
              f"({len(test_idx)} of {n}).", flush=True)
        return np.sort(test_idx), "holdout_test"
    print(f"Cross-dataset eval (model '{model_base}' on '{dataset}') -> "
          f"using all {n} samples.", flush=True)
    return np.arange(n), "full"


def summarize_and_save(*, model_type, model_base, dataset, model_file,
                       labels, preds, probs_attack, elapsed, split, count_key):
    names = ["Benign", "Attack"]
    report = classification_report(labels, preds, labels=[0, 1], target_names=names,
                                   digits=4, output_dict=True, zero_division=0)
    cm  = confusion_matrix(labels, preds, labels=[0, 1])
    acc = float((preds == labels).mean())
    try:
        auc = float(roc_auc_score(labels, probs_attack))
        if not np.isfinite(auc):      # newer sklearn returns nan for one-class labels
            auc = None
    except Exception:
        auc = None

    print("\n" + "=" * 50, flush=True)
    print(f"EVALUATION: model={model_file}  dataset={dataset}  split={split}", flush=True)
    print("=" * 50, flush=True)
    print(classification_report(labels, preds, labels=[0, 1], target_names=names,
                                digits=4, zero_division=0))
    print(f"Confusion matrix:\n{cm}")
    print(f"\nAccuracy: {acc:.4f}")
    if auc is not None:
        print(f"ROC-AUC:  {auc:.4f}")

    result = {
        "model_type":    model_type,
        "model_trained": model_base,
        "eval_dataset":  dataset,
        "eval_split":    split,               # 'holdout_test' or 'full'
        "model_file":    str(model_file),
        count_key:       int(len(labels)),
        "inference_sec": round(elapsed, 3),
        "accuracy":      round(acc, 6),
        "roc_auc":       round(auc, 6) if auc is not None else None,
        "precision_attack": round(report["Attack"]["precision"], 6),
        "recall_attack":    round(report["Attack"]["recall"],    6),
        "f1_attack":        round(report["Attack"]["f1-score"],  6),
        "precision_benign": round(report["Benign"]["precision"], 6),
        "recall_benign":    round(report["Benign"]["recall"],    6),
        "f1_benign":        round(report["Benign"]["f1-score"],  6),
        "macro_f1":         round(report["macro avg"]["f1-score"], 6),
        "weighted_f1":      round(report["weighted avg"]["f1-score"], 6),
        "confusion_matrix": cm.tolist(),      # [[TN, FP], [FN, TP]]
        "support_benign":   int(report["Benign"]["support"]),
        "support_attack":   int(report["Attack"]["support"]),
    }
    out_file = RESULTS_DIR / f"{model_base}_{model_type}__eval_{dataset}.json"
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nResults saved → {out_file}", flush=True)
    return result
