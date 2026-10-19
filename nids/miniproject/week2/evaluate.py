"""
evaluate_edge.py — Cross-dataset evaluation for EdgeClassifierGNN.

Saves results to JSON for downstream comparison/visualization.

Usage:
  python evaluate_edge.py [eval_dataset] [model_file]

  eval_dataset: prefix used during preprocessing, e.g. nf_ton, nf_unsw, unsw_port
  model_file:   path to .pth checkpoint, e.g. ./models/unsw_port_edge_trained.pth
"""

import sys
import json
import time
import numpy as np
import torch
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score
)

from models import EdgeClassifierGNN
from feature_schema import CANONICAL_DIM

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATASET    = sys.argv[1] if len(sys.argv) > 1 else "nf_unsw"
MODEL_FILE = sys.argv[2] if len(sys.argv) > 2 else "./models/unsw_port_edge_trained.pth"

GRAPH_FILE    = f"{DATASET}_edge_graph.pt"
FEATURES_FILE = f"{DATASET}_edge_features.npy"
LABELS_FILE   = f"{DATASET}_edge_labels.npy"

RESULTS_DIR = Path("./eval_results")
RESULTS_DIR.mkdir(exist_ok=True)

# Derive a short model name from the file path for tagging results
model_name = Path(MODEL_FILE).stem           # e.g. "unsw_port_edge_trained"
model_base = model_name.replace("_trained", "").replace("_edge", "")

BATCH_SIZE = 4096
device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────
# LOAD GRAPH
# ─────────────────────────────────────────────
print(f"Loading graph: {GRAPH_FILE}", flush=True)
graph = torch.load(GRAPH_FILE, map_location="cpu")

graph_dim = graph.get("canonical_dim", None)
if graph_dim is not None and graph_dim != CANONICAL_DIM:
    raise ValueError(
        f"Graph was built with canonical_dim={graph_dim} but "
        f"feature_schema.CANONICAL_DIM={CANONICAL_DIM}. "
        f"Rebuild graphs or update feature_schema.py."
    )

node_features = graph["node_features"].to(device)
edge_index    = graph["edge_index"].to(device)

print(f"Nodes: {node_features.shape[0]}  Node feature dim: {node_features.shape[1]}", flush=True)

# ─────────────────────────────────────────────
# LOAD EDGE FEATURES + LABELS
# ─────────────────────────────────────────────
print(f"Loading edge features: {FEATURES_FILE}", flush=True)
edge_feats  = torch.from_numpy(np.load(FEATURES_FILE)).float().to(device)
edge_labels = torch.from_numpy(np.load(LABELS_FILE)).long().to(device)

print(f"Edges: {edge_feats.shape[0]}  Edge feature dim: {edge_feats.shape[1]}", flush=True)

src_all = edge_index[0]
dst_all = edge_index[1]

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
print(f"Loading model: {MODEL_FILE}", flush=True)

model = EdgeClassifierGNN(
    node_in=CANONICAL_DIM,
    edge_in=CANONICAL_DIM,
    hidden=64,
    out=2,
).to(device)

state_dict = torch.load(MODEL_FILE, map_location=device)
try:
    model.load_state_dict(state_dict)
except RuntimeError as e:
    print("\n[ERROR] state_dict size mismatch:", flush=True)
    print(e, flush=True)
    sys.exit(1)

model.eval()
print("Model loaded successfully.", flush=True)

# ─────────────────────────────────────────────
# NODE EMBEDDINGS
# ─────────────────────────────────────────────
print("Computing node embeddings...", flush=True)
with torch.no_grad():
    h = model.encode(node_features, edge_index)

# ─────────────────────────────────────────────
# BATCHED INFERENCE
# ─────────────────────────────────────────────
print("Running inference...", flush=True)
all_preds  = []
all_probs  = []

t0 = time.time()
with torch.no_grad():
    for i in range(0, len(edge_labels), BATCH_SIZE):
        batch_src   = src_all[i:i + BATCH_SIZE]
        batch_dst   = dst_all[i:i + BATCH_SIZE]
        batch_feats = edge_feats[i:i + BATCH_SIZE]

        logits = model.classify(h, batch_src, batch_dst, batch_feats)
        probs  = torch.softmax(logits, dim=1)
        preds  = logits.argmax(dim=1)

        all_preds.append(preds.cpu())
        all_probs.append(probs.cpu())

elapsed = time.time() - t0

all_preds  = torch.cat(all_preds).numpy()
all_probs  = torch.cat(all_probs).numpy()
all_labels = edge_labels.cpu().numpy()

# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────
report = classification_report(
    all_labels, all_preds,
    target_names=["Benign", "Attack"],
    digits=4,
    output_dict=True,
)
cm  = confusion_matrix(all_labels, all_preds)
acc = float((all_preds == all_labels).mean())

tn, fp, fn, tp = cm.ravel()
try:
    auc = float(roc_auc_score(all_labels, all_probs[:, 1]))
except Exception:
    auc = None

print(f"\n{'='*50}", flush=True)
print(f"EVALUATION: model={MODEL_FILE}  dataset={DATASET}", flush=True)
print(f"{'='*50}", flush=True)
print(classification_report(all_labels, all_preds, target_names=["Benign", "Attack"], digits=4))
print(f"Confusion matrix:\n{cm}")
print(f"\nAccuracy: {acc:.4f}")
if auc is not None:
    print(f"ROC-AUC:  {auc:.4f}")

# ─────────────────────────────────────────────
# SAVE RESULTS
# ─────────────────────────────────────────────
result = {
    "model_type":    "edge",
    "model_trained": model_base,          # dataset the model was trained on
    "eval_dataset":  DATASET,             # dataset being evaluated
    "model_file":    MODEL_FILE,
    "num_edges":     int(len(all_labels)),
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

out_file = RESULTS_DIR / f"{model_base}_edge__eval_{DATASET}.json"
with open(out_file, "w") as f:
    json.dump(result, f, indent=2)

print(f"\nResults saved → {out_file}", flush=True)
