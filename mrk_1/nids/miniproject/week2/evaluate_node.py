"""
evaluate_node.py — Cross-dataset evaluation for NodeClassifierGNN.

Saves results to JSON for downstream comparison/visualization.

Usage:
  python evaluate_node.py [eval_dataset] [model_file]
"""

import sys
import json
import time
import numpy as np
import torch
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score
)

from models import NodeClassifierGNN
from feature_schema import CANONICAL_DIM

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATASET    = sys.argv[1] if len(sys.argv) > 1 else "nf_unsw"
MODEL_FILE = sys.argv[2] if len(sys.argv) > 2 else "./models/unsw_port_node_trained.pth"

GRAPH_FILE = f"{DATASET}_node_graph.pt"

RESULTS_DIR = Path("./eval_results")
RESULTS_DIR.mkdir(exist_ok=True)

model_name = Path(MODEL_FILE).stem
model_base = model_name.replace("_trained", "").replace("_node", "")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────
# LOAD GRAPH
# ─────────────────────────────────────────────
print(f"Loading graph: {GRAPH_FILE}")
graph = torch.load(GRAPH_FILE, map_location="cpu")

node_features = graph["node_features"].to(device)
node_labels   = graph["node_labels"].to(device)
edge_index    = graph["edge_index"].to(device)

print(f"Nodes: {node_features.shape[0]} | Features: {node_features.shape[1]}")

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
print(f"Loading model: {MODEL_FILE}")

model = NodeClassifierGNN(
    node_in=node_features.shape[1],
    hidden=64,
    out=2,
).to(device)

state = torch.load(MODEL_FILE, map_location=device)
try:
    model.load_state_dict(state)
except RuntimeError as e:
    print("\n[ERROR] state_dict size mismatch:")
    print(e)
    sys.exit(1)

model.eval()
print("Model loaded successfully.")

# ─────────────────────────────────────────────
# FORWARD PASS
# ─────────────────────────────────────────────
print("Running inference...")

t0 = time.time()
with torch.no_grad():
    logits = model(node_features, edge_index)
    probs  = torch.softmax(logits, dim=1)
    preds  = logits.argmax(dim=1)
elapsed = time.time() - t0

preds_np  = preds.cpu().numpy()
probs_np  = probs.cpu().numpy()
labels_np = node_labels.cpu().numpy()

# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────
report = classification_report(
    labels_np, preds_np,
    target_names=["Benign", "Attack"],
    digits=4,
    output_dict=True,
)
cm  = confusion_matrix(labels_np, preds_np)
acc = float((preds_np == labels_np).mean())

tn, fp, fn, tp = cm.ravel()
try:
    auc = float(roc_auc_score(labels_np, probs_np[:, 1]))
except Exception:
    auc = None

print("\n===== RESULTS =====")
print(classification_report(labels_np, preds_np, target_names=["Benign", "Attack"], digits=4))
print("Confusion matrix:")
print(cm)
print(f"\nAccuracy: {acc:.4f}")
if auc is not None:
    print(f"ROC-AUC:  {auc:.4f}")

# ─────────────────────────────────────────────
# SAVE RESULTS
# ─────────────────────────────────────────────
result = {
    "model_type":    "node",
    "model_trained": model_base,
    "eval_dataset":  DATASET,
    "model_file":    MODEL_FILE,
    "num_nodes":     int(len(labels_np)),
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
    "confusion_matrix": cm.tolist(),
    "support_benign":   int(report["Benign"]["support"]),
    "support_attack":   int(report["Attack"]["support"]),
}

out_file = RESULTS_DIR / f"{model_base}_node__eval_{DATASET}.json"
with open(out_file, "w") as f:
    json.dump(result, f, indent=2)

print(f"\nResults saved → {out_file}")
