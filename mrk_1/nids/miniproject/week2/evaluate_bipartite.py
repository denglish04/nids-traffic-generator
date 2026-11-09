"""
evaluate_bipartite.py — Cross-dataset evaluation for BipartiteEdgeClassifierGNN.

Saves results to JSON for downstream comparison/visualization.

Usage:
  python evaluate_bipartite.py [eval_dataset] [model_file]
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

from models import BipartiteEdgeClassifierGNN
from feature_schema import CANONICAL_DIM

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATASET    = sys.argv[1] if len(sys.argv) > 1 else "nf_unsw"
MODEL_FILE = sys.argv[2] if len(sys.argv) > 2 else "./models/unsw_port_bipartite_trained.pth"

GRAPH_FILE = f"{DATASET}_bipartite_graph.pt"

RESULTS_DIR = Path("./eval_results")
RESULTS_DIR.mkdir(exist_ok=True)

model_name = Path(MODEL_FILE).stem
model_base = model_name.replace("_trained", "").replace("_bipartite", "")

BATCH_SIZE = 4096
device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────
# LOAD GRAPH
# ─────────────────────────────────────────────
print(f"Loading graph: {GRAPH_FILE}")
graph = torch.load(GRAPH_FILE, map_location="cpu")

edge_index    = graph["edge_index"].to(device)
node_features = graph["node_features"].to(device)

if "edge_features" in graph:
    edge_features = graph["edge_features"].to(device)
else:
    edge_features = torch.from_numpy(
        np.load(f"{DATASET}_edge_features.npy")
    ).float().to(device)

if "edge_labels" in graph:
    edge_labels = graph["edge_labels"].to(device)
else:
    edge_labels = torch.from_numpy(
        np.load(f"{DATASET}_edge_labels.npy")
    ).long().to(device)

num_nodes = graph["num_nodes"]
num_edges = len(edge_labels)

print(f"Nodes: {num_nodes} | Edges: {num_edges} | Node feat dim: {node_features.shape[1]}")

src_all = edge_index[0]
dst_all = edge_index[1]

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
print(f"Loading model: {MODEL_FILE}")

model = BipartiteEdgeClassifierGNN(
    node_in=CANONICAL_DIM,
    edge_in=CANONICAL_DIM,
    hidden=64,
    out=2,
).to(device)

state_dict = torch.load(MODEL_FILE, map_location=device)
try:
    model.load_state_dict(state_dict)
except RuntimeError as e:
    print("\n[ERROR] state_dict size mismatch:")
    print(e)
    sys.exit(1)

model.eval()
print("Model loaded successfully.")

# ─────────────────────────────────────────────
# NODE EMBEDDINGS
# ─────────────────────────────────────────────
print("Computing node embeddings...")
with torch.no_grad():
    h = model.encode(node_features, edge_index)

# ─────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────
print("Running inference...")
all_preds = []
all_probs = []

t0 = time.time()
with torch.no_grad():
    for i in range(0, num_edges, BATCH_SIZE):
        batch_src = src_all[i:i + BATCH_SIZE]
        batch_dst = dst_all[i:i + BATCH_SIZE]
        batch_x   = edge_features[i:i + BATCH_SIZE]

        logits = model.classify(h, batch_src, batch_dst, batch_x)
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

print("\n" + "=" * 50)
print(f"EVALUATION: model={MODEL_FILE} dataset={DATASET}")
print("=" * 50)
print(classification_report(all_labels, all_preds, target_names=["Benign", "Attack"], digits=4))
print("Confusion matrix:")
print(cm)
print(f"\nAccuracy: {acc:.4f}")
if auc is not None:
    print(f"ROC-AUC:  {auc:.4f}")

# ─────────────────────────────────────────────
# SAVE RESULTS
# ─────────────────────────────────────────────
result = {
    "model_type":    "bipartite",
    "model_trained": model_base,
    "eval_dataset":  DATASET,
    "model_file":    MODEL_FILE,
    "num_edges":     int(num_edges),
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

out_file = RESULTS_DIR / f"{model_base}_bipartite__eval_{DATASET}.json"
with open(out_file, "w") as f:
    json.dump(result, f, indent=2)

print(f"\nResults saved → {out_file}")
