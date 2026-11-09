"""
evaluate_node.py — Evaluation for NodeClassifierGNN.

Usage (from nids/ or training/):
  python training/evaluate_node.py [eval_dataset] [model_file]

  eval_dataset: graph prefix from preprocessing   (default: netgen_mac)
  model_file:   .pth checkpoint                   (default: nids/models/netgen_mac_node_trained.pth)

If the model was trained on the same dataset, only the held-out test nodes are scored
(the full graph is still used for message passing, as in training).
"""

import sys
import time
import numpy as np
import torch
from eval_common import node_split


from eval_common import (
    DEFAULT_DATASET, default_model, model_base_from, load_graph,
    load_state, select_eval_indices, summarize_and_save,
)
from models import NodeClassifierGNN

DATASET    = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATASET
MODEL_FILE = sys.argv[2] if len(sys.argv) > 2 else default_model("node")
model_base = model_base_from(MODEL_FILE, "node")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Graph ────────────────────────────────────────────────────────────────────
graph, _ = load_graph(DATASET, "node")
node_features = graph["node_features"].to(device)
node_labels   = graph["node_labels"]
edge_index    = graph["edge_index"].to(device)
print(f"Nodes: {node_features.shape[0]} | Features: {node_features.shape[1]}", flush=True)

labels_np = node_labels.numpy()

# ── Model ────────────────────────────────────────────────────────────────────
model = NodeClassifierGNN(node_in=node_features.shape[1], hidden=64, out=2).to(device)
load_state(model, MODEL_FILE, device)

# ── Forward pass ─────────────────────────────────────────────────────────────
if model_base == DATASET:
    _, eval_idx = node_split(labels_np)
    split = "holdout_test"
else:
    eval_idx, split = np.arange(len(labels_np)), "full"

print("Running inference...", flush=True)
t0 = time.time()
with torch.no_grad():
    logits = model(node_features, edge_index)
    probs  = torch.softmax(logits, dim=1)[:, 1]
    preds  = logits.argmax(dim=1)
elapsed = time.time() - t0

summarize_and_save(
    model_type="node", model_base=model_base, dataset=DATASET, model_file=MODEL_FILE,
    labels=labels_np[eval_idx], preds=preds.cpu().numpy()[eval_idx],
    probs_attack=probs.cpu().numpy()[eval_idx],
    elapsed=elapsed, split=split, count_key="num_nodes",
)
