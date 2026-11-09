"""
evaluate_edge.py — Evaluation for EdgeClassifierGNN (netgen MAC graph or cross-dataset).

Usage (from nids/ or training/):
  python training/evaluate_edge.py [eval_dataset] [model_file]

  eval_dataset: graph prefix from preprocessing   (default: netgen_mac)
  model_file:   .pth checkpoint                   (default: nids/models/netgen_mac_edge_trained.pth)

If the model was trained on the same dataset, only the held-out test split is scored.
"""

import sys
import time
import numpy as np
import torch

from eval_common import (
    DEFAULT_DATASET, default_model, model_base_from, load_graph, load_edge_arrays,
    load_state, select_eval_indices, summarize_and_save,
)
from models import EdgeClassifierGNN
from netgenfeature_schema import CANONICAL_DIM

DATASET    = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATASET
MODEL_FILE = sys.argv[2] if len(sys.argv) > 2 else default_model("edge")
model_base = model_base_from(MODEL_FILE, "edge")

BATCH_SIZE = 4096
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Graph + edge data ────────────────────────────────────────────────────────
graph, graph_path = load_graph(DATASET, "edge")
node_features = graph["node_features"].to(device)
edge_index    = graph["edge_index"].to(device)
edge_feats, edge_labels = load_edge_arrays(graph, graph_path, DATASET)

print(f"Nodes: {node_features.shape[0]}  Node feat dim: {node_features.shape[1]}  "
      f"Edges: {edge_feats.shape[0]}  Edge feat dim: {edge_feats.shape[1]}", flush=True)

src_all, dst_all = edge_index[0], edge_index[1]
labels_np = edge_labels.numpy()

# ── Model ────────────────────────────────────────────────────────────────────
model = EdgeClassifierGNN(node_in=CANONICAL_DIM, edge_in=CANONICAL_DIM,
                          hidden=64, out=2).to(device)
load_state(model, MODEL_FILE, device)

print("Computing node embeddings...", flush=True)
with torch.no_grad():
    h = model.encode(node_features, edge_index)

# ── Inference ────────────────────────────────────────────────────────────────
eval_idx, split = select_eval_indices(labels_np, model_base, DATASET)
eval_idx_t = torch.from_numpy(eval_idx)

print("Running inference...", flush=True)
preds_all, probs_all = [], []
t0 = time.time()
with torch.no_grad():
    for i in range(0, len(eval_idx_t), BATCH_SIZE):
        idx   = eval_idx_t[i:i + BATCH_SIZE]
        feats = edge_feats[idx].to(device)
        logits = model.classify(h, src_all[idx.to(device)], dst_all[idx.to(device)], feats)
        probs  = torch.softmax(logits, dim=1)
        preds_all.append(logits.argmax(dim=1).cpu())
        probs_all.append(probs[:, 1].cpu())
elapsed = time.time() - t0

summarize_and_save(
    model_type="edge", model_base=model_base, dataset=DATASET, model_file=MODEL_FILE,
    labels=labels_np[eval_idx], preds=torch.cat(preds_all).numpy(),
    probs_attack=torch.cat(probs_all).numpy(),
    elapsed=elapsed, split=split, count_key="num_edges",
)
