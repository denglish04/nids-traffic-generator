"""
train_edge.py — Edge classification (canonical schema, netgen MAC graph)

Nodes = MAC addresses, Edges = flows. Classify each flow as benign or attack.
Node embeddings are precomputed once per epoch over the full graph,
then reused across all batches.

Layout assumed:
  nids/
    netgenfeature_schema.py
    netgen_mac_edge_graph.pt (+ _edge_features.npy / _edge_labels.npy)
    training/  <- this file, models.py

Usage (from nids/ or training/):
  python training/train_edge.py [path/to/*_edge_graph.pt]
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)   # netgenfeature_schema.py lives one level up

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from models import EdgeClassifierGNN
from netgenfeature_schema import CANONICAL_DIM

torch.manual_seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# LOAD GRAPH
# ─────────────────────────────────────────────
graph_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'netgen_mac_edge_graph.pt')
print(f"Loading {graph_file}...", flush=True)
graph = torch.load(graph_file, weights_only=False)

assert graph['graph_type'] == 'edge', "Wrong graph file — use an *_edge_graph.pt file"

graph_dim = graph.get('canonical_dim', None)
if graph_dim is not None and graph_dim != CANONICAL_DIM:
    raise ValueError(
        f"Graph canonical_dim={graph_dim} but CANONICAL_DIM={CANONICAL_DIM}. "
        f"Rebuild graphs with the preprocess script."
    )

node_features = graph['node_features']   # [num_nodes, CANONICAL_DIM]
edge_index    = graph['edge_index']      # [2, num_edges]
num_nodes     = graph['num_nodes']
num_edges     = graph['num_edges']
node_type     = graph.get('node_type', 'node')

# ── Edge features: inline tensor OR external .npy ────────────────────────────
if 'edge_features' in graph:
    edge_features = graph['edge_features']
    edge_labels   = graph['edge_labels']
    print("Edge features loaded from graph file (inline).", flush=True)

elif 'edge_features_file' in graph:
    feat_file  = graph['edge_features_file']
    label_file = graph['edge_labels_file']

    graph_dir  = os.path.dirname(os.path.abspath(graph_file))
    feat_path  = feat_file  if os.path.isabs(feat_file)  else os.path.join(graph_dir, feat_file)
    label_path = label_file if os.path.isabs(label_file) else os.path.join(graph_dir, label_file)

    print(f"Loading edge features from {feat_path}", flush=True)
    edge_features = torch.from_numpy(np.load(feat_path)).float()
    edge_labels   = torch.from_numpy(np.load(label_path)).long()
    print("Edge features loaded from .npy files.", flush=True)

else:
    raise KeyError(
        "Graph file contains neither 'edge_features' nor 'edge_features_file'. "
        "Re-run the preprocessing script to regenerate the graph."
    )

print(f"Nodes ({node_type}s): {num_nodes} | Flows: {num_edges} "
      f"| Node feat dim: {node_features.shape[1]} "
      f"| Edge feat dim: {edge_features.shape[1]}", flush=True)

class_counts = torch.bincount(edge_labels, minlength=2)
print(f"Flow label balance: {class_counts[0]} benign / {class_counts[1]} attack\n", flush=True)
if (class_counts == 0).any():
    raise SystemExit("Only one class present in the labels — check how 'label' was "
                     "converted in the preprocessing script.")


# ─────────────────────────────────────────────
# TRAIN / TEST SPLIT
# ─────────────────────────────────────────────
labels_np = edge_labels.numpy()
train_idx, test_idx = train_test_split(
    np.arange(num_edges), test_size=0.2, random_state=42,
    stratify=labels_np if class_counts.min() >= 2 else None,
)

# ─────────────────────────────────────────────
# REBALANCE TRAIN INDICES ONLY (test stays untouched)
# ─────────────────────────────────────────────
rng = np.random.default_rng(42)
ATTACK_CAP = 4000   # flood flows are near-identical, so more adds little

train_y     = labels_np[train_idx]
benign_idx  = train_idx[train_y == 0]
attack_idx  = train_idx[train_y == 1]

if len(attack_idx) > ATTACK_CAP:
    attack_idx = rng.choice(attack_idx, size=ATTACK_CAP, replace=False)

# oversample benign (with replacement) up to the attack count
benign_idx = rng.choice(benign_idx, size=len(attack_idx), replace=True)

train_idx = rng.permutation(np.concatenate([benign_idx, attack_idx]))
print(f"Train after rebalance: {(labels_np[train_idx]==0).sum()} benign / "
      f"{(labels_np[train_idx]==1).sum()} attack "
      f"(test: {(labels_np[test_idx]==0).sum()} / {(labels_np[test_idx]==1).sum()})")

train_idx = torch.tensor(train_idx)
test_idx  = torch.tensor(test_idx)

# ─────────────────────────────────────────────
# WEIGHTED LOSS
# ─────────────────────────────────────────────
train_counts = torch.bincount(edge_labels[train_idx], minlength=2)
weights = 1.0 / train_counts.float()
weights = weights / weights.sum()
print(f"Class weights: benign={weights[0]:.4f}  attack={weights[1]:.4f}", flush=True)

# ─────────────────────────────────────────────
# MODEL SETUP
# ─────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = EdgeClassifierGNN(
    node_in = node_features.shape[1],
    edge_in = edge_features.shape[1],
    hidden  = 64,
    out     = 2,
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

node_features = node_features.to(device)
edge_index    = edge_index.to(device)
weights       = weights.to(device)

src_all = edge_index[0]
dst_all = edge_index[1]

BATCH_SIZE = 4096
EPOCHS     = 10

print(f"\nTraining on {device} | Batch size: {BATCH_SIZE} | Epochs: {EPOCHS}\n", flush=True)

# ─────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────
for epoch in range(1, EPOCHS + 1):
    model.train()

    with torch.no_grad():
        h = model.encode(node_features, edge_index)

    total_loss  = 0.0
    num_batches = 0
    perm  = train_idx[torch.randperm(len(train_idx))]
    total = (len(perm) + BATCH_SIZE - 1) // BATCH_SIZE

    for i in range(0, len(perm), BATCH_SIZE):
        idx = perm[i:i + BATCH_SIZE]

        batch_src        = src_all[idx]
        batch_dst        = dst_all[idx]
        batch_edge_feats = edge_features[idx].to(device)
        batch_labels     = edge_labels[idx].to(device)

        optimizer.zero_grad()
        logits = model.classify(h, batch_src, batch_dst, batch_edge_feats)
        loss   = F.cross_entropy(logits, batch_labels, weight=weights)
        loss.backward()
        optimizer.step()

        total_loss  += loss.item()
        num_batches += 1

        if num_batches % 50 == 0:
            print(f"  Epoch {epoch} | Batch {num_batches}/{total} "
                  f"| Loss: {loss.item():.4f}", flush=True)

    # ── Per-epoch eval ───────────────────────────────────────────
    model.eval()
    all_preds, all_labels_list = [], []

    with torch.no_grad():
        h_eval = model.encode(node_features, edge_index)
        for i in range(0, len(test_idx), BATCH_SIZE):
            idx              = test_idx[i:i + BATCH_SIZE]
            batch_src        = src_all[idx]
            batch_dst        = dst_all[idx]
            batch_edge_feats = edge_features[idx].to(device)
            logits           = model.classify(h_eval, batch_src, batch_dst, batch_edge_feats)
            all_preds.append(logits.argmax(dim=1).cpu())
            all_labels_list.append(edge_labels[idx])

    all_preds  = torch.cat(all_preds)
    all_labels = torch.cat(all_labels_list)
    acc = (all_preds == all_labels).float().mean()
    print(f"Epoch {epoch:2d} | Loss: {total_loss/num_batches:.4f} "
          f"| Test Acc: {acc:.2%}\n", flush=True)

# ─────────────────────────────────────────────
# FINAL REPORT + SAVE
# ─────────────────────────────────────────────
print("\n" + classification_report(
    all_labels.numpy(), all_preds.numpy(), target_names=['Benign', 'Attack'],
    labels=[0, 1], zero_division=0,
))

save_dir  = os.path.join(os.path.dirname(os.path.abspath(graph_file)), 'models')
os.makedirs(save_dir, exist_ok=True)
save_name = os.path.join(
    save_dir,
    os.path.basename(graph_file).replace('_edge_graph.pt', '_edge_trained.pth')
)
torch.save(model.state_dict(), save_name)
print(f"Model saved to {save_name}", flush=True)
