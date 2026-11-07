"""
train_node.py — Node classification (canonical schema, netgen MAC graph)

Nodes = MAC addresses, Edges = flows. Classify each node as benign or malicious.
Full-graph training — node count is small enough to fit in memory.

Usage (from nids/ or training/):
  python training/train_node.py [path/to/*_node_graph.pt]
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from eval_common import node_split

from models import NodeClassifierGNN
from netgenfeature_schema import CANONICAL_DIM

torch.manual_seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# LOAD GRAPH
# ─────────────────────────────────────────────
graph_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'netgen_mac_node_graph.pt')
print(f"Loading {graph_file}...", flush=True)
graph = torch.load(graph_file, weights_only=False)

assert graph['graph_type'] == 'node', "Wrong graph file — use a *_node_graph.pt file"

graph_dim = graph.get('canonical_dim', None)
if graph_dim is not None and graph_dim != CANONICAL_DIM:
    raise ValueError(
        f"Graph canonical_dim={graph_dim} but CANONICAL_DIM={CANONICAL_DIM}. "
        f"Rebuild graphs with the preprocess script."
    )

node_features = graph['node_features']
node_labels   = graph['node_labels']
edge_index    = graph['edge_index']
num_nodes     = graph['num_nodes']
node_type     = graph.get('node_type', 'node')

print(f"Nodes ({node_type}s): {num_nodes} | "
      f"Features: {node_features.shape[1]} | "
      f"Edges: {edge_index.shape[1]}", flush=True)

class_counts = torch.bincount(node_labels, minlength=2)
print(f"Label balance: {class_counts[0]} benign / "
      f"{class_counts[1]} malicious {node_type}s\n", flush=True)
if (class_counts == 0).any():
    raise SystemExit("Only one class present in the node labels — check how 'label' was "
                     "converted in the preprocessing script. (With MAC nodes, one attack "
                     "flow marks both endpoints malicious, so everything can end up 1.)")

# ─────────────────────────────────────────────
# TRAIN / TEST SPLIT (nodes, stratified)
# ─────────────────────────────────────────────
labels_np = node_labels.numpy()
train_idx, test_idx = node_split(labels_np)
train_mask = torch.zeros(num_nodes, dtype=torch.bool)
test_mask  = torch.zeros(num_nodes, dtype=torch.bool)
train_mask[train_idx] = True
test_mask[test_idx]   = True

print(f"Train: {(labels_np[train_idx]==0).sum()} benign / {(labels_np[train_idx]==1).sum()} malicious "
      f"| Test: {(labels_np[test_idx]==0).sum()} benign / {(labels_np[test_idx]==1).sum()} malicious",
      flush=True)

# ─────────────────────────────────────────────
# WEIGHTED LOSS (from the train split; no resampling for nodes)
# ─────────────────────────────────────────────
train_counts = torch.bincount(node_labels[train_mask], minlength=2).clamp(min=1)
weights = 1.0 / train_counts.float()
weights = weights / weights.sum()
print(f"Class weights: benign={weights[0]:.4f}  malicious={weights[1]:.4f}", flush=True)

# ─────────────────────────────────────────────
# MODEL SETUP
# ─────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = NodeClassifierGNN(
    node_in = node_features.shape[1],
    hidden  = 64,
    out     = 2,
).to(device)

optimizer     = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
node_features = node_features.to(device)
node_labels   = node_labels.to(device)
edge_index    = edge_index.to(device)
weights       = weights.to(device)
train_mask    = train_mask.to(device)
test_mask     = test_mask.to(device)

print(f"\nTraining on {device} (full-graph, {num_nodes} nodes)...\n", flush=True)

# ─────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────
EPOCHS = 200
for epoch in range(1, EPOCHS + 1):
    model.train()
    optimizer.zero_grad()
    logits = model(node_features, edge_index)
    loss   = F.cross_entropy(logits[train_mask], node_labels[train_mask], weight=weights)
    loss.backward()
    optimizer.step()

    if epoch % 20 == 0:
        model.eval()
        with torch.no_grad():
            preds     = model(node_features, edge_index).argmax(dim=1)
            train_acc = (preds[train_mask] == node_labels[train_mask]).float().mean()
            test_acc  = (preds[test_mask]  == node_labels[test_mask]).float().mean()
        print(f"Epoch {epoch:3d} | Loss: {loss.item():.4f} | "
              f"Train Acc: {train_acc:.2%} | Test Acc: {test_acc:.2%}", flush=True)

# ─────────────────────────────────────────────
# FINAL EVAL + SAVE
# ─────────────────────────────────────────────
model.eval()
with torch.no_grad():
    preds = model(node_features, edge_index).argmax(dim=1)

y_true = node_labels[test_mask].cpu().numpy()
y_pred = preds[test_mask].cpu().numpy()
print("\n" + classification_report(
    y_true, y_pred,
    target_names=[f'Benign {node_type}', f'Malicious {node_type}'],
    labels=[0, 1], zero_division=0,
))

save_dir  = os.path.join(os.path.dirname(os.path.abspath(graph_file)), 'models')
os.makedirs(save_dir, exist_ok=True)
save_name = os.path.join(
    save_dir,
    os.path.basename(graph_file).replace('_node_graph.pt', '_node_trained.pth')
)
torch.save(model.state_dict(), save_name)
print(f"Model saved to {save_name}", flush=True)
