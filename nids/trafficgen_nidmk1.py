"""
preprocess_unsw_ports.py — graph builder (canonical schema), now reading the
netgen ground-truth CSV instead of the UNSW parquet.

Outputs three graph files, all with node/edge features of exactly
CANONICAL_DIM (45) columns.

Usage:
  python preprocess_unsw_ports.py [dataset] [src_col] [dst_col] [label_col] [out_prefix]

Defaults:
  dataset   = ../netgen/groundtruth/labeled_dataset.csv
  src_col   = src_mac
  dst_col   = dst_mac
  label_col = label
  prefix    = netgen_mac

Nodes are MAC addresses (the netgen CSV has no port or IP columns).
"""

import sys
import pandas as pd
import numpy as np
import torch
from netgenfeature_schema import (
    build_canonical_features,
    verify_canonical,
    CANONICAL_DIM,
    NETGEN_COL_MAP,
    add_netgen_derived,
)

torch.manual_seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATASET    = sys.argv[1] if len(sys.argv) > 1 else '../netgen/groundtruth/labeled_dataset.csv'
SRC_COL    = sys.argv[2] if len(sys.argv) > 2 else None
DST_COL    = sys.argv[3] if len(sys.argv) > 3 else None
LABEL_COL  = sys.argv[4] if len(sys.argv) > 4 else None
OUT_PREFIX = sys.argv[5] if len(sys.argv) > 5 else 'netgen_mac'

SRC_CANDIDATES   = ['src_mac']
DST_CANDIDATES   = ['dst_mac']
LABEL_CANDIDATES = ['label', 'binary_label', 'Label']


def pick(df, requested, candidates, what):
    if requested is not None:
        if requested not in df.columns:
            sys.exit(f"{what} column '{requested}' not found. Columns: {list(df.columns)}")
        return requested
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        if c.lower() in lower:
            return lower[c.lower()]
    sys.exit(f"Could not auto-detect {what} column. Pass it explicitly.\n"
             f"Columns: {list(df.columns)}")


# ─────────────────────────────────────────────
# 1. LOAD
# ─────────────────────────────────────────────
print(f"Loading {DATASET}...", flush=True)
df = pd.read_parquet(DATASET) if DATASET.endswith('.parquet') else pd.read_csv(DATASET)
df.columns = [c.strip() for c in df.columns]
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.fillna(0, inplace=True)

SRC_COL   = pick(df, SRC_COL, SRC_CANDIDATES, 'source MAC')
DST_COL   = pick(df, DST_COL, DST_CANDIDATES, 'destination MAC')
LABEL_COL = pick(df, LABEL_COL, LABEL_CANDIDATES, 'label')
print(f"Using columns: src={SRC_COL}, dst={DST_COL}, label={LABEL_COL}", flush=True)

# MACs as normalised strings
df[SRC_COL] = df[SRC_COL].astype(str).str.strip().str.lower()
df[DST_COL] = df[DST_COL].astype(str).str.strip().str.lower()

# Labels -> 0/1 (handles numeric or strings like "benign"/"attack")
if pd.api.types.is_numeric_dtype(df[LABEL_COL]):
    df[LABEL_COL] = (df[LABEL_COL] != 0).astype(int)
else:
    df[LABEL_COL] = (~df[LABEL_COL].astype(str).str.strip().str.lower()
                     .isin(['benign', 'normal', '0', 'false', 'legit'])).astype(int)

print(f"Flows: {len(df)}", flush=True)
print(f"Class balance: {(df[LABEL_COL]==0).sum()} benign / "
      f"{(df[LABEL_COL]==1).sum()} attack\n", flush=True)

# ─────────────────────────────────────────────
# 2. CANONICAL FLOW FEATURES  [N, 45]
# ─────────────────────────────────────────────
print("Building canonical flow features...", flush=True)
df = add_netgen_derived(df)
flow_np = build_canonical_features(df, NETGEN_COL_MAP)
verify_canonical(flow_np, "netgen flows")

flow_features = torch.from_numpy(flow_np)                              # [N, 45]
flow_labels   = torch.tensor(df[LABEL_COL].values, dtype=torch.long)  # [N]

# ─────────────────────────────────────────────
# 3. MAC NODE MAPPING
# ─────────────────────────────────────────────
all_macs    = pd.concat([df[SRC_COL], df[DST_COL]]).unique()
port_to_idx = {p: i for i, p in enumerate(all_macs)}
num_ports   = len(all_macs)
print(f"Unique MACs: {num_ports}", flush=True)

src_ids    = torch.tensor(df[SRC_COL].map(port_to_idx).values, dtype=torch.long)
dst_ids    = torch.tensor(df[DST_COL].map(port_to_idx).values, dtype=torch.long)
edge_index = torch.stack([src_ids, dst_ids], dim=0)

# ─────────────────────────────────────────────
# 4. NODE FEATURES — mean-aggregate flow features per MAC
# ─────────────────────────────────────────────
print("Aggregating node features per MAC...", flush=True)
node_features = torch.zeros(num_ports, CANONICAL_DIM)
node_counts   = torch.zeros(num_ports, 1)
ones          = torch.ones(len(df), 1)

node_features.index_add_(0, src_ids, flow_features)
node_features.index_add_(0, dst_ids, flow_features)
node_counts.index_add_(0, src_ids, ones)
node_counts.index_add_(0, dst_ids, ones)
node_features = node_features / node_counts.clamp(min=1)

# ─────────────────────────────────────────────
# 5. NODE LABELS
# ─────────────────────────────────────────────
node_labels = torch.zeros(num_ports, dtype=torch.long)
attack_mask = flow_labels == 1
node_labels[src_ids[attack_mask]] = 1
node_labels[dst_ids[attack_mask]] = 1

print(f"MAC label balance: {(node_labels==0).sum()} benign / "
      f"{(node_labels==1).sum()} malicious MACs\n", flush=True)

# ─────────────────────────────────────────────
# 6. SAVE: NODE GRAPH
# ─────────────────────────────────────────────
edge_index_undir = torch.cat([edge_index, edge_index.flip(0)], dim=1)

torch.save({
    'node_features':   node_features,
    'node_labels':     node_labels,
    'edge_index':      edge_index_undir,
    'num_nodes':       num_ports,
    'canonical_dim':   CANONICAL_DIM,
    'graph_type':      'node',
    'node_type':       'mac',
    'dataset':         DATASET,
}, f'{OUT_PREFIX}_node_graph.pt')
print(f"Saved {OUT_PREFIX}_node_graph.pt  |  "
      f"Nodes: {num_ports}  Edges: {edge_index_undir.shape[1]}", flush=True)

# ─────────────────────────────────────────────
# 7. SAVE: EDGE GRAPH
# ─────────────────────────────────────────────
np.save(f'{OUT_PREFIX}_edge_features.npy', flow_np)
np.save(f'{OUT_PREFIX}_edge_labels.npy',   flow_labels.numpy())

torch.save({
    'node_features':       node_features,
    'edge_index':          edge_index,
    'num_nodes':           num_ports,
    'num_edges':           len(df),
    'canonical_dim':       CANONICAL_DIM,
    'edge_features_file':  f'{OUT_PREFIX}_edge_features.npy',
    'edge_labels_file':    f'{OUT_PREFIX}_edge_labels.npy',
    'graph_type':          'edge',
    'node_type':           'mac',
    'dataset':             DATASET,
}, f'{OUT_PREFIX}_edge_graph.pt')
print(f"Saved {OUT_PREFIX}_edge_graph.pt  |  "
      f"Nodes: {num_ports}  Edges: {len(df)}", flush=True)

# ─────────────────────────────────────────────
# 8. SAVE: BIPARTITE GRAPH
# ─────────────────────────────────────────────
src_ports  = df[SRC_COL].unique()
dst_ports  = df[DST_COL].unique()
src_to_idx = {p: i for i, p in enumerate(src_ports)}
num_src    = len(src_ports)
dst_to_idx = {p: num_src + i for i, p in enumerate(dst_ports)}
num_dst    = len(dst_ports)
num_bp     = num_src + num_dst

print(f"\nBipartite: {num_src} src + {num_dst} dst = {num_bp} nodes", flush=True)

bp_src = torch.tensor(df[SRC_COL].map(src_to_idx).values, dtype=torch.long)
bp_dst = torch.tensor(df[DST_COL].map(dst_to_idx).values, dtype=torch.long)
bp_edge_index = torch.stack([bp_src, bp_dst], dim=0)

bp_node_features = torch.zeros(num_bp, CANONICAL_DIM)
bp_counts        = torch.zeros(num_bp, 1)

bp_node_features.index_add_(0, bp_src, flow_features)
bp_node_features.index_add_(0, bp_dst, flow_features)
bp_counts.index_add_(0, bp_src, ones)
bp_counts.index_add_(0, bp_dst, ones)
bp_node_features = bp_node_features / bp_counts.clamp(min=1)

torch.save({
    'node_features':       bp_node_features,
    'edge_index':          bp_edge_index,
    'num_nodes':           num_bp,
    'num_src':             num_src,
    'num_dst':             num_dst,
    'num_edges':           len(df),
    'canonical_dim':       CANONICAL_DIM,
    'edge_features_file':  f'{OUT_PREFIX}_edge_features.npy',
    'edge_labels_file':    f'{OUT_PREFIX}_edge_labels.npy',
    'graph_type':          'bipartite',
    'node_type':           'mac',
    'dataset':             DATASET,
}, f'{OUT_PREFIX}_bipartite_graph.pt')
print(f"Saved {OUT_PREFIX}_bipartite_graph.pt  |  "
      f"Nodes: {num_bp}  Edges: {len(df)}", flush=True)

print(f"\nAll three graphs saved. Feature dim = {CANONICAL_DIM} (canonical).")
