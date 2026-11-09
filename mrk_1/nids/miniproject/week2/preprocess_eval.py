"""
preprocess_nf.py — NF-V2 dataset graph builder (canonical schema, large-scale stable)

Processes NF-UNSW-NB15-V2, NF-ToN-IoT-V2, NF-CSE-CIC-IDS2018-V2.
All outputs have exactly CANONICAL_DIM (45) node and edge features,
matching any model trained on canonical-schema UNSW graphs and vice versa.

Large tensors (edge_features, edge_labels) saved as .npy to avoid
torch.save memory crashes on 10M+ flows.
"""

import os
import pandas as pd
import numpy as np
import torch
from feature_schema import (
    build_canonical_features,
    verify_canonical,
    CANONICAL_DIM,
    NF_COL_MAP,
)

torch.manual_seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
SRC_COL   = 'L4_SRC_PORT'
DST_COL   = 'L4_DST_PORT'
LABEL_COL = 'Label'

# Only load cols we actually need (saves memory on large parquets)
_ALL_NF_NATIVE = list(set(NF_COL_MAP.values()))

DATASETS = {
    # 'nf_unsw': 'NF-UNSW-NB15-V2.parquet',
    # 'nf_ton':  'NF-ToN-IoT-V2.parquet',
    # 'nf_cic':  'NF-CSE-CIC-IDS2018-V2.parquet',
    'nf_bot':  'NF-BoT-IoT-V2.parquet'
}

# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
for prefix, filepath in DATASETS.items():
    if not os.path.exists(filepath):
        print(f"Skipping {filepath} — file not found", flush=True)
        continue

    print(f"\n{'='*60}", flush=True)
    print(f"Processing {prefix}  ({filepath})", flush=True)

    # ── LOAD (only the columns we need) ──────────────────────────
    load_cols = [c for c in _ALL_NF_NATIVE + [SRC_COL, DST_COL, LABEL_COL]
                 if True]  # filter happens inside parquet read
    df = pd.read_parquet(filepath)   # read all; parquet is columnar so still fast

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    print(f"Flows: {len(df)}", flush=True)
    print(f"Class balance: {(df[LABEL_COL]==0).sum()} benign / "
          f"{(df[LABEL_COL]==1).sum()} attack", flush=True)

    # ── CANONICAL FLOW FEATURES  [N, 45] ─────────────────────────
    print("Building canonical flow features...", flush=True)
    flow_np = build_canonical_features(df, NF_COL_MAP)
    verify_canonical(flow_np, prefix)

    flow_features = torch.from_numpy(flow_np)
    flow_labels   = torch.from_numpy(df[LABEL_COL].to_numpy(dtype=np.int64))

    # ── PORT ENCODING ─────────────────────────────────────────────
    src_codes, _ = pd.factorize(df[SRC_COL])
    dst_codes, _ = pd.factorize(df[DST_COL])

    # Re-index dst so it doesn't collide with src in the unified graph
    num_src_unique = int(src_codes.max()) + 1
    num_dst_unique = int(dst_codes.max()) + 1
    # For the non-bipartite graph we want a shared port space:
    # combine both factorizations into one global mapping
    all_ports   = pd.concat([df[SRC_COL], df[DST_COL]]).unique()
    port_to_idx = {p: i for i, p in enumerate(all_ports)}
    num_ports   = len(all_ports)

    src_ids = torch.tensor([port_to_idx[p] for p in df[SRC_COL]], dtype=torch.long)
    dst_ids = torch.tensor([port_to_idx[p] for p in df[DST_COL]], dtype=torch.long)
    edge_index = torch.stack([src_ids, dst_ids], dim=0)

    print(f"Unique ports (shared): {num_ports}", flush=True)

    # ── NODE FEATURES  [num_ports, 45] ───────────────────────────
    node_features = torch.zeros((num_ports, CANONICAL_DIM), dtype=torch.float32)
    node_counts   = torch.zeros((num_ports, 1),             dtype=torch.float32)
    ones          = torch.ones((len(df), 1),                dtype=torch.float32)

    node_features.index_add_(0, src_ids, flow_features)
    node_features.index_add_(0, dst_ids, flow_features)
    node_counts.index_add_(0, src_ids, ones)
    node_counts.index_add_(0, dst_ids, ones)
    node_features = node_features / node_counts.clamp(min=1)

    # ── NODE LABELS ───────────────────────────────────────────────
    node_labels = torch.zeros(num_ports, dtype=torch.long)
    attack_mask = flow_labels == 1
    node_labels.index_put_((src_ids[attack_mask],),
                           torch.ones(attack_mask.sum(), dtype=torch.long))
    node_labels.index_put_((dst_ids[attack_mask],),
                           torch.ones(attack_mask.sum(), dtype=torch.long))

    # ── SAVE LARGE EDGE TENSORS (chunked memmap — safe for 5GB+ arrays) ──
    def save_large(path, arr, dtype, chunk=1_000_000):
        """Write arr to a .npy-compatible memmap in chunks to avoid OSError
        on systems with a ~512MB single-write limit (e.g. some macOS tmp FSes)."""
        fp = np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=arr.shape)
        for start in range(0, len(arr), chunk):
            fp[start:start + chunk] = arr[start:start + chunk]
        fp.flush()
        del fp
        print(f"  Wrote {path}  shape={arr.shape}", flush=True)

    save_large(f'{prefix}_edge_features.npy', flow_np,              np.float32)
    save_large(f'{prefix}_edge_labels.npy',   flow_labels.numpy(),  np.int64)
    print(f"Saved {prefix}_edge_features.npy / _edge_labels.npy", flush=True)

    # ── SAVE NODE GRAPH ───────────────────────────────────────────
    torch.save({
        'node_features': node_features,     # [num_ports, 45]
        'node_labels':   node_labels,
        'edge_index':    torch.cat([edge_index, edge_index.flip(0)], dim=1),
        'num_nodes':     num_ports,
        'canonical_dim': CANONICAL_DIM,
        'graph_type':    'node',
        'dataset':       prefix,
    }, f'{prefix}_node_graph.pt')
    print(f"Saved {prefix}_node_graph.pt", flush=True)

    # ── SAVE EDGE GRAPH ───────────────────────────────────────────
    torch.save({
        'node_features':      node_features,    # [num_ports, 45]
        'edge_index':         edge_index,
        'num_nodes':          num_ports,
        'num_edges':          len(df),
        'canonical_dim':      CANONICAL_DIM,
        'edge_features_file': f'{prefix}_edge_features.npy',
        'edge_labels_file':   f'{prefix}_edge_labels.npy',
        'graph_type':         'edge',
        'dataset':            prefix,
    }, f'{prefix}_edge_graph.pt')
    print(f"Saved {prefix}_edge_graph.pt", flush=True)

    # ── BIPARTITE GRAPH ───────────────────────────────────────────
    # src-port nodes: 0 .. num_src-1
    # dst-port nodes: num_src .. num_src+num_dst-1
    src_uniq   = df[SRC_COL].unique()
    dst_uniq   = df[DST_COL].unique()
    bp_src_map = {p: i            for i, p in enumerate(src_uniq)}
    bp_dst_map = {p: len(src_uniq) + i for i, p in enumerate(dst_uniq)}
    num_src_bp = len(src_uniq)
    num_dst_bp = len(dst_uniq)
    num_bp     = num_src_bp + num_dst_bp

    bp_src = torch.tensor([bp_src_map[p] for p in df[SRC_COL]], dtype=torch.long)
    bp_dst = torch.tensor([bp_dst_map[p] for p in df[DST_COL]], dtype=torch.long)
    bp_edge_index = torch.stack([bp_src, bp_dst], dim=0)

    bp_node_features = torch.zeros((num_bp, CANONICAL_DIM), dtype=torch.float32)
    bp_counts        = torch.zeros((num_bp, 1),             dtype=torch.float32)

    bp_node_features.index_add_(0, bp_src, flow_features)
    bp_node_features.index_add_(0, bp_dst, flow_features)
    bp_counts.index_add_(0, bp_src, ones)
    bp_counts.index_add_(0, bp_dst, ones)
    bp_node_features = bp_node_features / bp_counts.clamp(min=1)

    print(f"Bipartite: {num_src_bp} src + {num_dst_bp} dst = {num_bp} nodes", flush=True)

    torch.save({
        'node_features':      bp_node_features,    # [num_bp, 45]
        'edge_index':         bp_edge_index,
        'num_nodes':          num_bp,
        'num_src':            num_src_bp,
        'num_dst':            num_dst_bp,
        'num_edges':          len(df),
        'canonical_dim':      CANONICAL_DIM,
        'edge_features_file': f'{prefix}_edge_features.npy',
        'edge_labels_file':   f'{prefix}_edge_labels.npy',
        'graph_type':         'bipartite',
        'dataset':            prefix,
    }, f'{prefix}_bipartite_graph.pt')
    print(f"Saved {prefix}_bipartite_graph.pt", flush=True)

    # Free memory before next dataset
    del df, flow_np, flow_features, flow_labels
    del node_features, node_counts, bp_node_features, bp_counts

print("\nDONE — all NF datasets processed.")
print(f"All graphs have canonical_dim = {CANONICAL_DIM} features.")
