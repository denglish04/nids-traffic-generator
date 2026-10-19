"""
feature_schema.py — Canonical feature schema for cross-dataset model transfer.

ALL preprocessors import from here. The model always sees exactly
CANONICAL_DIM node features and CANONICAL_DIM edge features, regardless
of which dataset is being processed.

How it works:
  - CANONICAL_FEATURES is the master ordered list of 45 logical features.
  - Each dataset maps its native column names to these canonical slots.
  - Missing slots are zero-padded.
  - Output is always shape [N, 45].
"""

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# CANONICAL FEATURE LIST  (order matters — do not reorder after training)
# ─────────────────────────────────────────────────────────────────────────────
CANONICAL_FEATURES = [
    # ── Flow volume ──────────────────────────────────────────────────────────
    "bytes_in",          # 0  UNSW: sbytes       NF: IN_BYTES
    "bytes_out",         # 1  UNSW: dbytes       NF: OUT_BYTES
    "pkts_in",           # 2  UNSW: spkts        NF: IN_PKTS
    "pkts_out",          # 3  UNSW: dpkts        NF: OUT_PKTS

    # ── Flow timing ──────────────────────────────────────────────────────────
    "duration",          # 4  UNSW: dur          NF: FLOW_DURATION_MILLISECONDS
    "duration_in",       # 5  UNSW: —            NF: DURATION_IN
    "duration_out",      # 6  UNSW: —            NF: DURATION_OUT

    # ── Throughput / load ────────────────────────────────────────────────────
    "load_in",           # 7  UNSW: sload        NF: SRC_TO_DST_AVG_THROUGHPUT
    "load_out",          # 8  UNSW: dload        NF: DST_TO_SRC_AVG_THROUGHPUT
    "bytes_per_sec_in",  # 9  UNSW: —            NF: SRC_TO_DST_SECOND_BYTES
    "bytes_per_sec_out", # 10 UNSW: —            NF: DST_TO_SRC_SECOND_BYTES

    # ── Packet size ───────────────────────────────────────────────────────────
    "mean_pkt_sz_in",    # 11 UNSW: smeansz      NF: —
    "mean_pkt_sz_out",   # 12 UNSW: dmeansz      NF: —
    "min_pkt_len",       # 13 UNSW: —            NF: MIN_IP_PKT_LEN
    "max_pkt_len",       # 14 UNSW: —            NF: MAX_IP_PKT_LEN
    "longest_pkt",       # 15 UNSW: —            NF: LONGEST_FLOW_PKT
    "shortest_pkt",      # 16 UNSW: —            NF: SHORTEST_FLOW_PKT

    # ── TTL ───────────────────────────────────────────────────────────────────
    "ttl_in",            # 17 UNSW: sttl         NF: MIN_TTL
    "ttl_out",           # 18 UNSW: dttl         NF: MAX_TTL

    # ── Loss / retransmissions ────────────────────────────────────────────────
    "loss_in",           # 19 UNSW: sloss        NF: RETRANSMITTED_IN_PKTS
    "loss_out",          # 20 UNSW: dloss        NF: RETRANSMITTED_OUT_PKTS
    "retrans_bytes_in",  # 21 UNSW: —            NF: RETRANSMITTED_IN_BYTES
    "retrans_bytes_out", # 22 UNSW: —            NF: RETRANSMITTED_OUT_BYTES

    # ── TCP ───────────────────────────────────────────────────────────────────
    "tcp_flags",         # 23 UNSW: —            NF: TCP_FLAGS
    "tcp_flags_client",  # 24 UNSW: —            NF: CLIENT_TCP_FLAGS
    "tcp_flags_server",  # 25 UNSW: —            NF: SERVER_TCP_FLAGS
    "win_in",            # 26 UNSW: swin         NF: TCP_WIN_MAX_IN
    "win_out",           # 27 UNSW: dwin         NF: TCP_WIN_MAX_OUT
    "tcp_rtt",           # 28 UNSW: tcprtt       NF: —
    "syn_ack",           # 29 UNSW: synack       NF: —
    "ack_dat",           # 30 UNSW: ackdat       NF: —

    # ── Jitter / inter-packet timing ─────────────────────────────────────────
    "jit_in",            # 31 UNSW: sjit         NF: —
    "jit_out",           # 32 UNSW: djit         NF: —
    "intpkt_in",         # 33 UNSW: sintpkt      NF: —
    "intpkt_out",        # 34 UNSW: dintpkt      NF: —

    # ── Protocol ─────────────────────────────────────────────────────────────
    "protocol",          # 35 UNSW: —            NF: PROTOCOL
    "l7_proto",          # 36 UNSW: —            NF: L7_PROTO

    # ── Packet-size histogram (NF only, zero for UNSW) ───────────────────────
    "pkts_0_128",        # 37 UNSW: —            NF: NUM_PKTS_UP_TO_128_BYTES
    "pkts_128_256",      # 38 UNSW: —            NF: NUM_PKTS_128_TO_256_BYTES
    "pkts_256_512",      # 39 UNSW: —            NF: NUM_PKTS_256_TO_512_BYTES
    "pkts_512_1024",     # 40 UNSW: —            NF: NUM_PKTS_512_TO_1024_BYTES
    "pkts_1024_1514",    # 41 UNSW: —            NF: NUM_PKTS_1024_TO_1514_BYTES

    # ── Connection-level context (UNSW only, zero for NF) ────────────────────
    "ct_state_ttl",      # 42 UNSW: ct_state_ttl NF: —
    "ct_srv_src",        # 43 UNSW: ct_srv_src   NF: —
    "ct_srv_dst",        # 44 UNSW: ct_srv_dst   NF: —
]

CANONICAL_DIM = len(CANONICAL_FEATURES)   # 45


# ─────────────────────────────────────────────────────────────────────────────
# DATASET COLUMN MAPS
#   key   = canonical feature name (from CANONICAL_FEATURES)
#   value = native column name in that dataset's DataFrame
# ─────────────────────────────────────────────────────────────────────────────

UNSW_COL_MAP = {
    "bytes_in":        "sbytes",
    "bytes_out":       "dbytes",
    "pkts_in":         "spkts",
    "pkts_out":        "dpkts",
    "duration":        "dur",
    "load_in":         "sload",
    "load_out":        "dload",
    "mean_pkt_sz_in":  "smeansz",
    "mean_pkt_sz_out": "dmeansz",
    "ttl_in":          "sttl",
    "ttl_out":         "dttl",
    "loss_in":         "sloss",
    "loss_out":        "dloss",
    "win_in":          "swin",
    "win_out":         "dwin",
    "tcp_rtt":         "tcprtt",
    "syn_ack":         "synack",
    "ack_dat":         "ackdat",
    "jit_in":          "sjit",
    "jit_out":         "djit",
    "intpkt_in":       "sintpkt",
    "intpkt_out":      "dintpkt",
    "ct_state_ttl":    "ct_state_ttl",
    "ct_srv_src":      "ct_srv_src",
    "ct_srv_dst":      "ct_srv_dst",
}

NF_COL_MAP = {
    "bytes_in":          "IN_BYTES",
    "bytes_out":         "OUT_BYTES",
    "pkts_in":           "IN_PKTS",
    "pkts_out":          "OUT_PKTS",
    "duration":          "FLOW_DURATION_MILLISECONDS",
    "duration_in":       "DURATION_IN",
    "duration_out":      "DURATION_OUT",
    "load_in":           "SRC_TO_DST_AVG_THROUGHPUT",
    "load_out":          "DST_TO_SRC_AVG_THROUGHPUT",
    "bytes_per_sec_in":  "SRC_TO_DST_SECOND_BYTES",
    "bytes_per_sec_out": "DST_TO_SRC_SECOND_BYTES",
    "min_pkt_len":       "MIN_IP_PKT_LEN",
    "max_pkt_len":       "MAX_IP_PKT_LEN",
    "longest_pkt":       "LONGEST_FLOW_PKT",
    "shortest_pkt":      "SHORTEST_FLOW_PKT",
    "ttl_in":            "MIN_TTL",
    "ttl_out":           "MAX_TTL",
    "loss_in":           "RETRANSMITTED_IN_PKTS",
    "loss_out":          "RETRANSMITTED_OUT_PKTS",
    "retrans_bytes_in":  "RETRANSMITTED_IN_BYTES",
    "retrans_bytes_out": "RETRANSMITTED_OUT_BYTES",
    "tcp_flags":         "TCP_FLAGS",
    "tcp_flags_client":  "CLIENT_TCP_FLAGS",
    "tcp_flags_server":  "SERVER_TCP_FLAGS",
    "win_in":            "TCP_WIN_MAX_IN",
    "win_out":           "TCP_WIN_MAX_OUT",
    "protocol":          "PROTOCOL",
    "l7_proto":          "L7_PROTO",
    "pkts_0_128":        "NUM_PKTS_UP_TO_128_BYTES",
    "pkts_128_256":      "NUM_PKTS_128_TO_256_BYTES",
    "pkts_256_512":      "NUM_PKTS_256_TO_512_BYTES",
    "pkts_512_1024":     "NUM_PKTS_512_TO_1024_BYTES",
    "pkts_1024_1514":    "NUM_PKTS_1024_TO_1514_BYTES",
}


# ─────────────────────────────────────────────────────────────────────────────
# CORE FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def build_canonical_features(df, col_map: dict) -> np.ndarray:
    """
    Given a DataFrame and a column map, produce a float32 array of shape
    [len(df), CANONICAL_DIM] with z-score normalisation applied per column.

    Canonical slots not covered by col_map are left as 0.0.
    Any native column in col_map that is missing from df is also 0.0
    (with a warning printed once).
    """
    N = len(df)
    out = np.zeros((N, CANONICAL_DIM), dtype=np.float32)

    for canonical_idx, canonical_name in enumerate(CANONICAL_FEATURES):
        native_col = col_map.get(canonical_name)
        if native_col is None:
            continue                         # zero-pad — column not in this dataset
        if native_col not in df.columns:
            print(f"  [schema] WARNING: '{native_col}' not found in DataFrame, "
                  f"slot '{canonical_name}' will be zero.", flush=True)
            continue

        col_data = df[native_col].to_numpy(dtype=np.float32)
        col_data = np.nan_to_num(col_data, nan=0.0, posinf=0.0, neginf=0.0)
        col_data = np.clip(col_data, -1e9, 1e9)

        mean = col_data.mean()
        std  = col_data.std() + 1e-8
        out[:, canonical_idx] = (col_data - mean) / std

    return out   # [N, 45]


def verify_canonical(features: np.ndarray, label: str = "") -> None:
    """Print a quick sanity check on the canonical feature matrix."""
    tag = f"[{label}] " if label else ""
    print(f"  {tag}Canonical features: shape={features.shape}  "
          f"min={features.min():.3f}  max={features.max():.3f}  "
          f"nan={np.isnan(features).sum()}", flush=True)
    assert features.shape[1] == CANONICAL_DIM, \
        f"Shape mismatch! Expected {CANONICAL_DIM} cols, got {features.shape[1]}"
