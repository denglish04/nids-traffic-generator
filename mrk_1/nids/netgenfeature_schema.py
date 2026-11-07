"""
netgenfeature_schema.py — Canonical feature schema (original 45-slot layout)
plus the NETGEN (NFStream-style CSV) column map, PLUS 8 new slots (45-52)
and UNIFIED_SESSION_COL_MAP for unified_sessions_labeled.csv (sessions that
cover both L3 flow traffic and L2 ARP traffic, from build_unified_sessions.py).

Self-contained: contains CANONICAL_FEATURES, UNSW/NF maps, NETGEN_COL_MAP,
UNIFIED_SESSION_COL_MAP, add_netgen_derived, build_canonical_features and
verify_canonical.
Do NOT reorder CANONICAL_FEATURES after training -- the new slots are
APPENDED at the end (45-52) for exactly this reason: existing checkpoints
trained against CANONICAL_DIM=45 read the first 45 columns the same way
they always did; only CANONICAL_DIM itself changes, from 45 to 53.
"""

import numpy as np

CANONICAL_FEATURES = [
    # Flow volume
    "bytes_in", "bytes_out", "pkts_in", "pkts_out",                      # 0-3
    # Flow timing
    "duration", "duration_in", "duration_out",                           # 4-6
    # Throughput / load
    "load_in", "load_out", "bytes_per_sec_in", "bytes_per_sec_out",      # 7-10
    # Packet size
    "mean_pkt_sz_in", "mean_pkt_sz_out", "min_pkt_len", "max_pkt_len",   # 11-14
    "longest_pkt", "shortest_pkt",                                       # 15-16
    # TTL
    "ttl_in", "ttl_out",                                                 # 17-18
    # Loss / retransmissions
    "loss_in", "loss_out", "retrans_bytes_in", "retrans_bytes_out",      # 19-22
    # TCP
    "tcp_flags", "tcp_flags_client", "tcp_flags_server",                 # 23-25
    "win_in", "win_out", "tcp_rtt", "syn_ack", "ack_dat",                # 26-30
    # Jitter / inter-packet timing
    "jit_in", "jit_out", "intpkt_in", "intpkt_out",                      # 31-34
    # Protocol
    "protocol", "l7_proto",                                              # 35-36
    # Packet-size histogram
    "pkts_0_128", "pkts_128_256", "pkts_256_512",                        # 37-39
    "pkts_512_1024", "pkts_1024_1514",                                   # 40-41
    # Connection-level context
    "ct_state_ttl", "ct_srv_src", "ct_srv_dst",                          # 42-44

    # ── NEW: L2/combined-traffic slots (unified_sessions_labeled.csv) ──────
    # These exist because a unified session (see build_unified_sessions.py)
    # covers BOTH IP flows and ARP claims in one table, and ARP has no flow
    # 5-tuple, no directional byte/packet split, no TCP/ports -- these slots
    # are what actually distinguishes an ARP session from a flow session and
    # from each other, instead of every ARP row landing on an identical
    # all-zero vector (the bug this whole patch exists to avoid).
    "is_arp",                     # 45 -- 1.0 if this session is ARP traffic, else 0.0
    "has_ip_layer",                # 46 -- 1.0 if this session carries an IP layer at all
    "arp_request_frac",            # 47 -- fraction of this session's packets that were ARP requests
    "arp_reply_frac",              # 48 -- fraction that were ARP replies (the spoofed-claim case)
    "total_bytes",                 # 49 -- combined (not directional) byte count for the session
    "total_pkts",                  # 50 -- combined packet count
    "bytes_per_sec",               # 51 -- combined throughput (session-level, not per-direction)
    "pkts_per_sec",                # 52 -- combined packet rate -- this is what captures an
                                    #        `arpspoof -r 2` session's repeated-claim cadence
]

CANONICAL_DIM = len(CANONICAL_FEATURES)   # 53
assert CANONICAL_DIM == 53

UNSW_COL_MAP = {
    "bytes_in": "sbytes", "bytes_out": "dbytes",
    "pkts_in": "spkts", "pkts_out": "dpkts",
    "duration": "dur",
    "load_in": "sload", "load_out": "dload",
    "mean_pkt_sz_in": "smeansz", "mean_pkt_sz_out": "dmeansz",
    "ttl_in": "sttl", "ttl_out": "dttl",
    "loss_in": "sloss", "loss_out": "dloss",
    "win_in": "swin", "win_out": "dwin",
    "tcp_rtt": "tcprtt", "syn_ack": "synack", "ack_dat": "ackdat",
    "jit_in": "sjit", "jit_out": "djit",
    "intpkt_in": "sintpkt", "intpkt_out": "dintpkt",
    "ct_state_ttl": "ct_state_ttl", "ct_srv_src": "ct_srv_src",
    "ct_srv_dst": "ct_srv_dst",
}

NF_COL_MAP = {
    "bytes_in": "IN_BYTES", "bytes_out": "OUT_BYTES",
    "pkts_in": "IN_PKTS", "pkts_out": "OUT_PKTS",
    "duration": "FLOW_DURATION_MILLISECONDS",
    "duration_in": "DURATION_IN", "duration_out": "DURATION_OUT",
    "load_in": "SRC_TO_DST_AVG_THROUGHPUT",
    "load_out": "DST_TO_SRC_AVG_THROUGHPUT",
    "bytes_per_sec_in": "SRC_TO_DST_SECOND_BYTES",
    "bytes_per_sec_out": "DST_TO_SRC_SECOND_BYTES",
    "min_pkt_len": "MIN_IP_PKT_LEN", "max_pkt_len": "MAX_IP_PKT_LEN",
    "longest_pkt": "LONGEST_FLOW_PKT", "shortest_pkt": "SHORTEST_FLOW_PKT",
    "ttl_in": "MIN_TTL", "ttl_out": "MAX_TTL",
    "loss_in": "RETRANSMITTED_IN_PKTS", "loss_out": "RETRANSMITTED_OUT_PKTS",
    "retrans_bytes_in": "RETRANSMITTED_IN_BYTES",
    "retrans_bytes_out": "RETRANSMITTED_OUT_BYTES",
    "tcp_flags": "TCP_FLAGS", "tcp_flags_client": "CLIENT_TCP_FLAGS",
    "tcp_flags_server": "SERVER_TCP_FLAGS",
    "win_in": "TCP_WIN_MAX_IN", "win_out": "TCP_WIN_MAX_OUT",
    "protocol": "PROTOCOL", "l7_proto": "L7_PROTO",
    "pkts_0_128": "NUM_PKTS_UP_TO_128_BYTES",
    "pkts_128_256": "NUM_PKTS_128_TO_256_BYTES",
    "pkts_256_512": "NUM_PKTS_256_TO_512_BYTES",
    "pkts_512_1024": "NUM_PKTS_512_TO_1024_BYTES",
    "pkts_1024_1514": "NUM_PKTS_1024_TO_1514_BYTES",
}

# ─────────────────────────────────────────────────────────────────────────────
# NETGEN (NFStream-style CSV) -- legacy, flow-only (flows_labeled.csv)
#   Run add_netgen_derived(df) before build_canonical_features(df, NETGEN_COL_MAP)
# ─────────────────────────────────────────────────────────────────────────────
NETGEN_COL_MAP = {
    "bytes_in":          "src2dst_bytes",
    "bytes_out":         "dst2src_bytes",
    "pkts_in":           "src2dst_packets",
    "pkts_out":          "dst2src_packets",
    "duration":          "bidirectional_duration_ms",
    "duration_in":       "src2dst_duration_ms",
    "duration_out":      "dst2src_duration_ms",
    "load_in":           "_load_in",
    "load_out":          "_load_out",
    "bytes_per_sec_in":  "_bytes_per_sec_in",
    "bytes_per_sec_out": "_bytes_per_sec_out",
    "mean_pkt_sz_in":    "src2dst_mean_ps",
    "mean_pkt_sz_out":   "dst2src_mean_ps",
    "min_pkt_len":       "bidirectional_min_ps",
    "max_pkt_len":       "bidirectional_max_ps",
    "longest_pkt":       "bidirectional_max_ps",
    "shortest_pkt":      "bidirectional_min_ps",
    "jit_in":            "src2dst_stddev_piat_ms",
    "jit_out":           "dst2src_stddev_piat_ms",
    "intpkt_in":         "src2dst_mean_piat_ms",
    "intpkt_out":        "dst2src_mean_piat_ms",
    "protocol":          "protocol",
    "l7_proto":          "_l7_proto",
}
# Zero-padded (not in CSV): ttl_*, loss_*, retrans_bytes_*, tcp_flags*, win_*,
# tcp_rtt, syn_ack, ack_dat, pkts_* histogram, ct_*


def add_netgen_derived(df):
    """Add the underscore-prefixed helper columns NETGEN_COL_MAP refers to."""
    eps = 1e-3  # ms floor to avoid division by zero
    for d, b in (("in", "src2dst"), ("out", "dst2src")):
        secs = df[f"{b}_duration_ms"].clip(lower=eps) / 1000.0
        bps = df[f"{b}_bytes"] / secs
        df[f"_bytes_per_sec_{d}"] = bps
        df[f"_load_{d}"] = bps * 8.0
    # Arbitrary integer code (sorted for determinism); weak signal, not
    # comparable to NetFlow L7_PROTO ids.
    app = df["application_name"].astype(str)
    codes = {a: i for i, a in enumerate(sorted(app.unique()))}
    df["_l7_proto"] = app.map(codes).astype(float)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# UNIFIED SESSIONS (build_unified_sessions.py output: unified_sessions_labeled.csv)
#   Covers BOTH L3 flow sessions and L2 ARP sessions in one table/schema.
#   No add_*_derived() needed -- is_arp_request_frac/arp_reply_frac are
#   computed directly below from columns the session builder already emits.
#
#   FIDELITY NOTE: only `duration` and `protocol` map onto the ORIGINAL 45
#   flow-oriented slots below -- everything else flow-specific (directional
#   bytes_in/out, pkts_in/out, TCP flags, window, RTT, jitter, packet-size
#   histogram, ct_*) is intentionally left UNMAPPED (zero) here, because
#   unified_sessions_labeled.csv doesn't currently track per-direction stats
#   or TCP-level detail -- it was built for breadth (every layer, one table)
#   over depth (per-flow richness). If that richness matters later, extend
#   build_unified_sessions.py's session aggregation (direction-aware
#   byte/packet counts, TCP flag OR-reduction, inter-arrival stats for
#   jitter/RTT) rather than trying to fake it here.
# ─────────────────────────────────────────────────────────────────────────────
UNIFIED_SESSION_COL_MAP = {
    "duration":  "duration_s",   # seconds, not ms like NETGEN_COL_MAP -- z-scoring
                                   # strips absolute units, so this is fine as-is
    "protocol":  "proto",         # IP protocol number as a string ('6','17','1', or
                                   # NaN/'L2' for non-IP traffic -- see note below)

    "is_arp":            "is_arp",
    "has_ip_layer":       "has_ip_layer",
    "total_bytes":        "byte_count",
    "total_pkts":         "packet_count",
    "bytes_per_sec":      "bytes_per_s",
    "pkts_per_sec":       "packets_per_s",
    # arp_request_frac / arp_reply_frac are NOT in this map -- they need a
    # division (arp_request_count / packet_count) that build_canonical_features()
    # can't express as a straight column lookup. Call
    # add_unified_session_derived(df) first, same pattern as
    # add_netgen_derived() for the legacy NETGEN map.
}


def add_unified_session_derived(df):
    """Add the ratio columns UNIFIED_SESSION_COL_MAP's arp_request_frac/
    arp_reply_frac slots need -- same pattern as add_netgen_derived().

    Also normalizes `proto`: build_unified_sessions.py writes the literal
    string 'L2' into ip_proto for non-IP (ARP) sessions (see build_flow_keys
    in that script), which is not a real IP protocol number. Coerced to NaN
    here so it z-scores as "missing" rather than polluting the protocol
    column with a non-numeric sentinel value.
    """
    eps = 1  # packet-count floor to avoid division by zero on an empty session
    pkts = df["packet_count"].clip(lower=eps)
    df["_arp_request_frac"] = df["arp_request_count"] / pkts
    df["_arp_reply_frac"] = df["arp_reply_count"] / pkts

    import pandas as pd
    df["proto"] = pd.to_numeric(df["proto"], errors="coerce")

    return df


# arp_request_frac/arp_reply_frac point at the derived columns, not the raw
# ones -- added here (after add_unified_session_derived is defined) rather
# than inline above so the function is already in scope if anyone imports
# UNIFIED_SESSION_COL_MAP and add_unified_session_derived together and
# wonders why these two keys were "missing" from the literal dict above.
UNIFIED_SESSION_COL_MAP["arp_request_frac"] = "_arp_request_frac"
UNIFIED_SESSION_COL_MAP["arp_reply_frac"] = "_arp_reply_frac"


# ─────────────────────────────────────────────────────────────────────────────
# CORE FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def build_canonical_features(df, col_map: dict) -> np.ndarray:
    """[len(df), CANONICAL_DIM] float32, z-scored per column; unmapped slots = 0.

    NOTE (flagged for the caller's planned patch, not fixed here): this
    z-scores each slot using mean()/std() over WHATEVER rows are passed in
    one call. If flow rows and ARP rows go through together, the zeros one
    row-type contributes to the other's slots will skew that slot's mean/std
    for the rows where it's actually meaningful. Scoping normalization to
    only the rows where each slot structurally applies (e.g. using
    has_ip_layer to mask which rows count toward bytes_in's mean/std) is the
    fix -- noted here as context for that patch, not applied in this file.
    """
    N = len(df)
    out = np.zeros((N, CANONICAL_DIM), dtype=np.float32)

    for canonical_idx, canonical_name in enumerate(CANONICAL_FEATURES):
        native_col = col_map.get(canonical_name)
        if native_col is None:
            continue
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

    return out


def verify_canonical(features: np.ndarray, label: str = "") -> None:
    tag = f"[{label}] " if label else ""
    print(f"  {tag}Canonical features: shape={features.shape}  "
          f"min={features.min():.3f}  max={features.max():.3f}  "
          f"nan={np.isnan(features).sum()}", flush=True)
    assert features.shape[1] == CANONICAL_DIM, \
        f"Shape mismatch! Expected {CANONICAL_DIM} cols, got {features.shape[1]}"