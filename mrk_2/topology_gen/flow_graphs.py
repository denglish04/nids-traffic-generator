"""
flow_graphs.py - turn flow rows (from extract_flows.py) into graph tensors
for the three GNN formulations. Output is plain numpy, so it drops into
PyTorch Geometric / DGL (torch.from_numpy(...)) without extra dependencies.

  build_edge_graph(rows)       homogeneous graph, nodes = IPs, edges = flows,
                               label per EDGE.
  build_node_graph(rows)       same topology, but nodes carry aggregated
                               host features (the old 7 window features,
                               rebuilt from flows) and the label is per NODE.
  build_bipartite_graph(rows)  left = source hosts, right = destination
                               services (dst_ip, dst_port, proto), edges =
                               flows, label per EDGE.

Pass one window (or one pull) of rows at a time; use group_by_window()
to split.
"""

from collections import defaultdict

import numpy as np

from extract_flows import FLOW_FEATURES

LABELS = ['NORMAL', 'PORT_SCAN', 'DOS_SYN_FLOOD', 'DNS_EXFILTRATION']
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}

NODE_FEATURES = ['packet_rate', 'byte_rate', 'tcp_ratio', 'udp_ratio',
                 'syn_ratio', 'unique_dst_ips', 'unique_dst_ports']
SERVICE_FEATURES = ['n_flows', 'n_sources', 'packets_in', 'syn_only_frac']


def group_by_window(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['window_id']].append(r)
    return dict(sorted(groups.items()))


def _edge_arrays(rows):
    attr = np.array([[float(r[c]) for c in FLOW_FEATURES] for r in rows],
                    dtype=np.float32).reshape(len(rows), len(FLOW_FEATURES))
    label = np.array([LABEL_TO_ID[r['label']] for r in rows], dtype=np.int64)
    return attr, label


def _host_features(rows, window_s):
    """Aggregate OUTGOING flows per source IP into the 7 node features."""
    by_src = defaultdict(list)
    for r in rows:
        by_src[r['src_ip']].append(r)
    feats = {}
    for ip, rs in by_src.items():
        pk = sum(r['fwd_packets'] for r in rs)
        by = sum(r['fwd_bytes'] for r in rs)
        tcp = sum(r['fwd_packets'] for r in rs if r['is_tcp'])
        udp = sum(r['fwd_packets'] for r in rs if r['is_udp'])
        syn = sum(r['syn_count'] for r in rs)
        feats[ip] = [
            pk / window_s, by / window_s,
            tcp / pk if pk else 0.0, udp / pk if pk else 0.0,
            syn / tcp if tcp else 0.0,
            len({r['dst_ip'] for r in rs}),
            len({r['dst_port'] for r in rs}),
        ]
    return feats


def _majority_label(rows):
    counts = defaultdict(int)
    for r in rows:
        counts[r['label']] += 1
    return max(counts, key=counts.get)


def build_edge_graph(rows):
    ips = sorted({r['src_ip'] for r in rows} | {r['dst_ip'] for r in rows})
    idx = {ip: i for i, ip in enumerate(ips)}
    edge_index = np.array([[idx[r['src_ip']] for r in rows],
                           [idx[r['dst_ip']] for r in rows]], dtype=np.int64)
    edge_attr, edge_label = _edge_arrays(rows)

    n = len(ips)
    out_deg = np.zeros(n, dtype=np.float32)
    in_deg = np.zeros(n, dtype=np.float32)
    np.add.at(out_deg, edge_index[0], 1)
    np.add.at(in_deg, edge_index[1], 1)

    return {'node_ips': ips, 'node_x': np.stack([out_deg, in_deg], axis=1),
            'edge_index': edge_index, 'edge_attr': edge_attr,
            'edge_label': edge_label}


def build_node_graph(rows):
    g = build_edge_graph(rows)
    window_s = rows[0]['window_s']
    feats = _host_features(rows, window_s)
    g['node_x'] = np.array(
        [feats.get(ip, [0.0] * len(NODE_FEATURES)) for ip in g['node_ips']],
        dtype=np.float32)

    by_src = defaultdict(list)
    for r in rows:
        by_src[r['src_ip']].append(r)
    g['node_label'] = np.array(
        [LABEL_TO_ID[_majority_label(by_src[ip])] if ip in by_src else 0
         for ip in g['node_ips']], dtype=np.int64)  # no outgoing flows -> NORMAL
    return g


def build_bipartite_graph(rows):
    srcs = sorted({r['src_ip'] for r in rows})
    services = sorted({(r['dst_ip'], r['dst_port'], r['proto']) for r in rows})
    s_idx = {ip: i for i, ip in enumerate(srcs)}
    v_idx = {sv: i for i, sv in enumerate(services)}

    edge_index = np.array(
        [[s_idx[r['src_ip']] for r in rows],
         [v_idx[(r['dst_ip'], r['dst_port'], r['proto'])] for r in rows]],
        dtype=np.int64)
    edge_attr, edge_label = _edge_arrays(rows)

    feats = _host_features(rows, rows[0]['window_s'])
    left_x = np.array([feats[ip] for ip in srcs], dtype=np.float32)

    by_sv = defaultdict(list)
    for r in rows:
        by_sv[(r['dst_ip'], r['dst_port'], r['proto'])].append(r)
    right_x = []
    for sv in services:
        rs = by_sv[sv]
        syn_only = sum(1 for r in rs if r['syn_count'] and not r['ack_count'])
        right_x.append([len(rs), len({r['src_ip'] for r in rs}),
                        sum(r['fwd_packets'] for r in rs), syn_only / len(rs)])

    return {'src_ips': srcs, 'services': services,
            'left_x': left_x, 'right_x': np.array(right_x, dtype=np.float32),
            'edge_index': edge_index,  # row 0: left idx, row 1: right idx
            'edge_attr': edge_attr, 'edge_label': edge_label}