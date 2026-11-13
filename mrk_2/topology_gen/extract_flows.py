"""
extract_flows.py - flow-level feature extraction (replaces the per-host,
per-window aggregates from extract_features.py).

One output row = one unidirectional flow inside one time window:
    key = (window_id, src_ip, dst_ip, src_port, dst_port, proto)

Rows keep the endpoint identities, so they can be turned into graphs
(see flow_graphs.py) and rule-based defenders can aggregate per source.

Same call shape as extract_features.extract:
    rows = extract_flows.extract(pcap_path, window, only_src={h.IP()})
The caller adds row['label'] afterwards.

Windows start at the first packet of the (filtered) capture. A capture
rarely ends on a window boundary, so the leftover tail is NOT emitted as a
short window (its per-window counts would be artificially low and look
like evasion). Instead the tail is folded into the last full window, and
every row's 'window_s' holds that window's real length in seconds, so
rates (packets / window_s) stay correct.
"""

from scapy.all import IP, TCP, UDP, PcapReader

FIN, SYN, RST, PSH, ACK = 0x01, 0x02, 0x04, 0x08, 0x10

# Identity / bookkeeping columns (not model features).
ID_COLUMNS = ['window_id', 'window_s', 'src_ip', 'dst_ip',
              'src_port', 'dst_port', 'proto', 'start_time']

# Numeric per-flow features (use these for edge features / flow models).
FLOW_FEATURES = [
    'duration', 'fwd_packets', 'fwd_bytes',
    'mean_pkt_len', 'min_pkt_len', 'max_pkt_len', 'mean_iat',
    'syn_count', 'ack_count', 'fin_count', 'rst_count', 'psh_count',
    'is_tcp', 'is_udp',
]


def _read_packets(pcap_path, only_src):
    pkts = []
    with PcapReader(pcap_path) as reader:
        for pkt in reader:
            if IP not in pkt:
                continue
            ip = pkt[IP]
            if only_src and ip.src not in only_src:
                continue
            if TCP in pkt:
                proto, sport, dport = 'tcp', int(pkt[TCP].sport), int(pkt[TCP].dport)
                flags = int(pkt[TCP].flags)
            elif UDP in pkt:
                proto, sport, dport = 'udp', int(pkt[UDP].sport), int(pkt[UDP].dport)
                flags = 0
            else:
                proto, sport, dport, flags = 'other', 0, 0, 0
            length = int(ip.len) if ip.len else len(pkt)
            pkts.append((float(pkt.time), ip.src, ip.dst, proto, sport, dport, flags, length))
    pkts.sort(key=lambda p: p[0])
    return pkts


def extract(pcap_path, window, only_src=None):
    pkts = _read_packets(pcap_path, only_src)
    if not pkts:
        return []

    t0 = pkts[0][0]
    span = pkts[-1][0] - t0
    n_full = max(1, int(span // window))          # number of windows kept
    min_len = min(1.0, float(window))             # avoid divide-by-~0 rates
    window_len = {w: float(window) for w in range(n_full)}
    window_len[n_full - 1] = max(span - (n_full - 1) * window, min_len)

    flows = {}
    for t, src, dst, proto, sport, dport, flags, length in pkts:
        wid = min(int((t - t0) // window), n_full - 1)   # tail -> last window
        key = (wid, src, dst, sport, dport, proto)
        f = flows.get(key)
        if f is None:
            flows[key] = {
                'start': t, 'last': t, 'pkts': 1, 'bytes': length,
                'min_len': length, 'max_len': length, 'iat_sum': 0.0,
                'syn': int(bool(flags & SYN)), 'ack': int(bool(flags & ACK)),
                'fin': int(bool(flags & FIN)), 'rst': int(bool(flags & RST)),
                'psh': int(bool(flags & PSH)),
            }
        else:
            f['iat_sum'] += t - f['last']
            f['last'] = t
            f['pkts'] += 1
            f['bytes'] += length
            f['min_len'] = min(f['min_len'], length)
            f['max_len'] = max(f['max_len'], length)
            f['syn'] += int(bool(flags & SYN))
            f['ack'] += int(bool(flags & ACK))
            f['fin'] += int(bool(flags & FIN))
            f['rst'] += int(bool(flags & RST))
            f['psh'] += int(bool(flags & PSH))

    rows = []
    for (wid, src, dst, sport, dport, proto), f in sorted(
            flows.items(), key=lambda kv: kv[1]['start']):
        n = f['pkts']
        rows.append({
            'window_id': wid, 'window_s': window_len[wid],
            'src_ip': src, 'dst_ip': dst,
            'src_port': sport, 'dst_port': dport, 'proto': proto,
            'start_time': f['start'],
            'duration': f['last'] - f['start'],
            'fwd_packets': n, 'fwd_bytes': f['bytes'],
            'mean_pkt_len': f['bytes'] / n,
            'min_pkt_len': f['min_len'], 'max_pkt_len': f['max_len'],
            'mean_iat': f['iat_sum'] / (n - 1) if n > 1 else 0.0,
            'syn_count': f['syn'], 'ack_count': f['ack'],
            'fin_count': f['fin'], 'rst_count': f['rst'], 'psh_count': f['psh'],
            'is_tcp': int(proto == 'tcp'), 'is_udp': int(proto == 'udp'),
        })
    return rows