#!/usr/bin/env python3
"""
extract_features.py - Turn a pcap capture into labeled 7-feature rows.

Each distinct source IP seen in the pcap is treated as one "session" /
sample for the window the capture covers (nominally 5 seconds, passed
explicitly so packet_rate / byte_rate stay correct even if a round ran
slightly long or short).

Usable standalone:
  extract_features.py --pcap round.pcap --label PORT_SCAN \
      --window 5 --only-src 10.0.0.3,10.0.0.4 --out dataset.csv

Or imported (this is how dataset_topology.py uses it):
  rows = extract(pcap_path, window_s, only_src)
  append_csv(rows, label, out_path)
"""

import argparse
import csv
import os
from collections import defaultdict

from scapy.all import rdpcap, IP, TCP, UDP

FEATURE_COLUMNS = [
    'packet_rate', 'byte_rate', 'tcp_ratio', 'udp_ratio',
    'syn_ratio', 'unique_dst_ips', 'unique_dst_ports', 'label',
]


def extract(pcap_path, window_s, only_src=None):
    packets = rdpcap(pcap_path)
    by_src = defaultdict(list)

    for pkt in packets:
        if IP not in pkt:
            continue
        src = pkt[IP].src
        if only_src and src not in only_src:
            continue
        by_src[src].append(pkt)

    rows = []
    for src, pkts in by_src.items():
        n = len(pkts)
        if n == 0:
            continue
        total_bytes = sum(len(p) for p in pkts)
        n_tcp = sum(1 for p in pkts if TCP in p)
        n_udp = sum(1 for p in pkts if UDP in p)
        n_syn = sum(
            1 for p in pkts
            if TCP in p and (p[TCP].flags & 0x02) and not (p[TCP].flags & 0x10)
        )
        dst_ips = {p[IP].dst for p in pkts}
        dst_ports = set()
        for p in pkts:
            if TCP in p:
                dst_ports.add(p[TCP].dport)
            elif UDP in p:
                dst_ports.add(p[UDP].dport)

        rows.append({
            'packet_rate': n / window_s,
            'byte_rate': total_bytes / window_s,
            'tcp_ratio': n_tcp / n,
            'udp_ratio': n_udp / n,
            'syn_ratio': (n_syn / n_tcp) if n_tcp else 0.0,
            'unique_dst_ips': len(dst_ips),
            'unique_dst_ports': len(dst_ports),
        })
    return rows


def append_csv(rows, label, out_path):
    new_file = not os.path.exists(out_path)
    with open(out_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FEATURE_COLUMNS)
        if new_file:
            writer.writeheader()
        for r in rows:
            row = dict(r)
            row['label'] = label
            writer.writerow(row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pcap', required=True)
    p.add_argument('--label', required=True)
    p.add_argument('--window', type=float, default=5.0)
    p.add_argument('--only-src', default='', help='comma-separated src IPs to include')
    p.add_argument('--out', required=True)
    args = p.parse_args()

    only_src = set(x for x in args.only_src.split(',') if x) or None
    rows = extract(args.pcap, args.window, only_src)
    append_csv(rows, args.label, args.out)
    print(f'[extract] {args.pcap}: +{len(rows)} rows (label={args.label}) -> {args.out}')


if __name__ == '__main__':
    main()
