#!/usr/bin/env python3
"""
build_unified_sessions.py

Replaces the NFStream-only flow pipeline with ONE extraction pass that
covers every frame in the pcap -- IP traffic and non-IP traffic (ARP today;
any future L2 attack, e.g. a MAC flood or VLAN hop, falls into the same
schema without a new pipeline). Output is a single labeled table, one row
per SESSION (a generalized "flow" concept that also covers non-IP traffic),
ready to build one homogeneous graph from -- no hetero split needed.

Usage:
    python3 build_unified_sessions.py \
        --pcap captures/mixed_capture.pcap \
        --groundtruth-dir netgen/groundtruth/attack_logs \
        --out unified_sessions_labeled.csv \
        --idle-timeout 60
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

TSHARK_FIELDS = [
    'frame.time_epoch', 'frame.len',
    'eth.src', 'eth.dst', 'eth.type',
    'ip.src', 'ip.dst', 'ip.proto',
    'tcp.srcport', 'tcp.dstport', 'udp.srcport', 'udp.dstport',
    'arp.opcode', 'arp.src.proto_ipv4', 'arp.dst.proto_ipv4',
]

# Added dhcp_spoof_log.txt to the ground truth targets
GROUND_TRUTH_FILENAMES = ['MHDDoS_log.txt', 'log_arpspoof.txt', 'dhcp_spoof_log.txt']


def extract_packets(pcap_path, out_csv):
    """Shell out to tshark for C-speed per-packet field extraction."""
    if not shutil.which('tshark'):
        sys.exit('tshark not found on PATH -- run: sudo apt install wireshark-common')

    cmd = ['tshark', '-r', pcap_path, '-T', 'fields']
    for f in TSHARK_FIELDS:
        cmd += ['-e', f]
    cmd += ['-E', 'header=y', '-E', 'separator=,', '-E', 'quote=d', '-E', 'occurrence=f']

    print(f'[extract] running tshark over {pcap_path}...')
    with open(out_csv, 'w') as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        sys.exit(f'[extract] tshark failed: {result.stderr.strip()}')
    print(f'[extract] wrote {out_csv} ({os.path.getsize(out_csv) / (1024*1024):.1f} MB)')


def load_and_clean(packets_csv):
    print(f'[clean] loading {packets_csv}...')
    df = pd.read_csv(packets_csv, dtype=str, keep_default_na=True, na_values=[''])
    print(f'[clean] {len(df)} raw packets loaded')

    df['timestamp'] = pd.to_datetime(df['frame.time_epoch'].astype(float), unit='s', utc=True)
    df['frame_len'] = df['frame.len'].astype('float32')

    df['src_port'] = df['tcp.srcport'].fillna(df['udp.srcport'])
    df['dst_port'] = df['tcp.dstport'].fillna(df['udp.dstport'])

    df['has_ip_layer'] = df['ip.src'].notna()
    df['is_arp'] = df['arp.opcode'].notna()
    df['is_arp_request'] = df['is_arp'] & (df['arp.opcode'] == '1')
    df['is_arp_reply'] = df['is_arp'] & (df['arp.opcode'] == '2')

    df = df.rename(columns={
        'eth.src': 'eth_src', 'eth.dst': 'eth_dst',
        'ip.src': 'ip_src', 'ip.dst': 'ip_dst', 'ip.proto': 'ip_proto',
        'arp.src.proto_ipv4': 'arp_src_ip', 'arp.dst.proto_ipv4': 'arp_dst_ip',
    })

    return df


def build_flow_keys(df):
    """Canonical (undirected) key per conversation, generalized across layers."""
    mac_lo = np.where(df['eth_src'] <= df['eth_dst'], df['eth_src'], df['eth_dst'])
    mac_hi = np.where(df['eth_src'] <= df['eth_dst'], df['eth_dst'], df['eth_src'])

    ip_a = df['ip_src'].fillna('')
    ip_b = df['ip_dst'].fillna('')
    ip_lo = np.where(ip_a <= ip_b, ip_a, ip_b)
    ip_hi = np.where(ip_a <= ip_b, ip_b, ip_a)

    port_a = df['src_port'].fillna('')
    port_b = df['dst_port'].fillna('')
    port_lo = np.where(port_a <= port_b, port_a, port_b)
    port_hi = np.where(port_a <= port_b, port_b, port_a)

    proto = df['ip_proto'].fillna('L2')

    df['flow_key'] = (
        mac_lo + '|' + mac_hi + '|' +
        ip_lo + '|' + ip_hi + '|' +
        proto + '|' +
        port_lo + '|' + port_hi
    )
    return df


def build_sessions(df, idle_timeout_s):
    print(f'[session] grouping into sessions (idle timeout {idle_timeout_s}s)...')
    df = df.sort_values(['flow_key', 'timestamp']).reset_index(drop=True)

    delta = df.groupby('flow_key')['timestamp'].diff().dt.total_seconds()
    new_session = delta.isna() | (delta > idle_timeout_s)
    df['local_session_id'] = new_session.groupby(df['flow_key']).cumsum()
    df['session_key'] = df['flow_key'] + '#' + df['local_session_id'].astype(str)

    agg = df.groupby('session_key').agg(
        start=('timestamp', 'min'),
        end=('timestamp', 'max'),
        packet_count=('timestamp', 'size'),
        byte_count=('frame_len', 'sum'),
        src_mac=('eth_src', 'first'),
        dst_mac=('eth_dst', 'first'),
        src_ip=('ip_src', 'first'),
        dst_ip=('ip_dst', 'first'),
        proto=('ip_proto', 'first'),
        src_port=('src_port', 'first'),
        dst_port=('dst_port', 'first'),
        has_ip_layer=('has_ip_layer', 'max'),
        is_arp=('is_arp', 'max'),
        arp_request_count=('is_arp_request', 'sum'),
        arp_reply_count=('is_arp_reply', 'sum'),
        arp_src_ip=('arp_src_ip', 'first'),
        arp_dst_ip=('arp_dst_ip', 'first'),
    ).reset_index(drop=True)

    agg['duration_s'] = (agg['end'] - agg['start']).dt.total_seconds().clip(lower=0.001)
    agg['packets_per_s'] = agg['packet_count'] / agg['duration_s']
    agg['bytes_per_s'] = agg['byte_count'] / agg['duration_s']

    print(f'[session] {len(df)} packets -> {len(agg)} sessions')
    return agg


def resolve_file_path(directory, target_filename):
    """Locates target_filename in directory or parent directory regardless of case."""
    candidates = [directory, os.path.dirname(directory)]
    for cand in candidates:
        if not os.path.exists(cand):
            continue
        files = os.listdir(cand)
        # Check exact or case-insensitive match
        for f in files:
            if f.lower() == target_filename.lower():
                return os.path.join(cand, f)
    return None


def load_ground_truth(groundtruth_dir):
    frames = []
    for fname in GROUND_TRUTH_FILENAMES:
        path = resolve_file_path(groundtruth_dir, fname)
        if not path:
            print(f'[gt] no file found for {fname} in {groundtruth_dir} or parent, skipping')
            continue

        try:
            gt = pd.read_csv(path)
        except Exception as e:
            print(f'[gt] failed to read {path}: {e}, skipping')
            continue

        gt = gt[(gt.status != 'running') & gt['end'].notna() & (gt['end'] != '')].copy()
        if gt.empty:
            print(f'[gt] {path} has no finished runs, skipping')
            continue

        gt['start'] = pd.to_datetime(gt['start'], utc=True)
        gt['end'] = pd.to_datetime(gt['end'], utc=True)
        gt['source_file'] = os.path.basename(path)
        frames.append(gt)

    if not frames:
        print('[gt] no ground truth loaded from any file -- everything will be BENIGN')
        return None

    combined = pd.concat(frames, ignore_index=True)
    print(f'[gt] {len(combined)} total finished attack runs to label against, '
          f'from {len(frames)} file(s)')
    print(combined[['run_id', 'start', 'end', 'attack_type', 'src_ip', 'dst_ip', 'source_file']])
    return combined


def label_sessions(sessions, gt):
    sessions['label'] = 'BENIGN'
    sessions['run_id'] = ''

    if gt is None:
        return sessions

    for _, r in gt.iterrows():
        time_mask = (sessions.start <= r.end) & (sessions.end >= r.start)

        # Generalized IP matching across real IP fields and payload IP claims
        ip_match = (
            (sessions.src_ip == r.src_ip) | (sessions.dst_ip == r.src_ip) |
            (sessions.src_ip == r.dst_ip) | (sessions.dst_ip == r.dst_ip) |
            (sessions.arp_src_ip == r.src_ip) | (sessions.arp_dst_ip == r.src_ip) |
            (sessions.arp_src_ip == r.dst_ip) | (sessions.arp_dst_ip == r.dst_ip)
        )

        mask = time_mask & ip_match

        if pd.notna(r.get('dst_port')) and r.attack_type not in ['ICMP', 'DHCP_SPOOF', 'ARP_SPOOF']:
            port_match = (sessions.dst_port == str(int(r.dst_port)))
            mask = mask & (port_match | sessions.is_arp)

        sessions.loc[mask, 'label'] = r.attack_type
        sessions.loc[mask, 'run_id'] = r.run_id

    return sessions


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pcap', required=True)
    p.add_argument('--groundtruth-dir', required=True)
    p.add_argument('--out', default='unified_sessions_labeled.csv')
    p.add_argument('--idle-timeout', type=float, default=60.0,
                   help='seconds of inactivity before a new session starts, per '
                        'conversation. Default 60.')
    p.add_argument('--keep-packets-csv', action='store_true',
                   help='keep the intermediate tshark CSV instead of deleting it')
    args = p.parse_args()

    if not os.path.exists(args.pcap):
        sys.exit(f'pcap not found: {args.pcap}')

    fd, packets_csv = tempfile.mkstemp(suffix='_packets.csv',
                                        dir=os.path.dirname(os.path.abspath(args.out)) or '.')
    os.close(fd)
    try:
        extract_packets(args.pcap, packets_csv)
        df = load_and_clean(packets_csv)
    finally:
        if not args.keep_packets_csv and os.path.exists(packets_csv):
            os.remove(packets_csv)

    df = build_flow_keys(df)
    sessions = build_sessions(df, args.idle_timeout)

    gt = load_ground_truth(args.groundtruth_dir)
    sessions = label_sessions(sessions, gt)

    print('\n[result] label counts:')
    print(sessions.label.value_counts())
    if (sessions.label != 'BENIGN').any():
        print(sessions[sessions.label != 'BENIGN'][
            ['start', 'end', 'src_mac', 'dst_mac', 'src_ip', 'dst_ip', 'label',
             'packet_count', 'byte_count', 'is_arp']])
    else:
        print('[result] WARNING: nothing matched ground truth -- check time ranges/IPs, '
              'and that the pcap actually covers the attack windows.')

    sessions.to_csv(args.out, index=False)
    print(f'\n[result] saved {len(sessions)} sessions, {sessions.label.nunique()} classes -> {args.out}')


if __name__ == '__main__':
    main()