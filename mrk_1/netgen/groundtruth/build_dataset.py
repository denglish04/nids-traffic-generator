#!/usr/bin/env python3
"""
build_dataset.py

Builds TWO labeled datasets from one pcap, because the two ground-truth
sources describe traffic at different layers and can't share one join key:

  1. flows_labeled.csv   -- IP-layer flows (NFStream), labeled against
                             groundtruth/log.txt (DDoS/flood-style attacks
                             from start.py). Matched on src_ip/dst_ip/port/
                             time window, same logic as before.

  2. arp_events_labeled.csv -- individual ARP frames (parsed directly from
                             the pcap with scapy), labeled against
                             groundtruth/log_arpspoof.txt. Matched on
                             sender_ip/time window only -- ARP has no ports
                             and no flow concept, so it can't go through
                             NFStream at all. NFStream builds flows keyed on
                             IP 5-tuples; ARP (EtherType 0x0806) has no IP
                             header, so NFStream either drops these frames
                             or can't expose them in a way that matches
                             log_arpspoof.txt's schema. Don't try to force
                             ARP rows through the flows_labeled.csv path --
                             you will get zero matches, silently.

Why two files instead of one merged table: an ARP spoof attack's ground
truth describes individual link-layer frames (who claimed to be whom), not
a sustained IP conversation -- there usually isn't a meaningful "flow" to
attach the label to. If you're building GraphSAGE node/edge features from
this, flows_labeled.csv naturally becomes IP-layer edges and
arp_events_labeled.csv becomes the L2/ARP-layer edges (MAC<->IP claims);
keep them as separate edge types rather than collapsing into one table.

Usage:
    python3 build_dataset.py --pcap captures/mixed_capture.pcap \
        --groundtruth-dir netgen/groundtruth --outdir .
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import pandas as pd


def load_flow_groundtruth(path):
    """log.txt from start.py -- one row per attack run, IP-layer attacks."""
    if not os.path.exists(path):
        print(f'[flows] no ground truth at {path}, skipping IP-flow labeling')
        return None

    gt = pd.read_csv(path)
    gt = gt[gt.status == 'completed'].copy()  # drop dangling/crashed runs
    if gt.empty:
        print(f'[flows] {path} has no completed runs, skipping IP-flow labeling')
        return None

    gt['start'] = pd.to_datetime(gt['start'], utc=True)
    gt['end'] = pd.to_datetime(gt['end'], utc=True)
    print(f'[flows] {len(gt)} completed attack runs to label against')
    print(gt[['run_id', 'start', 'end', 'attack_type', 'src_ip', 'dst_ip']])
    return gt


def build_flow_dataset(pcap_path, gt, outdir):
    """NFStream flow extraction + labeling against log.txt. Unchanged logic
    from the original script, just wrapped as a function."""
    from nfstream import NFStreamer

    flows = NFStreamer(source=pcap_path, statistical_analysis=True).to_pandas()
    flows['start_dt'] = pd.to_datetime(flows['bidirectional_first_seen_ms'], unit='ms', utc=True)
    flows['end_dt'] = pd.to_datetime(flows['bidirectional_last_seen_ms'], unit='ms', utc=True)

    raw_path = os.path.join(outdir, 'flows_raw.csv')
    flows.to_csv(raw_path, index=False)
    print(f'[flows] {flows.shape}, saved raw -> {raw_path}')

    flows['label'] = 'BENIGN'
    flows['run_id'] = ''

    if gt is not None:
        for _, r in gt.iterrows():
            mask = (
                (flows.start_dt >= r.start) & (flows.start_dt <= r.end) &
                (flows.src_ip == r.src_ip) &
                (flows.dst_ip == r.dst_ip)
            )
            # ICMP has no real ports -- a logged dst_port for ICMP rows is a
            # logging artifact, not real traffic, so never match on it for ICMP.
            if r.attack_type != 'ICMP' and pd.notna(r.get('dst_port')):
                mask &= flows.dst_port == int(r.dst_port)

            flows.loc[mask, 'label'] = r.attack_type
            flows.loc[mask, 'run_id'] = r.run_id

    print('[flows] label counts:')
    print(flows.label.value_counts())

    if gt is not None and (flows.label != 'BENIGN').any():
        print(flows[flows.label != 'BENIGN'][
            ['start_dt', 'end_dt', 'src_ip', 'dst_ip', 'label',
             'bidirectional_packets', 'bidirectional_bytes']])
    elif gt is not None:
        print('[flows] WARNING: no flows matched any ground truth row -- '
              'check src_ip/timestamps/timezone before trusting this dataset.')

    # src_mac/dst_mac come from NFStream's own output (it parses the Ethernet
    # layer under its IP-flow abstraction, so these are present by default --
    # not something we're deriving). They are DELIBERATELY kept (not in
    # leak_cols) because they're the node-identity key a downstream graph
    # builder needs to match this table's host nodes against
    # arp_events_labeled.csv's src_mac/dst_mac (see that function's docstring).
    # If your NFStream version/config doesn't expose them, this just no-ops --
    # check with: head -1 flows_raw.csv | tr ',' '\n' | grep -i mac
    if 'src_mac' not in flows.columns or 'dst_mac' not in flows.columns:
        print('[flows] WARNING: src_mac/dst_mac not found in NFStream output -- '
              'flows_labeled.csv will have no MAC-based key to join against '
              'arp_events_labeled.csv. Check your NFStreamer() call/version.')

    leak_cols = ['src_ip', 'dst_ip', 'src_port', 'dst_port', 'start_dt', 'end_dt', 'run_id',
                 'bidirectional_first_seen_ms', 'bidirectional_last_seen_ms', 'id']
    labeled = flows.drop(columns=[c for c in leak_cols if c in flows.columns], errors='ignore')

    audit_path = os.path.join(outdir, 'flows_label_audit.csv')
    flows[['run_id', 'src_ip', 'dst_ip', 'label', 'start_dt', 'end_dt']].to_csv(audit_path, index=False)

    out_path = os.path.join(outdir, 'flows_labeled.csv')
    labeled.to_csv(out_path, index=False)
    print(f'[flows] saved {len(labeled)} rows, {labeled.label.nunique()} classes -> {out_path}')
    print(f'[flows] audit (keeps IPs/run_id for debugging) -> {audit_path}')


def load_arp_groundtruth(path):
    """log_arpspoof.txt from ground_truth.c -- one row per attacker run.

    Schema matches the shared GT_FIELDS used by both tools:
    run_id,start,end,attack_type,src_ip,dst_ip,dst_port,threads,status
    For ARP spoofing: src_ip = attacker, dst_ip = victim, dst_port is blank
    (ARP has no ports -- don't try to use it)."""
    if not os.path.exists(path):
        print(f'[arp] no ground truth at {path}, skipping ARP labeling')
        return None

    gt = pd.read_csv(path)
    # Unlike the DDoS tool (always ends via its own --duration timer, so
    # status is always "completed"), arpspoof in repeat mode (-r) only ever
    # ends via Ctrl+C -- that's its NORMAL exit path, logged as
    # "interrupted", not a crash. Filtering to status == "completed" would
    # silently drop every repeat-mode run. The real signal for "this run
    # has a usable time window" is whether `end` got filled in at all: a
    # genuinely dangling run (process killed outright, no clean shutdown)
    # leaves only the first "running" row with `end` blank, and that's what
    # actually needs dropping here.
    gt = gt[(gt.status != 'running') & gt['end'].notna() & (gt['end'] != '')].copy()
    if gt.empty:
        print(f'[arp] {path} has no finished runs (completed or interrupted), '
              f'skipping ARP labeling')
        return None

    gt['start'] = pd.to_datetime(gt['start'], utc=True)
    gt['end'] = pd.to_datetime(gt['end'], utc=True)
    print(f'[arp] {len(gt)} completed ARP spoof runs to label against')
    print(gt[['run_id', 'start', 'end', 'attack_type', 'src_ip', 'dst_ip']])
    return gt


def build_arp_dataset(pcap_path, gt, outdir):
    """Parse ARP frames directly from the pcap with scapy (NFStream can't
    see these -- no IP layer) and label each one against log_arpspoof.txt.

    One row per ARP frame: who claimed what, to whom, and when. This is
    the right shape for building L2/host-adjacency graph edges -- each row
    is itself a candidate edge (src_mac -> sender_ip claim seen by
    whoever captured it), not a flow summary. src_mac/dst_mac are named to
    match flows_labeled.csv's NFStream-derived MAC columns, so both tables
    share one node-identity key for downstream graph building.
    """
    try:
        from scapy.all import PcapReader, ARP
    except ImportError:
        print('[arp] scapy not installed -- run: pip install scapy --break-system-packages')
        return

    # On a multi-GB pcap, even streaming every packet through scapy's pure-
    # Python parser is slow -- you're paying full parse cost on benign/flood
    # traffic you're about to throw away. tcpdump is a C program built for
    # exactly this: pre-filter down to ONLY ARP frames first (fast), then run
    # scapy's heavier field extraction only over that much smaller result.
    # Falls back to scanning the full pcap with scapy if tcpdump isn't on PATH.
    arp_only_path = None
    scan_target = pcap_path
    if shutil.which('tcpdump'):
        fd, arp_only_path = tempfile.mkstemp(suffix='_arp_only.pcap', dir=outdir)
        os.close(fd)
        print(f'[arp] pre-filtering ARP frames out of {pcap_path} with tcpdump -> {arp_only_path}')
        try:
            subprocess.run(['tcpdump', '-r', pcap_path, '-w', arp_only_path, 'arp'],
                            check=True, capture_output=True, text=True)
            size_mb = os.path.getsize(arp_only_path) / (1024 * 1024)
            print(f'[arp] pre-filter done, {size_mb:.1f} MB of ARP-only traffic to parse')
            scan_target = arp_only_path
        except subprocess.CalledProcessError as e:
            print(f'[arp] WARNING: tcpdump pre-filter failed ({e.stderr.strip()}), '
                  f'falling back to scanning the full pcap with scapy (will be slow)')
            if os.path.exists(arp_only_path):
                os.remove(arp_only_path)
            arp_only_path = None
            scan_target = pcap_path
    else:
        print('[arp] tcpdump not found on PATH -- scanning the full pcap with scapy '
              '(slow on multi-GB files; consider installing tcpdump/wireshark-common)')

    print(f'[arp] streaming ARP frames from {scan_target}...')
    rows = []
    total_seen = 0
    with PcapReader(scan_target) as reader:
        for pkt in reader:
            total_seen += 1
            if total_seen % 200000 == 0:
                print(f'[arp]   ...{total_seen} packets scanned, {len(rows)} ARP frames so far')
            if not pkt.haslayer(ARP):
                continue
            arp = pkt[ARP]
            rows.append({
                'timestamp': pd.to_datetime(float(pkt.time), unit='s', utc=True),
                'op': 'request' if arp.op == 1 else 'reply' if arp.op == 2 else str(arp.op),
                # Named src_mac/dst_mac (not sender_mac/target_mac) to match
                # NFStream's column names in flows_labeled.csv -- both tables
                # now share the same node-identity key for graph building.
                'src_mac': arp.hwsrc,
                'sender_ip': arp.psrc,
                'dst_mac': arp.hwdst,
                'target_ip': arp.pdst,
            })
    print(f'[arp] scanned {total_seen} total packets, found {len(rows)} ARP frames')

    if arp_only_path and os.path.exists(arp_only_path):
        os.remove(arp_only_path)

    if not rows:
        print('[arp] no ARP frames found in this pcap -- nothing to label. '
              'If you expected ARP spoof traffic here, confirm the capture '
              'actually includes the switch mirror tap interface the attack '
              'ran on, not just r0\'s routed uplinks.')
        return

    arp_df = pd.DataFrame(rows)
    raw_path = os.path.join(outdir, 'arp_events_raw.csv')
    arp_df.to_csv(raw_path, index=False)
    print(f'[arp] {arp_df.shape}, saved raw -> {raw_path}')

    arp_df['label'] = 'BENIGN'
    arp_df['run_id'] = ''

    if gt is not None:
        for _, r in gt.iterrows():
            # Match on sender_ip (the IP being claimed/spoofed-from) and the
            # run's time window. No port matching -- ARP has none. Matching
            # only on src_ip (attacker's real IP resolving the victim) rather
            # than requiring target_ip == victim too, since a spoofed REPLY's
            # sender_ip is the gateway (forged), not the attacker's own IP --
            # the attacker's real IP only appears in the Ethernet source MAC
            # lookup, not necessarily in psrc/pdst depending on repeat mode.
            # If your ground truth captures gateway_ip too, tighten this to
            # also require sender_ip == gateway_ip for spoofed REPLY frames.
            mask = (
                (arp_df.timestamp >= r.start) & (arp_df.timestamp <= r.end) &
                ((arp_df.sender_ip == r.src_ip) | (arp_df.target_ip == r.dst_ip))
            )
            arp_df.loc[mask, 'label'] = r.attack_type
            arp_df.loc[mask, 'run_id'] = r.run_id

    print('[arp] label counts:')
    print(arp_df.label.value_counts())

    if gt is not None and (arp_df.label != 'BENIGN').any():
        print(arp_df[arp_df.label != 'BENIGN'])
    elif gt is not None:
        print('[arp] WARNING: no ARP frames matched any ground truth row -- '
              'check that the pcap actually includes the mirror tap for the '
              'switch the attack ran on (see build_dataset.py\'s module '
              'docstring), and that src_ip in log_arpspoof.txt matches what '
              'actually appears in arp.psrc/arp.pdst for this run.')

    out_path = os.path.join(outdir, 'arp_events_labeled.csv')
    arp_df.to_csv(out_path, index=False)
    print(f'[arp] saved {len(arp_df)} rows, {arp_df.label.nunique()} classes -> {out_path}')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pcap', required=True, help='path to the merged capture pcap')
    p.add_argument('--groundtruth-dir', required=True,
                   help='directory containing log.txt and/or log_arpspoof.txt')
    p.add_argument('--outdir', default='.', help='where to write the output CSVs')
    p.add_argument('--skip-flows', action='store_true', help='skip NFStream IP-flow labeling')
    p.add_argument('--skip-arp', action='store_true', help='skip ARP frame labeling')
    args = p.parse_args()

    if not os.path.exists(args.pcap):
        sys.exit(f'pcap not found: {args.pcap}')
    os.makedirs(args.outdir, exist_ok=True)

    log_path = os.path.join(args.groundtruth_dir, 'log.txt')
    arp_log_path = os.path.join(args.groundtruth_dir, 'log_arpspoof.txt')

    if not args.skip_flows:
        gt = load_flow_groundtruth(log_path)
        build_flow_dataset(args.pcap, gt, args.outdir)

    print()  # separate the two sections in the log

    if not args.skip_arp:
        arp_gt = load_arp_groundtruth(arp_log_path)
        build_arp_dataset(args.pcap, arp_gt, args.outdir)


if __name__ == '__main__':
    main()