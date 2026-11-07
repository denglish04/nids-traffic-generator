from nfstream import NFStreamer
import pandas as pd

flows = NFStreamer(source="captures/mixed_capture.pcap", statistical_analysis=True).to_pandas()

# NFStream gives timestamps in epoch ms — convert to UTC datetime
flows["start_dt"] = pd.to_datetime(flows["bidirectional_first_seen_ms"], unit="ms", utc=True)
flows["end_dt"] = pd.to_datetime(flows["bidirectional_last_seen_ms"], unit="ms", utc=True)

flows.to_csv("flows_raw.csv", index=False)
print(flows.shape, flows.columns.tolist())

gt = pd.read_csv("log.txt")
gt = gt[gt.status == "completed"].copy()        # drops any dangling/crashed runs

gt["start"] = pd.to_datetime(gt["start"], utc=True)
gt["end"] = pd.to_datetime(gt["end"], utc=True)

print(f"{len(gt)} completed attack runs to label against")
print(gt[["run_id", "start", "end", "attack_type", "src_ip", "dst_ip"]])

flows["label"] = "BENIGN"
flows["run_id"] = ""   # optional: track which specific run labeled each flow

for _, r in gt.iterrows():
    mask = (
        (flows.start_dt >= r.start) & (flows.start_dt <= r.end) &
        (flows.src_ip == r.src_ip) &
        (flows.dst_ip == r.dst_ip)
    )

    # ICMP has no real ports — your log's dst_port=80 for ICMP is a logging
    # artifact, not real traffic, so never match on it for ICMP rows
    if r.attack_type != "ICMP" and pd.notna(r.get("dst_port")):
        mask &= flows.dst_port == int(r.dst_port)

    flows.loc[mask, "label"] = r.attack_type
    flows.loc[mask, "run_id"] = r.run_id

print(flows.label.value_counts())

# 1. Did anything actually get labeled, or is everything still BENIGN?
assert (flows.label != "BENIGN").any(), "No flows matched — check src_ip/timestamps/timezone"

# 2. Do labeled flow counts roughly match what you'd expect from the PPS you saw?
#    e.g. ~93k PPS * 10s ≈ 930k packets -> should be a small number of ICMP "flows"
#    (often 1 bidirectional flow per run, since it's all one src->dst conversation)
print(flows[flows.label != "BENIGN"][["start_dt", "end_dt", "src_ip", "dst_ip", "label",
                                        "bidirectional_packets", "bidirectional_bytes"]])

# 3. Spot check one labeled flow's packet count against the terminal PPS readout
#    you saw live (e.g. ~93k pps * 10s ≈ 930k packets, give or take ramp-up)

leak_cols = ["src_ip", "dst_ip", "src_port", "dst_port", "start_dt", "end_dt", "run_id",
             "bidirectional_first_seen_ms", "bidirectional_last_seen_ms", "id"]

labeled = flows.drop(columns=[c for c in leak_cols if c in flows.columns], errors="ignore")
# keep run_id/IPs in a separate audit file in case you need to debug labels later
flows[["run_id", "src_ip", "dst_ip", "label", "start_dt", "end_dt"]].to_csv("label_audit.csv", index=False)

labeled.to_csv("labeled_dataset.csv", index=False)
print(f"Saved {len(labeled)} rows, {labeled.label.nunique()} classes")
