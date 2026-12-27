# Synthetic Network Traffic Generator for ML-Based Intrusion Detection

Generates labeled network traffic in configurable Mininet networks, for training
supervised network intrusion detection systems (NIDS).

Split out of the `comps_fall` repo, with the original commit history kept.

## Layout

| Path | Contents |
| --- | --- |
| `mrk_1/netgen/` | Routed multi-subnet Mininet network with DHCP, benign clients, and per-interface captures merged into one pcap |
| `mrk_1/netgen/groundtruth/` | Attack logs, scripts that join captures to the logs, and the labeled CSVs |
| `mrk_1/tournament_ui/` | Terminal UI for configuring and launching a run |
| `mrk_1/nids/`, `mrk_1/nids2/` | GNN intrusion detection training and evaluation |
| `mrk_2/topology_gen/` | Second generator: four labeled classes (normal, port scan, SYN flood, DNS exfiltration) over any topology |
| `mrk_2/attackers/`, `mrk_2/start_sim.py` | Epsilon-greedy attacker that tunes traffic parameters against a frozen detector |

## Setup

Linux or WSL with root. System tools: Mininet, Open vSwitch, tcpdump, tshark and
mergecap, dnsmasq, dhclient, iperf3.

    git clone --recurse-submodules https://github.com/denglish04/nids-traffic-generator.git
    cd nids-traffic-generator
    pip install -r requirements.txt

## Generate a dataset

Four-class dataset, one row per attacking host per window:

    sudo python3 mrk_2/topology_gen/dataset_topology.py --topology "4x25" \
        --samples-per-class 2000 --out dataset.csv

Mixed capture from the routed network:

    sudo python3 mrk_1/netgen/router_wsl_topo.py --switches 4 --hosts-per-switch 3 \
        --duration 300 --headless

In this version attacks are launched separately while the capture runs, and
`mrk_1/netgen/groundtruth/build_dataset.py` labels flows from the attack logs.

## Known gaps

- `mrk_2/start_sim.py` expects a `start.py` with `load_defender()` in each defender
  folder. Those adapters are not in the repo, so the attacker/defender loop does not
  run from a fresh clone.
- `thompson_sampling` and `contextual_bandit` are empty placeholders.

Run the attack tools only on networks you own or are authorized to test.
