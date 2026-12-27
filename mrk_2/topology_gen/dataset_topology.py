#!/usr/bin/env python3
"""
dataset_topology.py - Mininet harness that generates a labeled, balanced
4-class network-flow dataset (NORMAL / PORT_SCAN / DOS_SYN_FLOOD /
DNS_EXFILTRATION) for IDS research, over a network shape you define.

NETWORK SHAPE

  --topology accepts either:
    - a shorthand string "NxM"  -> N subnets of M hosts each (router
      auto-added if N > 1), or a bare "M" -> one flat subnet of M hosts.
    - a path to a JSON file for arbitrary shapes, e.g.:

        {
          "subnets": [
            {"name": "s1", "hosts": 25},
            {"name": "s2", "hosts": 10},
            {"name": "s3", "hosts": 40}
          ],
          "router": true,
          "server": {"subnet": "s1", "index": 0}
        }

      "router" is optional (auto-true whenever there's more than one
      subnet; required to be true in that case since otherwise the
      subnets can't reach each other). "server" is optional and
      defaults to host index 0 of the first subnet.

CAPTURE STRATEGY (this is the part that makes shape truly pluggable)

  Traffic is captured with `tcpdump -i <host>-eth0 -Q out` on each
  attacking host's own interface, not on a switch mirror. A host's NIC
  sees what it transmits exactly once, regardless of how many switches,
  subnets, or router hops the packet crosses afterward - so this is
  correct for a flat LAN, a routed multi-subnet topology, or anything
  in between, with no double-counting risk. (The earlier single-switch
  version depended on there being exactly one mirror point in the whole
  network; that assumption doesn't survive a modular topology, so this
  replaces it rather than extending it.)

SAMPLING

  A "round" runs a batch of hosts for --window seconds, all emitting
  the same traffic class with independently randomized parameters
  (within that class's spec range). One 7-feature row comes out per
  attacking host per round. Rounds repeat per class until
  --samples-per-class rows have been collected.

REQUIREMENTS: scapy in the Mininet hosts' Python environment; run as
root (sudo); tcpdump with `-Q` support (standard on modern Linux).

Usage:
  sudo python3 dataset_topology.py --topology "4x25" \
      --samples-per-class 2000 --batch-size 20 --window 5 --out dataset.csv

  sudo python3 dataset_topology.py --topology my_shape.json \
      --samples-per-class 2000 --out dataset.csv
"""

import argparse
import json
import os
import signal
import subprocess
import time

from mininet.net import Mininet
from mininet.node import Node, OVSSwitch
from mininet.log import setLogLevel

import extract_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAFFIC_GEN = os.path.join(BASE_DIR, 'traffic_gen.py')
SERVER_SCRIPT = os.path.join(BASE_DIR, 'server_script.sh')

CLASSES = {
    'NORMAL': 'normal',
    'PORT_SCAN': 'portscan',
    'DOS_SYN_FLOOD': 'synflood',
    'DNS_EXFILTRATION': 'dnsexfil',
}


class LinuxRouter(Node):
    def config(self, **params):
        super().config(**params)
        self.cmd('sysctl -w net.ipv4.ip_forward=1')

    def terminate(self):
        self.cmd('sysctl -w net.ipv4.ip_forward=0')
        super().terminate()


# --------------------------------------------------------------------------
# Topology spec: parsing + normalizing + building
# --------------------------------------------------------------------------

def parse_shorthand(s):
    """'4x25' -> 4 subnets of 25 hosts. '30' -> one flat subnet of 30 hosts."""
    if 'x' in s:
        n, h = s.split('x')
        return {'subnets': [{'hosts': int(h)} for _ in range(int(n))]}
    return {'subnets': [{'hosts': int(s)}]}


def normalize_topology(spec):
    subnets = spec.get('subnets')
    if not subnets:
        raise ValueError('topology spec needs a non-empty "subnets" list')
    for i, sn in enumerate(subnets, 1):
        sn.setdefault('name', f's{i}')
        if sn.get('hosts', 0) < 1:
            raise ValueError(f'subnet {sn["name"]} needs hosts >= 1')

    router = spec.get('router', len(subnets) > 1)
    if len(subnets) > 1 and not router:
        raise ValueError('more than one subnet requires a router to be reachable')

    server = spec.get('server', {})
    server.setdefault('subnet', subnets[0]['name'])
    server.setdefault('index', 0)

    return {'subnets': subnets, 'router': router, 'server': server}


def load_topology_arg(value):
    if os.path.exists(value):
        with open(value) as f:
            spec = json.load(f)
    else:
        spec = parse_shorthand(value)
    return normalize_topology(spec)


def build_net(topology):
    net = Mininet(switch=OVSSwitch, controller=None)
    router = net.addHost('r0', cls=LinuxRouter, ip=None) if topology['router'] else None

    all_hosts = []
    hosts_by_subnet = {}
    gateway_by_subnet = {}

    for i, sn in enumerate(topology['subnets'], 1):
        name = sn['name']
        switch = net.addSwitch(name, failMode='standalone')
        subnet_hosts = []

        if router:
            gw = f'10.0.{i}.1'
            net.addLink(switch, router, intfName2=f'r0-eth{i}', params2={'ip': f'{gw}/24'})
            gateway_by_subnet[name] = gw
        else:
            gateway_by_subnet[name] = None

        for h_idx in range(sn['hosts']):
            host_name = f'{name}h{h_idx + 1}'
            ip = f'10.0.{i}.{h_idx + 2}/24'
            h = net.addHost(host_name, ip=ip)
            net.addLink(h, switch)
            subnet_hosts.append(h)
            all_hosts.append(h)

        hosts_by_subnet[name] = subnet_hosts

    net.build()
    net.start()

    if router:
        for sn in topology['subnets']:
            gw = gateway_by_subnet[sn['name']]
            for h in hosts_by_subnet[sn['name']]:
                h.cmd(f'ip route add default via {gw}')

    server_sn = topology['server']['subnet']
    server_idx = topology['server']['index']
    server_node = hosts_by_subnet[server_sn][server_idx]

    return net, router, all_hosts, server_node


# --------------------------------------------------------------------------
# Traffic rounds / feature collection
# --------------------------------------------------------------------------

def start_http_fallback(server_node, ports):
    for port in ports:
        server_node.cmd(
            "python3 -c \"import http.server,socketserver;"
            "socketserver.TCPServer.allow_reuse_address=True;"
            f"httpd=socketserver.TCPServer(('0.0.0.0',{port}),"
            "http.server.SimpleHTTPRequestHandler);httpd.serve_forever()\" "
            f"> /tmp/fallback_http_{port}.log 2>&1 &"
        )


def run_round(pcap_dir, round_id, class_label, mode, attacker_hosts, server_ip, window):
    """Capture each attacking host's own egress traffic, then run it,
    then stop its own capture. Returns {host_name: pcap_path}."""
    pids, pcaps = {}, {}

    for h in attacker_hosts:
        pcap_path = os.path.join(pcap_dir, f'{class_label}_{round_id}_{h.name}.pcap')
        pcaps[h.name] = pcap_path
        out = h.cmd(f'tcpdump -i {h.name}-eth0 -Q out -w {pcap_path} '
                     f'> /tmp/{h.name}_tcpdump.log 2>&1 & echo $!')
        pids[h.name] = out.strip().splitlines()[-1]

    time.sleep(0.5)  # let each tcpdump attach before traffic starts

    for h in attacker_hosts:
        h.cmd(f'python3 {TRAFFIC_GEN} --mode {mode} --target {server_ip} '
              f'--duration {window} > /tmp/{h.name}_gen.log 2>&1 &')

    time.sleep(window + 0.5)

    for h in attacker_hosts:
        h.cmd(f'kill -INT {pids[h.name]}')
    time.sleep(1)  # flush to disk

    return pcaps


def collect_class(pcap_dir, out_csv, class_label, mode, all_attackers,
                   server_ip, window, batch_size, target_rows, keep_pcaps):
    collected = 0
    round_id = 0
    cursor = 0
    n = len(all_attackers)

    print(f'\n=== Generating {class_label} (target {target_rows} rows) ===')
    while collected < target_rows:
        batch = [all_attackers[(cursor + i) % n] for i in range(batch_size)]
        cursor = (cursor + batch_size) % n

        pcaps = run_round(pcap_dir, round_id, class_label, mode, batch, server_ip, window)

        round_rows = 0
        for h in batch:
            pcap_path = pcaps[h.name]
            if not os.path.exists(pcap_path) or os.path.getsize(pcap_path) <= 24:
                continue
            rows = extract_features.extract(pcap_path, window, only_src={h.IP()})
            extract_features.append_csv(rows, class_label, out_csv)
            round_rows += len(rows)
            if not keep_pcaps:
                os.remove(pcap_path)

        collected += round_rows
        round_id += 1
        print(f'  round {round_id}: +{round_rows} rows (total {collected}/{target_rows})')

    return collected


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--topology', default='1x25',
                    help='shorthand "NxM", bare "M", or a path to a topology JSON file. '
                         'Default "1x25" (flat LAN, 25 hosts).')
    p.add_argument('--batch-size', type=int, default=20,
                    help='hosts generating traffic simultaneously per round. Default 20.')
    p.add_argument('--window', type=float, default=5.0,
                    help='seconds per round / feature window. Default 5.0.')
    p.add_argument('--samples-per-class', type=int, default=2000,
                    help='target row count per class. Default 2000.')
    p.add_argument('--out', default=os.path.join(BASE_DIR, 'dataset.csv'))
    p.add_argument('--keep-pcaps', action='store_true')
    p.add_argument('--pcap-dir', default=os.path.join(BASE_DIR, 'round_pcaps'))
    return p.parse_args()


def run(args):
    def _on_sigterm(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _on_sigterm)

    os.makedirs(args.pcap_dir, exist_ok=True)
    if os.path.exists(args.out):
        os.remove(args.out)

    topology = load_topology_arg(args.topology)
    net, router, all_hosts, server_node = build_net(topology)

    try:
        attacker_hosts = [h for h in all_hosts if h.name != server_node.name]
        if args.batch_size >= len(attacker_hosts):
            raise ValueError(
                f'--batch-size ({args.batch_size}) must be less than the number of '
                f'non-server hosts ({len(attacker_hosts)}); enlarge the topology or '
                f'shrink the batch.'
            )
        server_ip = server_node.IP()

        if os.path.exists(SERVER_SCRIPT):
            os.chmod(SERVER_SCRIPT, 0o755)
            server_node.cmd(f'{SERVER_SCRIPT} > /tmp/server.log 2>&1 &')
        else:
            print('[warn] server_script.sh not found; starting a plain HTTP '
                  'fallback on 80/443/8080 for NORMAL-class traffic.')
            start_http_fallback(server_node, [80, 443, 8080])
        time.sleep(1)

        print(f'Topology: {len(topology["subnets"])} subnet(s), '
              f'{len(all_hosts)} host(s) total, router={"on" if router else "off"}, '
              f'server={server_node.name} ({server_ip})')

        for class_label, mode in CLASSES.items():
            collect_class(
                args.pcap_dir, args.out, class_label, mode, attacker_hosts,
                server_ip, args.window, args.batch_size, args.samples_per_class,
                args.keep_pcaps,
            )

        print(f'\nDataset complete: {args.out}')

    except KeyboardInterrupt:
        print('\nInterrupted, cleaning up...')
    finally:
        subprocess.run(['pkill', '-f', 'tcpdump'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(['pkill', '-f', 'traffic_gen.py'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(['pkill', '-f', 'SimpleHTTPRequestHandler'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            net.stop()
        except Exception as e:
            print(f'[cleanup] Mininet shutdown warning: {e}')


if __name__ == '__main__':
    setLogLevel('info')
    run(parse_args())
