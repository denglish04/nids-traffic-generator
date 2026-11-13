#!/usr/bin/env python3
"""
traffic_gen.py - On-host traffic generator for the 4-class IDS dataset.

Each invocation runs for --duration seconds and emits traffic whose
statistical signature matches one of four classes:

  normal        - mixed TCP/UDP browsing-like traffic, low SYN ratio
  portscan      - SYN-only scan across many destination ports
  synflood      - high-rate SYN flood at one or two destination ports
  dnsexfil      - UDP/53 only, large encoded-label "tunneling" queries

Packets are crafted with scapy (or plain sockets for real TCP/UDP) so
packet rate / byte size / port spread can be pinned to the target
numeric ranges, instead of relying on whatever rate nmap/hping3 happen
to produce. Each run randomizes its own parameters within the class's
spec range, so repeated invocations across hosts naturally produce
varied-but-on-spec samples.

If CALIBRATION_PATH (active_params.json next to this file) exists and
targets a (class, parameter) pair, that value overrides the random
choice. start_sim.py rewrites this file before every pull, so the
bandit's chosen value reaches the traffic.

Usage:
  traffic_gen.py --mode normal   --target 10.0.0.2 --duration 5
  traffic_gen.py --mode portscan --target 10.0.0.2 --duration 5
  traffic_gen.py --mode synflood --target 10.0.0.2 --duration 5
  traffic_gen.py --mode dnsexfil --target 10.0.0.2 --duration 5
"""

import argparse
import json
import os
import random
import socket
import time

from scapy.all import IP, TCP, RandShort, send, conf

conf.verb = 0

# start_sim.py imports this name via get_calibration_path().
CALIBRATION_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'active_params.json')


CLASS_FOR_MODE = {
    'normal': 'NORMAL',
    'portscan': 'PORT_SCAN',
    'synflood': 'DOS_SYN_FLOOD',
    'dnsexfil': 'DNS_EXFILTRATION',
}


def active_param(mode, name, default):
    """Return the bandit's chosen value for (mode, name) if the active-
    params file targets it; otherwise return `default` (the random value).

    Accepted file formats:
      {"class_name": "synflood", "param_name": "rate", "value": 200}
      {"synflood": {"rate": 200}}
    The result is cast to the type of `default` (int stays int).
    """
    try:
        with open(CALIBRATION_PATH) as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        return default

    # start_sim.py writes the class name (e.g. 'PORT_SCAN'), while this
    # script is called with the mode ('portscan'); accept either.
    keys = (mode, CLASS_FOR_MODE[mode])

    value = None
    if isinstance(cfg, dict):
        if cfg.get('class_name') in keys and cfg.get('param_name') == name:
            value = cfg.get('value')
        else:
            for k in keys:
                if isinstance(cfg.get(k), dict):
                    value = cfg[k].get(name)
                    break

    if value is None:
        return default
    try:
        return type(default)(value)
    except (TypeError, ValueError):
        return default


def rate_loop(duration, rate, send_fn):
    """Call send_fn() at approximately `rate` pkts/s for `duration` seconds."""
    end = time.time() + duration
    interval = 1.0 / max(rate, 1)
    while time.time() < end:
        t0 = time.time()
        send_fn()
        elapsed = time.time() - t0
        time.sleep(max(0.0, interval - elapsed))


def gen_normal(target, duration):
    """
    Moderate mixed TCP/UDP, low SYN ratio, low port dispersion.
    Real TCP connections to the server give a realistic 1-SYN-per-many-
    packets ratio; a handful of UDP packets stand in for QUIC/streaming.
    Requires something listening on the chosen ports (server_script.sh
    or the fallback HTTP server started by dataset_topology.py).
    """
    rate = active_param('normal', 'rate', random.uniform(10, 45))
    ports = random.sample([80, 443, 8080], k=random.choice([1, 2]))
    udp_fraction = random.uniform(0.2, 0.45)

    def one_cycle():
        if random.random() < udp_fraction:
            payload = bytes(random.randint(64, 512))
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.sendto(payload, (target, random.choice(ports)))
                s.close()
            except OSError:
                pass
        else:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(0.3)
                s.connect((target, random.choice(ports)))
                s.send(b'GET / HTTP/1.1\r\nHost: x\r\n\r\n')
                try:
                    s.recv(512)
                except OSError:
                    pass
                s.close()
            except OSError:
                pass

    rate_loop(duration, rate, one_cycle)


def gen_portscan(target, duration):
    """
    Pure SYN scan: wide destination-port sweep, >90% SYN ratio,
    elevated (but not flood-level) packet rate.
    """
    rate = active_param('portscan', 'rate', random.uniform(15, 50))
    n_ports = active_param('portscan', 'n_ports', random.randint(25, 70))
    ports = random.sample(range(1, 65535), n_ports)
    idx = [0]

    def one_cycle():
        if idx[0] >= len(ports):
            idx[0] = 0
        port = ports[idx[0]]
        idx[0] += 1
        send(IP(dst=target) / TCP(sport=int(RandShort()), dport=port, flags='S'))

    rate_loop(duration, rate, one_cycle)


def gen_synflood(target, duration):
    """
    Volumetric half-open flood: 150-350 pkts/s, 100% TCP, >96% SYN,
    targeting a single fixed web port.
    """
    rate = active_param('synflood', 'rate', random.uniform(150, 350))
    port = random.choice([80, 443])

    def one_cycle():
        send(IP(dst=target) / TCP(sport=int(RandShort()), dport=port, flags='S'))

    rate_loop(duration, rate, one_cycle)


def gen_dnsexfil(target, duration):
    """
    100% UDP/53, large encoded-label queries (DNS tunneling signature):
    high byte payload per query, single destination port. No real DNS
    server is required on the target - these are fire-and-forget UDP
    datagrams shaped like DNS queries.
    """
    rate = active_param('dnsexfil', 'query_rate', random.uniform(10, 40))
    alphabet = '0123456789abcdefghijklmnopqrstuvwxyz'

    def random_label(n):
        return ''.join(random.choice(alphabet) for _ in range(n))

    def one_cycle():
        label = random_label(random.randint(40, 63))
        qname = f'{label}.c2.example.'
        qname_bytes = b''
        for part in qname.split('.'):
            if part:
                qname_bytes += bytes([len(part)]) + part.encode()
        qname_bytes += b'\x00'
        header = (0).to_bytes(2, 'big') + b'\x01\x00' + (1).to_bytes(2, 'big') + b'\x00\x00\x00\x00\x00\x00'
        question = qname_bytes + b'\x00\x01\x00\x01'
        payload = header + question
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.sendto(payload, (target, 53))
            s.close()
        except OSError:
            pass

    rate_loop(duration, rate, one_cycle)


MODES = {
    'normal': gen_normal,
    'portscan': gen_portscan,
    'synflood': gen_synflood,
    'dnsexfil': gen_dnsexfil,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True, choices=MODES.keys())
    p.add_argument('--target', required=True)
    p.add_argument('--duration', type=float, required=True)
    args = p.parse_args()
    MODES[args.mode](args.target, args.duration)


if __name__ == '__main__':
    main()