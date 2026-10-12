#!/usr/bin/env python3
"""
Benign traffic generator for Mininet hosts.

Usage: client_script.py <server_ip> <duration_seconds>

Runs until duration_seconds elapses, alternating small HTTP GETs and short
iperf3 TCP bursts with randomized pauses between them, to look like normal
background traffic rather than a flood. Only hosts NOT chosen as attackers
(see --attack-fraction in router_wsl_topo.py) run this script, so every
flow it generates is unambiguously benign for labeling purposes.

Prints a one-line summary (captured in /tmp/<host>_client.log by the
topology script) with the approximate bytes it moved -- useful for
eyeballing whether your --attack-pps is in the right ballpark relative
to the benign volume.
"""
import json
import random
import subprocess
import sys
import time
import urllib.request


def http_get(server_ip, timeout=3):
    try:
        with urllib.request.urlopen(f'http://{server_ip}/', timeout=timeout) as r:
            return len(r.read())
    except Exception:
        return 0


def iperf_burst(server_ip, seconds):
    try:
        out = subprocess.run(
            ['iperf3', '-c', server_ip, '-p', '5201', '-t', str(seconds), '-J'],
            capture_output=True, text=True, timeout=seconds + 5
        )
        data = json.loads(out.stdout)
        return data.get('end', {}).get('sum_sent', {}).get('bytes', 0)
    except Exception:
        return 0


def main():
    if len(sys.argv) != 3:
        print('usage: client_script.py <server_ip> <duration_seconds>', file=sys.stderr)
        sys.exit(1)

    server_ip = sys.argv[1]
    duration = float(sys.argv[2])

    end = time.time() + duration
    total_bytes = 0
    actions = 0

    while time.time() < end:
        # Mostly small HTTP requests, occasionally a short iperf3 burst --
        # tune these weights/sizes if you want a different benign byte profile.
        if random.random() < 0.8:
            total_bytes += http_get(server_ip)
        else:
            total_bytes += iperf_burst(server_ip, seconds=random.randint(1, 3))
        actions += 1
        time.sleep(random.uniform(1, 4))

    print(f'[client] done: {actions} actions, ~{total_bytes} bytes sent/received')


if __name__ == '__main__':
    main()