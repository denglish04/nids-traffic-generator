#!/usr/bin/env python3
"""
Benign traffic generator for dynamically addressed Mininet hosts.

Usage:
    client_script.py <server_ip> <duration_seconds>

DHCP address assignment is performed by router_wsl_topo.py.
This script verifies connectivity and generates benign HTTP and TCP traffic.
"""

import json
import random
import subprocess
import sys
import time
import urllib.request


def get_ip_address():
    try:
        result = subprocess.run(
            ['ip', '-4', '-o', 'addr', 'show', 'dev', 'eth0'],
            capture_output=True,
            text=True,
            check=True
        )

        for line in result.stdout.splitlines():
            for field in line.split():
                if '/' in field and field[0].isdigit():
                    return field.split('/')[0]

    except Exception as exc:
        print(f'[client] IP check failed: {exc}')

    return None


def http_get(server_ip, timeout=3):
    try:
        with urllib.request.urlopen(
            f'http://{server_ip}/',
            timeout=timeout
        ) as response:
            return len(response.read())

    except Exception:
        return 0


def iperf_burst(server_ip, seconds):
    try:
        result = subprocess.run(
            [
                'iperf3', '-c', server_ip,
                '-p', '5201',
                '-t', str(seconds),
                '-J'
            ],
            capture_output=True,
            text=True,
            timeout=seconds + 5
        )

        data = json.loads(result.stdout)

        return data.get('end', {}).get(
            'sum_sent', {}
        ).get('bytes', 0)

    except Exception:
        return 0


def main():
    if len(sys.argv) != 3:
        print(
            'usage: client_script.py <server_ip> <duration_seconds>',
            file=sys.stderr
        )
        sys.exit(1)

    server_ip = sys.argv[1]
    duration = float(sys.argv[2])

    client_ip = get_ip_address()

    if not client_ip:
        print('[client] ERROR: No dynamically assigned IP address')
        sys.exit(1)

    print(f'[client] DHCP address: {client_ip}')
    print(f'[client] Application server: {server_ip}')
    print('[client] Starting benign traffic generation')

    end = time.time() + duration
    total_bytes = 0
    actions = 0
    http_actions = 0
    iperf_actions = 0

    while time.time() < end:

        if random.random() < 0.8:
            total_bytes += http_get(server_ip)
            http_actions += 1

        else:
            total_bytes += iperf_burst(
                server_ip,
                seconds=random.randint(1, 3)
            )
            iperf_actions += 1

        actions += 1
        time.sleep(random.uniform(1, 4))

    print(
        f'[client] completed: {actions} actions, '
        f'{http_actions} HTTP, {iperf_actions} iperf3, '
        f'~{total_bytes} bytes, IP={client_ip}'
    )


if __name__ == '__main__':
    main()