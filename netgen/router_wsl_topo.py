#!/usr/bin/env python3
"""
Routed Mininet topology reachable directly from the WSL shell.

Layout:
    WSL (root ns) --172.16.0.0/24-- r0 --10.0.1.0/24-- s1 -- h1..hN
                                     |  --10.0.2.0/24-- s2 -- h1..hN
                                     |  --10.0.3.0/24-- s3 -- h1..hN
                                     +  --10.0.4.0/24-- s4 -- h1..hN

r0 is a LinuxRouter (IP forwarding on). Each switch is its own broadcast
domain/subnet, hanging off r0 like spokes (no switch-to-switch chaining,
since that would just merge them back into one flat L2 segment).

WSL gets a real interface (root-eth0, 172.16.0.2/24) directly on r0's
"outside" leg -- no Windows-side route needed for THIS terminal. You still
need the Windows-side route if you want to reach these hosts from
Windows/laptop rather than from inside the WSL shell itself.

Packet capture: instead of a single `tcpdump -i any` on r0 (which produces
"Linux cooked v2" / SLL2 framing that tools like NFStream can't parse), we
run one tcpdump per real interface on r0 (r0-eth0 .. r0-ethN), each of which
captures proper Ethernet framing, then merge them into one chronological
pcap with `mergecap` once the run stops. Requires `mergecap` (ships with
Wireshark/tshark): `sudo apt install wireshark-common` if missing.

Traffic: every sXhY host except --server-host runs client_script.py
(benign HTTP + iperf3 traffic) against the server for --duration seconds.
r0 itself never runs client/server traffic -- it's the router, not an
endpoint. This script generates benign traffic only; run whatever attack
you want separately (e.g. from a second WSL terminal, same as before) and
label it yourself against the resulting pcap's timestamps.

Examples:
    sudo python3 router_wsl_topo.py                       # 4 switches x 3 hosts, CLI at the end
    sudo python3 router_wsl_topo.py --switches 6 --hosts-per-switch 2,4,3,3,5,2
    sudo python3 router_wsl_topo.py --duration 120 --headless

Then, in a SEPARATE WSL terminal (not the Mininet CLI):
    ip addr show root-eth0        # confirm 172.16.0.2/24 is there
    ping 10.0.1.11                # -> routed through r0 automatically
"""

import argparse
import os
import signal
import subprocess
import sys
import time

from mininet.net import Mininet
from mininet.node import Node, OVSSwitch
from mininet.link import Link
from mininet.cli import CLI
from mininet.log import setLogLevel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, 'server_script.sh')
CLIENT_SCRIPT = os.path.join(BASE_DIR, 'client_script.py')


def parse_args():
    p = argparse.ArgumentParser(
        description='Routed Mininet topology with benign traffic and pcap capture.')
    p.add_argument('--switches', type=int, default=4,
                   help='number of switches / subnets (10.0.1.0/24 ... 10.0.N.0/24). Default 4.')
    p.add_argument('--hosts-per-switch', default='3',
                   help='hosts per switch: one number for all switches ("3") or a '
                        'comma list with one entry per switch ("3,5,2,4"). Default 3.')
    p.add_argument('--duration', type=int, default=300,
                   help='seconds the client scripts run (and, with --headless, how long the '
                        'simulation lasts). Default 300.')
    p.add_argument('--output', default=BASE_DIR,
                   help='directory for the pcap (created if missing). Default: script directory.')
    p.add_argument('--capture-name', default='mixed_capture.pcap',
                   help='pcap file name inside --output. Default mixed_capture.pcap.')
    p.add_argument('--server-host', default='s1h1',
                   help='host that runs server_script.sh. Default s1h1.')
    p.add_argument('--headless', action='store_true',
                   help='no Mininet CLI: run for --duration seconds, then stop and clean up. '
                        'Required when launched from the TUI (no keyboard attached).')
    args = p.parse_args()

    # Expand --hosts-per-switch into a list with one entry per switch.
    counts = [int(x) for x in args.hosts_per_switch.split(',') if x.strip()]
    if len(counts) == 1:
        counts = counts * args.switches
    if len(counts) != args.switches:
        p.error(f'--hosts-per-switch has {len(counts)} entries but --switches is {args.switches}')
    if args.switches < 1 or any(c < 1 or c > 200 for c in counts):
        p.error('need at least 1 switch, and 1-200 hosts per switch')
    args.hosts_per_switch = counts

    args.output = os.path.abspath(args.output)

    valid_hosts = {f's{i}h{h}' for i, c in enumerate(counts, 1) for h in range(1, c + 1)}
    if args.server_host not in valid_hosts:
        p.error(f'--server-host {args.server_host} is not in this topology')
    return args


class LinuxRouter(Node):
    def config(self, **params):
        super(LinuxRouter, self).config(**params)
        self.cmd('sysctl -w net.ipv4.ip_forward=1')

    def terminate(self):
        self.cmd('sysctl -w net.ipv4.ip_forward=0')
        super(LinuxRouter, self).terminate()


def traffic_hosts(net, server_host):
    """Real sXhY endpoints eligible to run benign traffic -- excludes the
    server itself and r0, which is the router, not an endpoint."""
    return [h for h in net.hosts if h.name != server_host and h.name != 'r0']


def fix_ownership(path):
    """If run via sudo, hand the file back to the invoking user."""
    uid, gid = os.environ.get('SUDO_UID'), os.environ.get('SUDO_GID')
    if uid and gid and os.path.exists(path):
        os.chown(path, int(uid), int(gid))


def run(args):
    # Turn SIGTERM (what the TUI's Stop button sends) into the same cleanup path as Ctrl+C.
    # Once cleanup has started, a repeat signal (e.g. a double-click on Stop) is
    # ignored instead of raising a second KeyboardInterrupt, which would otherwise
    # land inside the `finally` block below (e.g. mid-mergecap) with no surrounding
    # try/except, crash the script, and leave Mininet state half torn-down.
    cleaning_up = False

    def _on_sigterm(signum, frame):
        if not cleaning_up:
            raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _on_sigterm)
    signal.signal(signal.SIGINT, _on_sigterm)

    os.makedirs(args.output, exist_ok=True)
    fix_ownership(args.output)
    capture_file = os.path.join(args.output, args.capture_name)

    net = Mininet(switch=OVSSwitch, controller=None)

    r0 = net.addHost('r0', cls=LinuxRouter, ip=None)

    for i, host_count in enumerate(args.hosts_per_switch, 1):
        sw = net.addSwitch(f's{i}', failMode='standalone')  # self-learning, no controller
        gw_ip = f'10.0.{i}.1/24'
        net.addLink(sw, r0, intfName2=f'r0-eth{i}', params2={'ip': gw_ip})

        for h in range(1, host_count + 1):
            host = net.addHost(f's{i}h{h}',
                               ip=f'10.0.{i}.{h + 10}/24',
                               defaultRoute=f'via 10.0.{i}.1')
            net.addLink(host, sw)

    net.build()
    net.start()

    # --- Attach the real WSL namespace as another spoke on r0 ---
    root = Node('root', inNamespace=False)
    Link(root, r0, intfName1='root-eth0', intfName2='r0-eth0')
    root.cmd('ip addr add 172.16.0.2/24 dev root-eth0')
    root.cmd('ip link set root-eth0 up')
    r0.cmd('ip addr add 172.16.0.1/24 dev r0-eth0')
    r0.cmd('ip link set r0-eth0 up')
    r0.cmd('ip route add default via 172.16.0.2')
    root.cmd('sysctl -w net.ipv4.ip_forward=1')

    # Route every switch's subnet from WSL through r0.
    for i in range(1, args.switches + 1):
        root.cmd(f'ip route add 10.0.{i}.0/24 via 172.16.0.1')

    # WSL2 (esp. with Docker Desktop's integration) sometimes ships a
    # default-DROP FORWARD policy, which silently eats transiting packets
    # even when r0 itself is configured correctly. Force it open.
    root.cmd('iptables -P FORWARD ACCEPT')

    print(f'\nWSL side is now on 172.16.0.2/24 via root-eth0, with routes to '
          f'10.0.1.0/24 ... 10.0.{args.switches}.0/24 via r0.')

    # Interfaces on r0 to capture: r0-eth0 (WSL spoke) through r0-ethN (one per switch).
    # Captured individually (real Ethernet framing) instead of `-i any`
    # (which produces unparsable-by-NFStream "Linux cooked v2" framing),
    # then merged into one chronological pcap once the run stops.
    capture_ifaces = [f'r0-eth{i}' for i in range(0, args.switches + 1)]
    temp_captures = [os.path.join(args.output, f'_tmp_{iface}.pcap') for iface in capture_ifaces]

    try:
        os.chmod(SERVER_SCRIPT, 0o755)
        os.chmod(CLIENT_SCRIPT, 0o755)

        server_node = net.get(args.server_host)
        server_ip = server_node.IP()

        print(f'\nStarting server_script.sh on {args.server_host} ({server_ip})...')
        server_node.cmd(f'{SERVER_SCRIPT} > /tmp/{args.server_host}_server.log 2>&1 &')
        time.sleep(2)  # give http/iperf servers a moment to bind before clients hit them

        print(f'Starting packet capture on r0 interfaces {capture_ifaces} -> merging into {capture_file}')
        for iface, tmp in zip(capture_ifaces, temp_captures):
            # -Z root: keep tcpdump from dropping to the "tcpdump" user, which can't
            # write into your home or /mnt/c folders.
            r0.cmd(f'tcpdump -Z root -i {iface} -w {tmp} &')
        time.sleep(1)  # let tcpdump attach before traffic starts flowing

        benign_hosts = traffic_hosts(net, args.server_host)
        print(f'Starting client_script.py on {len(benign_hosts)} benign host(s) '
              f'(excluding {args.server_host} and r0)...')
        for host in benign_hosts:
            host.cmd(f'{CLIENT_SCRIPT} {server_ip} {args.duration} '
                     f'> /tmp/{host.name}_client.log 2>&1 &')

        print(f'\n{len(benign_hosts)} benign client(s) are now hitting '
              f'{args.server_host} ({server_ip}) for {args.duration}s, '
              f'captured to {capture_file}.')
        print('From Windows, try: ping 10.0.1.11   # first host on s1\'s subnet')
        print('To attack, run your own traffic from a SEPARATE WSL terminal while '
              'this is running, and label it yourself against the capture timestamps.\n')
        sys.stdout.flush()

        if args.headless:
            print(f'Headless mode: running for {args.duration}s, then cleaning up...')
            sys.stdout.flush()
            time.sleep(args.duration + 5)  # small buffer so clients finish before capture stops
        else:
            CLI(net)
    except KeyboardInterrupt:
        print('\nInterrupted, cleaning up...')
    finally:
        cleaning_up = True  # ignore any further Stop/Ctrl+C from here on; see _on_sigterm above
        print('\nStopping capture and traffic generators...')
        r0.cmd('pkill -SIGTERM tcpdump')
        time.sleep(1)  # let tcpdump flush and close the pcap cleanly

        existing = [t for t in temp_captures if os.path.exists(t) and os.path.getsize(t) > 24]
        if existing:
            print(f'Merging {len(existing)} per-interface captures -> {capture_file}')
            subprocess.run(['mergecap', '-w', capture_file] + existing, check=True)
            for t in existing:
                os.remove(t)
        else:
            print('WARNING: no per-interface capture files found to merge')

        for host in net.hosts:
            host.cmd('pkill -f client_script.py')
            host.cmd('pkill -f server_script.sh')

        for i in range(1, args.switches + 1):
            root.cmd(f'ip route del 10.0.{i}.0/24 via 172.16.0.1')
        root.cmd('ip link del root-eth0')  # veth pair; removes both ends
        net.stop()
        fix_ownership(capture_file)
        print(f'Done. Capture saved to {capture_file}')


if __name__ == '__main__':
    setLogLevel('info')
    run(parse_args())