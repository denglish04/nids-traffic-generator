#!/usr/bin/env python3
"""
Routed Mininet topology reachable directly from the WSL shell.

Layout:
    WSL (root ns) --172.16.0.0/24-- r0 --10.0.1.0/24-- s1 -- h1..hN
                                     |  --10.0.2.0/24-- s2 -- h1..hN
                                     |  --10.0.3.0/24-- s3 -- h1..hN
                                     +  --10.0.4.0/24-- s4 -- h1..hN

r0 is a LinuxRouter (IP forwarding on). Each switch is its own broadcast
domain/subnet, hanging off r0 like spokes.
"""

import argparse
import os
import re
import signal
import subprocess
import sys
import threading
import time

from mininet.net import Mininet
from mininet.node import Node, OVSSwitch
from mininet.link import Link
from mininet.cli import CLI
from mininet.log import setLogLevel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, 'server_script.sh')
CLIENT_SCRIPT = os.path.join(BASE_DIR, 'client_script.py')

LEASE_IP_RE = re.compile(r'fixed-address\s+([\d.]+);')
TARGET_MARGIN = 500


def parse_args():
    p = argparse.ArgumentParser(
        description='Routed Mininet topology with benign traffic, optional attacks, and pcap capture.')
    p.add_argument('--switches', type=int, default=4,
                   help='number of switches / subnets (10.0.1.0/24 ... 10.0.N.0/24). Default 4.')
    p.add_argument('--hosts-per-switch', default='3',
                   help='hosts per switch: one number for all switches ("3") or a '
                        'comma list with one entry per switch ("3,5,2,4"). Default 3.')
    p.add_argument('--attacks', default='',
                   help='comma-separated attack names to launch (e.g. GET,SYN,UDP). '
                        'Empty = benign traffic only.')
    p.add_argument('--duration', type=int, default=300,
                   help='seconds the client scripts run (and, with --headless, how long the '
                        'simulation lasts). With --target-packets this is the max run time. '
                        'Default 300.')
    p.add_argument('--target-packets', type=int, default=0,
                   help='stop once this many packets are captured on r0 and trim the pcap to '
                        'exactly this many (e.g. 40000). Requires --headless. Default 0 = off.')
    p.add_argument('--output', default=BASE_DIR,
                   help='directory for the pcap (created if missing). Default: script directory.')
    p.add_argument('--capture-name', default='mixed_capture.pcap',
                   help='pcap file name inside --output. Default mixed_capture.pcap.')
    p.add_argument('--server-host', default='s1h1',
                   help='host that runs server_script.sh. Default s1h1.')
    p.add_argument('--headless', action='store_true',
                   help='no Mininet CLI: run for --duration seconds, then stop and clean up.')
    p.add_argument('--dhcp-renew-interval', type=int, default=30,
                   help='seconds between forced DHCP lease renewals. Default 30.')
    args = p.parse_args()

    counts = [int(x) for x in args.hosts_per_switch.split(',') if x.strip()]
    if len(counts) == 1:
        counts = counts * args.switches
    if len(counts) != args.switches:
        p.error(f'--hosts-per-switch has {len(counts)} entries but --switches is {args.switches}')
    if args.switches < 1 or any(c < 1 or c > 200 for c in counts):
        p.error('need at least 1 switch, and 1-200 hosts per switch')
    args.hosts_per_switch = counts

    if args.target_packets < 0:
        p.error('--target-packets must be >= 0')
    if args.target_packets and not args.headless:
        p.error('--target-packets needs --headless (the CLI has no stop condition)')

    args.attacks = [a.strip().upper() for a in args.attacks.split(',') if a.strip()]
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


def start_dhcp_servers(r0, switches):
    for i in range(1, switches + 1):
        iface = f'r0-eth{i}'
        gateway = f'10.0.{i}.1'
        pool_start = f'10.0.{i}.100'
        pool_end = f'10.0.{i}.200'

        lease_file = f'/tmp/dhcp_s{i}.leases'
        pid_file = f'/tmp/dhcp_s{i}.pid'
        log_file = f'/tmp/dhcp_s{i}.log'

        r0.cmd(f'rm -f {lease_file} {pid_file}')

        command = (
            f'dnsmasq --no-daemon '
            f'--interface={iface} '
            f'--bind-interfaces '
            f'--port=0 '
            f'--dhcp-authoritative '
            f'--dhcp-range={pool_start},{pool_end},255.255.255.0,2m '
            f'--dhcp-option=option:router,{gateway} '
            f'--dhcp-leasefile={lease_file} '
            f'--pid-file={pid_file} '
            f'> {log_file} 2>&1 &'
        )

        r0.cmd(command)
        print(f'[DHCP] Server started on {iface}: {pool_start}-{pool_end}, gateway {gateway}, lease 2m')


def start_dhcp_renewal_loop(net, interval_s, stop_event):
    while not stop_event.wait(interval_s):
        for host in net.hosts:
            if host.name == 'r0':
                continue
            iface = f'{host.name}-eth0'
            lease_file = f'/tmp/dhclient_{host.name}.leases'
            pid_file = f'/tmp/dhclient_{host.name}.pid'
            log_file = f'/tmp/dhclient_{host.name}_renew.log'

            try:
                if host.shell and not host.waiting:
                    host.cmd(
                        f'dhclient -r -pf {pid_file} {iface} > {log_file} 2>&1 && '
                        f'dhclient -1 -lf {lease_file} -pf {pid_file} {iface} >> {log_file} 2>&1'
                    )
                    host.defaultIntf().updateIP()
            except Exception as e:
                print(f'[DHCP] Renewal failed for {host.name}: {e}')

        print(f'[DHCP] Renewal cycle complete for {len(net.hosts) - 1} hosts (interval={interval_s}s)', flush=True)


def configure_dhcp_clients(net):
    for host in net.hosts:
        if host.name == 'r0':
            continue

        iface = f'{host.name}-eth0'
        lease_file = f'/tmp/dhclient_{host.name}.leases'
        pid_file = f'/tmp/dhclient_{host.name}.pid'
        log_file = f'/tmp/dhclient_{host.name}.log'

        host.cmd(f'rm -f {lease_file} {pid_file}')
        print(f'[DHCP] Requesting address for {host.name}...')

        host.cmd(
            f'dhclient -1 '
            f'-lf {lease_file} '
            f'-pf {pid_file} '
            f'{iface} > {log_file} 2>&1'
        )

        assigned_ip = None
        if os.path.exists(lease_file):
            with open(lease_file) as f:
                matches = LEASE_IP_RE.findall(f.read())
                if matches:
                    assigned_ip = matches[-1]

        if assigned_ip:
            host.defaultIntf().updateIP()
            print(f'[DHCP] {host.name} successfully obtained {assigned_ip}')
        else:
            print(f'[DHCP] ERROR: {host.name} did not obtain an address')
            if os.path.exists(log_file):
                print(host.cmd(f'cat {log_file}'))
            raise RuntimeError(f'DHCP address assignment failed for {host.name}')


def launch_attacks(net, attacks, server_ip, duration):
    print(f'[attacks] hook not implemented yet. Requested: {", ".join(attacks)}')


def fix_ownership(path):
    uid, gid = os.environ.get('SUDO_UID'), os.environ.get('SUDO_GID')
    if uid and gid and os.path.exists(path):
        os.chown(path, int(uid), int(gid))


def r0_packet_count(r0, ifaces):
    wanted = set(ifaces)
    total = 0
    for line in r0.cmd('cat /proc/net/dev').splitlines():
        if ':' not in line:
            continue
        name, data = line.split(':', 1)
        if name.strip() not in wanted:
            continue
        f = data.split()
        total += int(f[1]) + int(f[9])
    return total


def run(args):
    def _on_sigterm(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sigterm)

    capture_dir = args.output if args.output != BASE_DIR else os.path.join(BASE_DIR, 'groundtruth', 'captures')
    os.makedirs(capture_dir, exist_ok=True)
    fix_ownership(capture_dir)
    capture_file = os.path.join(capture_dir, args.capture_name)

    GROUND_TRUTH_FILENAMES = ['MHDDOS_log.txt', 'log_arpspoof.txt']
    attack_logs_dir = os.path.abspath(os.path.join(BASE_DIR, 'groundtruth', 'attack_logs'))
    os.makedirs(attack_logs_dir, exist_ok=True)
    fix_ownership(attack_logs_dir)
    for fname in GROUND_TRUTH_FILENAMES:
        ground_truth_file = os.path.join(attack_logs_dir, fname)
        if os.path.exists(ground_truth_file):
            os.remove(ground_truth_file)
            print(f'Cleared stale ground truth log: {ground_truth_file}')

    net = Mininet(switch=OVSSwitch, controller=None)
    r0 = net.addHost('r0', cls=LinuxRouter, ip=None)

    switches = []
    for i, host_count in enumerate(args.hosts_per_switch, 1):
        sw = net.addSwitch(f's{i}', failMode='standalone')
        switches.append(sw)
        gw_ip = f'10.0.{i}.1/24'
        net.addLink(sw, r0, intfName2=f'r0-eth{i}', params2={'ip': gw_ip})

        for h in range(1, host_count + 1):
            host = net.addHost(f's{i}h{h}', ip=None)
            net.addLink(host, sw)

    net.build()
    net.start()

    start_dhcp_servers(r0, args.switches)
    time.sleep(2)

    root = Node('root', inNamespace=False)
    Link(root, r0, intfName1='root-eth0', intfName2='r0-eth0')
    root.cmd('ip addr add 172.16.0.2/24 dev root-eth0')
    root.cmd('ip link set root-eth0 up')
    r0.cmd('ip addr add 172.16.0.1/24 dev r0-eth0')
    r0.cmd('ip link set r0-eth0 up')
    r0.cmd('ip route add default via 172.16.0.2')
    root.cmd('sysctl -w net.ipv4.ip_forward=1')

    for i in range(1, args.switches + 1):
        root.cmd(f'ip route add 10.0.{i}.0/24 via 172.16.0.1')

    root.cmd('iptables -P FORWARD ACCEPT')

    print(f'\nWSL side is now on 172.16.0.2/24 via root-eth0, with routes to 10.0.1.0/24 ... 10.0.{args.switches}.0/24 via r0.')

    mirror_ifaces = []
    for i, sw in enumerate(switches, start=1):
        mon_iface = f'mon{i}-eth0'
        sw_mon_port = f's{i}-mon'
        Link(root, sw, intfName1=mon_iface, intfName2=sw_mon_port)
        root.cmd(f'ip link set {mon_iface} up')
        sw.cmd(f'ovs-vsctl -- --id=@p get port {sw_mon_port} '
               f'-- --id=@m create mirror name=s{i}-mirror select-all=true output-port=@p '
               f'-- set bridge s{i} mirrors=@m')
        mirror_ifaces.append(mon_iface)
        print(f'Mirror tap on s{i}: all traffic on s{i} -> {mon_iface} (WSL side)')

    capture_ifaces = [f'r0-eth{i}' for i in range(0, args.switches + 1)] + mirror_ifaces
    temp_captures = [os.path.join(args.output, f'_tmp_{iface}.pcap') for iface in capture_ifaces]

    dhcp_stop = threading.Event()

    try:
        if os.path.exists(SERVER_SCRIPT):
            os.chmod(SERVER_SCRIPT, 0o755)
        if os.path.exists(CLIENT_SCRIPT):
            os.chmod(CLIENT_SCRIPT, 0o755)

        print(f'\nStarting packet capture on r0 interfaces + mirror taps {capture_ifaces} -> merging into {capture_file}')
        for iface, tmp in zip(capture_ifaces, temp_captures):
            runner = root if iface.startswith('mon') else r0
            runner.cmd(f'tcpdump -Z root -i {iface} -w {tmp} &')
        time.sleep(1)

        print('\nStarting DHCP address assignment...')
        configure_dhcp_clients(net)
        print('DHCP address assignment completed.\n')

        if args.dhcp_renew_interval > 0:
            renewal_thread = threading.Thread(
                target=start_dhcp_renewal_loop,
                args=(net, args.dhcp_renew_interval, dhcp_stop),
                daemon=True,
            )
            renewal_thread.start()
            print(f'[DHCP] Forced renewal loop started (every {args.dhcp_renew_interval}s)\n')

        server_node = net.get(args.server_host)
        server_ip = server_node.IP()
        if not server_ip or server_ip == '0.0.0.0':
            raise RuntimeError(
                f'{args.server_host} has no usable IP after DHCP ({server_ip!r}) -- '
                f'cannot start server_script.sh or point clients at it.'
            )

        print(f'Starting server_script.sh on {args.server_host} ({server_ip})...')
        server_node.cmd(f'{SERVER_SCRIPT} > /tmp/{args.server_host}_server.log 2>&1 &')
        time.sleep(2)

        r0_only_ifaces = [f'r0-eth{i}' for i in range(0, args.switches + 1)]
        baseline = r0_packet_count(r0, r0_only_ifaces)

        print(f'Starting client_script.py on every host except {args.server_host}...')
        for host in net.hosts:
            if host.name == args.server_host:
                continue
            host.cmd(f'{CLIENT_SCRIPT} {server_ip} {args.duration} > /tmp/{host.name}_client.log 2>&1 &')

        if args.attacks:
            launch_attacks(net, args.attacks, server_ip, args.duration)

        print(f'\nAll {len(net.hosts) - 1} clients are now hitting {args.server_host} ({server_ip}) for up to {args.duration}s.')
        sys.stdout.flush()

        if args.headless and args.target_packets:
            goal = args.target_packets + TARGET_MARGIN
            print(f'Headless mode: running until {args.target_packets} packets captured...')
            sys.stdout.flush()
            start = time.time()
            last_report = 0
            while True:
                captured = r0_packet_count(r0, r0_only_ifaces) - baseline
                if captured >= goal:
                    print(f'[budget] reached {captured} packets after {time.time() - start:.0f}s')
                    break
                if time.time() - start > args.duration:
                    print(f'[budget] WARNING: timeout after {args.duration}s with {captured}/{args.target_packets} packets.')
                    break
                if time.time() - last_report >= 10:
                    print(f'[budget] {captured}/{args.target_packets} packets...')
                    sys.stdout.flush()
                    last_report = time.time()
                time.sleep(1)
        elif args.headless:
            print(f'Headless mode: running for {args.duration}s, then cleaning up...')
            sys.stdout.flush()
            time.sleep(args.duration + 5)
        else:
            CLI(net)
    except KeyboardInterrupt:
        print('\nInterrupted, cleaning up...')
    finally:
        print('\nStopping capture and traffic generators...')
        sys.stdout.flush()

        dhcp_stop.set()
        time.sleep(1)

        # 1. Gracefully stop tcpdump so packets in the kernel buffer flush to disk
        subprocess.run(['pkill', '-SIGINT', '-f', 'tcpdump'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2)  # Allow tcpdump time to write buffers out to .pcap files

        # 2. Stop any lingering python client scripts
        subprocess.run(['pkill', '-f', 'client_script.py'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # 3. Collect non-empty temporary capture files
        existing = [t for t in temp_captures if os.path.exists(t) and os.path.getsize(t) > 24]
        print(f'[cleanup] Valid temporary captures found to merge: {len(existing)}')

        if existing:
            # 4. Merge all per-interface captures into mixed_capture.pcap
            print(f'[cleanup] Merging {len(existing)} temp pcaps into {capture_file}...')
            merge_cmd = ['mergecap', '-w', capture_file] + existing
            res = subprocess.run(merge_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            
            if res.returncode == 0:
                print(f'[cleanup] Successfully created merged capture: {capture_file}')
            else:
                print(f'[cleanup] mergecap failed: {res.stderr.strip()}')

            # 5. Remove temporary capture files
            for t in temp_captures:
                if os.path.exists(t):
                    try:
                        os.remove(t)
                    except Exception:
                        pass
        else:
            print('[cleanup] WARNING: No valid temporary pcap files were captured!')

        # 6. Stop Mininet network topology
        try:
            net.stop()
        except Exception as e:
            print(f'[cleanup] Mininet shutdown warning: {e}')

        # 7. Clean up WSL virtual interfaces
        try:
            for mon_iface in mirror_ifaces:
                subprocess.run(['ip', 'link', 'del', mon_iface], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(['ip', 'link', 'del', 'root-eth0'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            print(f'[cleanup] Interface cleanup warning: {e}')

        try:
            fix_ownership(capture_file)
            print(f'Done. Capture saved to {capture_file}')
        except Exception as e:
            print(f'[cleanup] Ownership correction failed: {e}')


if __name__ == '__main__':
    setLogLevel('info')
    run(parse_args())
