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
need the Windows-side route (from earlier) if you want to reach these
hosts from Windows/laptop rather than from inside the WSL shell itself.

Run:  sudo python3 router_wsl_topo.py
Then, in a SEPARATE WSL terminal (not the Mininet CLI):
    ip addr show root-eth0        # confirm 172.16.0.2/24 is there
    ping 10.0.1.100                # -> routed through r0 automatically
"""

import os
import time

from mininet.net import Mininet
from mininet.node import Node, OVSSwitch
from mininet.link import Link
from mininet.cli import CLI
from mininet.log import setLogLevel

HOSTS_PER_SWITCH = 3   # bump this up (or vary per-switch like your generator did)
NUM_SWITCHES = 4

# --- Boot-time traffic generation + capture -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_HOST = 's1h1'                     # which host runs the server
TRAFFIC_DURATION = 300                   # seconds each client script runs
SERVER_SCRIPT = os.path.join(BASE_DIR, 'server_script.sh')
CLIENT_SCRIPT = os.path.join(BASE_DIR, 'client_script.py')
CAPTURE_FILE = os.path.join(BASE_DIR, 'mixed_capture.pcap')


class LinuxRouter(Node):
    def config(self, **params):
        super(LinuxRouter, self).config(**params)
        self.cmd('sysctl -w net.ipv4.ip_forward=1')

    def terminate(self):
        self.cmd('sysctl -w net.ipv4.ip_forward=0')
        super(LinuxRouter, self).terminate()


def run():
    net = Mininet(switch=OVSSwitch, controller=None)

    r0 = net.addHost('r0', cls=LinuxRouter, ip=None)

    switches = {}
    for i in range(1, NUM_SWITCHES + 1):
        sw = net.addSwitch(f's{i}', failMode='standalone')  # self-learning, no controller
        switches[i] = sw

        subnet = f'10.0.{i}.0/24'
        gw_ip = f'10.0.{i}.1/24'
        link = net.addLink(sw, r0, intfName2=f'r0-eth{i}',
                            params2={'ip': gw_ip})

        for h in range(1, HOSTS_PER_SWITCH + 1):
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

    # Route every switch's subnet from WSL through r0 -- all four are one hop
    # away via r0, including s1's; root-eth0 only puts WSL on the OUTSIDE
    # (172.16.0.0/24) leg, not directly on any switch's subnet.
    for i in range(1, NUM_SWITCHES + 1):
        root.cmd(f'ip route add 10.0.{i}.0/24 via 172.16.0.1')

    # WSL2 (esp. with Docker Desktop's integration) sometimes ships a
    # default-DROP FORWARD policy, which silently eats transiting packets
    # even when r0 itself is configured correctly. Force it open.
    root.cmd('iptables -P FORWARD ACCEPT')

    print("\nWSL side is now on 172.16.0.2/24 via root-eth0, with routes")
    print(f"to 10.0.1.0/24 through 10.0.{NUM_SWITCHES}.0/24 already added.")

    # --- Everything below runs automatically at "boot" -- no manual ---
    # --- right-click-terminal steps needed in MiniEdit/the CLI.      ---
    os.chmod(SERVER_SCRIPT, 0o755)
    os.chmod(CLIENT_SCRIPT, 0o755)

    server_node = net.get(SERVER_HOST)
    server_ip = server_node.IP()

    print(f"\nStarting server_script.sh on {SERVER_HOST} ({server_ip})...")
    server_node.cmd(f'{SERVER_SCRIPT} > /tmp/{SERVER_HOST}_server.log 2>&1 &')
    time.sleep(2)  # give http/iperf servers a moment to bind before clients hit them

    print(f"Starting packet capture on r0 (all interfaces) -> {CAPTURE_FILE}")
    r0.cmd(f'tcpdump -i any -w {CAPTURE_FILE} &')
    time.sleep(1)  # let tcpdump attach before traffic starts flowing

    print(f"Starting client_script.py on every host except {SERVER_HOST}...")
    for host in net.hosts:
        if host.name == SERVER_HOST:
            continue
        host.cmd(f'{CLIENT_SCRIPT} {server_ip} {TRAFFIC_DURATION} '
                 f'> /tmp/{host.name}_client.log 2>&1 &')

    print(f"\nAll {len(net.hosts) - 1} clients are now hitting {SERVER_HOST} "
          f"({server_ip}) for {TRAFFIC_DURATION}s, captured to {CAPTURE_FILE}.")
    print("From Windows, try: ping 10.0.1.11   # first host on s1's subnet\n")

    try:
        CLI(net)
    finally:
        print("\nStopping capture and traffic generators...")
        r0.cmd('pkill -SIGTERM tcpdump')
        time.sleep(1)  # let tcpdump flush and close mixed_capture.pcap cleanly
        for host in net.hosts:
            host.cmd('pkill -f client_script.py')
            host.cmd('pkill -f server_script.sh')

        for i in range(1, NUM_SWITCHES + 1):
            root.cmd(f'ip route del 10.0.{i}.0/24 via 172.16.0.1')
        root.cmd('ip link del root-eth0')  # veth pair; removes both ends
        net.stop()


if __name__ == '__main__':
    setLogLevel('info')
    run()