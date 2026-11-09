#!/usr/bin/env python3
"""Generate a MiniEdit (.mn) topology: N switches in a ring, hosts split evenly.

Usage:
    python3 gen_miniedit_topo.py                    # 20 hosts, 5 switches -> topo.mn
    python3 gen_miniedit_topo.py -H 20 -S 5 -o my.mn
    python3 gen_miniedit_topo.py --launch           # generate, then start MiniEdit
"""
import argparse
import json
import subprocess
import sys


def build(num_hosts, num_switches, ring=True):
    hosts, switches, links = [], [], []

    # Controller (MiniEdit attaches switches to it via "default" connection)
    controllers = [{
        "opts": {"controllerProtocol": "tcp", "controllerType": "ref",
                 "hostname": "c0", "remoteIP": "127.0.0.1", "remotePort": 6633},
        "x": str(150 + (num_switches * 220) // 2), "y": "40",
    }]

    per_switch = num_hosts // num_switches
    extra = num_hosts % num_switches  # spread leftovers on the first switches
    h = 1

    for s in range(1, num_switches + 1):
        sx = 150 + (s - 1) * 220
        switches.append({
            "number": str(s),
            "opts": {"controllerConnection": "default", "hostname": f"s{s}",
                     "nodeNum": s, "switchType": "default"},
            "x": str(sx), "y": "200",
        })

        n = per_switch + (1 if s <= extra else 0)
        for i in range(n):
            hosts.append({
                "number": str(h),
                "opts": {"hostname": f"h{h}", "nodeNum": h, "sched": "host"},
                "x": str(sx - 90 + i * 60), "y": "380" if i % 2 == 0 else "450",
            })
            links.append({"dest": f"s{s}", "opts": {}, "src": f"h{h}"})
            h += 1

    # Switch-to-switch links: chain, closed into a ring if requested
    for s in range(1, num_switches):
        links.append({"dest": f"s{s + 1}", "opts": {}, "src": f"s{s}"})
    if ring and num_switches > 2:
        links.append({"dest": "s1", "opts": {}, "src": f"s{num_switches}"})

    return {
        "application": {
            "dpctl": "", "ipBase": "10.0.0.0/8",
            "netflow": {"nflowAddId": "0", "nflowTarget": "", "nflowTimeout": "600"},
            "openFlowVersions": {"ovsOf10": "1", "ovsOf11": "0",
                                 "ovsOf12": "0", "ovsOf13": "0"},
            "sflow": {"sflowHeader": "128", "sflowPolling": "30",
                      "sflowSampling": "400", "sflowTarget": ""},
            "startCLI": "0", "switchType": "ovs", "terminalType": "xterm",
        },
        "controllers": controllers,
        "hosts": hosts,
        "links": links,
        "switches": switches,
        "version": "2",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-H", "--hosts", type=int, default=20)
    p.add_argument("-S", "--switches", type=int, default=5)
    p.add_argument("-o", "--output", default="topo.mn")
    p.add_argument("--no-ring", action="store_true", help="chain instead of ring")
    p.add_argument("--launch", action="store_true", help="start MiniEdit afterwards")
    p.add_argument("--miniedit", default="miniedit.py",
                   help="path to miniedit.py (used with --launch)")
    a = p.parse_args()

    topo = build(a.hosts, a.switches, ring=not a.no_ring)
    with open(a.output, "w") as f:
        json.dump(topo, f, indent=2)
    print(f"Wrote {a.output}: {len(topo['hosts'])} hosts, "
          f"{len(topo['switches'])} switches, {len(topo['links'])} links")

    if a.launch:
        sys.exit(subprocess.call(["sudo", "python3", a.miniedit, a.output]))


if __name__ == "__main__":
    main()