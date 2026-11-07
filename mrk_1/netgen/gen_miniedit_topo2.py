#!/usr/bin/env python3
"""Generate a large MiniEdit (.mn) topology with several controllers.

Defaults: 150 hosts, 4 switches (chain), 3 controllers (ref, ovsc, ref).
Switches are assigned to controllers round-robin.

Examples:
    python3 gen_miniedit_topo2.py -o topo_big.mn
    python3 gen_miniedit_topo2.py -S 2 -o two_switch.mn
    python3 gen_miniedit_topo2.py -C ref,ovsc,remote:127.0.0.1:6653

Controller spec (-C, comma separated):
    ref                      OpenFlow reference controller (auto port)
    ovsc                     OVS controller (auto port)
    remote:IP:PORT           external controller (Ryu, ONOS, ...) you run yourself
"""
import argparse
import json


def parse_controllers(spec):
    out, port = [], 6633
    for i, item in enumerate(spec.split(",")):
        parts = item.strip().split(":")
        kind = parts[0]
        if kind not in ("ref", "ovsc", "remote"):
            raise SystemExit(f"Unknown controller type: {kind}")
        if kind == "remote":
            ip = parts[1] if len(parts) > 1 else "127.0.0.1"
            p = int(parts[2]) if len(parts) > 2 else 6653
        else:
            ip, p = "127.0.0.1", port
            port += 1  # local controllers need distinct ports
        out.append({"name": f"c{i}", "type": kind, "ip": ip, "port": p})
    return out


def build(num_hosts, num_switches, ctrl_specs, ring=False, cols=10,
          server_cmd="", client_cmd="", num_servers=0):
    per = num_hosts // num_switches
    extra = num_hosts % num_switches
    counts = [per + (1 if s < extra else 0) for s in range(num_switches)]

    col_gap, row_gap = 45, 45
    block_w = cols * col_gap + 60
    total_w = block_w * num_switches

    controllers, switches, hosts, links = [], [], [], []

    for i, c in enumerate(ctrl_specs):
        controllers.append({
            "opts": {"controllerProtocol": "tcp", "controllerType": c["type"],
                     "hostname": c["name"], "remoteIP": c["ip"],
                     "remotePort": c["port"]},
            "x": str(int(total_w * (i + 0.5) / len(ctrl_specs))), "y": "40",
        })

    h = 1
    for s in range(num_switches):
        sn = s + 1
        bx = s * block_w + 40
        ctrl = ctrl_specs[s % len(ctrl_specs)]["name"]  # round-robin

        switches.append({
            "number": str(sn),
            "opts": {"controllers": [ctrl], "hostname": f"s{sn}",
                     "nodeNum": sn, "switchType": "default"},
            "x": str(bx + block_w // 2 - 30), "y": "200",
        })
        # NOTE: controller attachment comes from the switch's "controllers"
        # list above; do NOT add controller entries to "links" (MiniEdit
        # would build them as real data links).

        for i in range(counts[s]):
            tmpl = server_cmd if h <= num_servers else client_cmd
            opts = {"hostname": f"h{h}", "nodeNum": h, "sched": "host"}
            if tmpl:
                opts["startCommand"] = (tmpl.replace("{n}", str(h))
                                        .replace("{name}", f"h{h}")
                                        .replace("{ip}", f"10.0.0.{h}"))
            hosts.append({
                "number": str(h),
                "opts": opts,
                "x": str(bx + (i % cols) * col_gap),
                "y": str(320 + (i // cols) * row_gap),
            })
            links.append({"dest": f"s{sn}", "opts": {}, "src": f"h{h}"})
            h += 1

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
        "controllers": controllers, "hosts": hosts,
        "links": links, "switches": switches, "version": "2",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-H", "--hosts", type=int, default=150)
    p.add_argument("-S", "--switches", type=int, default=4)
    p.add_argument("-C", "--controllers", default="ref,ovsc,ref")
    p.add_argument("-o", "--output", default="topo_big.mn")
    p.add_argument("--ring", action="store_true",
                   help="close switches into a ring (risk of broadcast storms)")
    p.add_argument("--servers", type=int, default=0,
                   help="first N hosts run --server-cmd, the rest run --client-cmd")
    p.add_argument("--server-cmd", default="",
                   help='start command for server hosts, e.g. "nohup bash /path/server_script.sh >/tmp/{name}.log 2>&1 &"')
    p.add_argument("--client-cmd", default="",
                   help='start command for all other hosts. Placeholders: {n} {name} {ip}')
    a = p.parse_args()

    topo = build(a.hosts, a.switches, parse_controllers(a.controllers), a.ring,
                 server_cmd=a.server_cmd, client_cmd=a.client_cmd,
                 num_servers=a.servers)
    with open(a.output, "w") as f:
        json.dump(topo, f, indent=2)
    print(f"Wrote {a.output}: {len(topo['hosts'])} hosts, "
          f"{len(topo['switches'])} switches, "
          f"{len(topo['controllers'])} controllers, {len(topo['links'])} links")


if __name__ == "__main__":
    main()