#!/bin/bash
# Started automatically by router_wsl_topo.py on --server-host.
# Mininet hosts already run as root inside their namespace, so no sudo
# needed (and sudo may not even be configured in a minimal rootfs).

echo "[server] starting services on $(hostname) ..."

command -v python3 >/dev/null || { echo "[server] python3 not found"; exit 1; }
command -v iperf   >/dev/null || echo "[server] WARNING: iperf not found (apt install iperf)"
command -v iperf3  >/dev/null || echo "[server] WARNING: iperf3 not found (apt install iperf3)"

mkdir -p /tmp/www
echo "ok" > /tmp/www/index.html
cd /tmp/www || exit 1

python3 -m http.server 80 > /tmp/http_server.log 2>&1 &
echo "[server] http.server pid $!"

iperf -s -p 5001 > /tmp/iperf_server.log 2>&1 &
echo "[server] iperf pid $!"

iperf3 -s -p 5201 > /tmp/iperf3_server.log 2>&1 &
echo "[server] iperf3 pid $!"

echo "[server] ready"
# Keep this script alive; it's launched with a trailing '&' by the
# topology script, and gets pkill'd (http.server / iperf / iperf3) on cleanup.
wait