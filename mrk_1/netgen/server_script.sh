#!/bin/bash

# Application server for benign Mininet traffic.
# DHCP services are managed separately by router_wsl_topo.py.

set -u

echo "[server] starting application services..."
echo "[server] hostname: $(hostname)"

command -v python3 >/dev/null || {
    echo "[server] ERROR: python3 not found"
    exit 1
}

command -v iperf3 >/dev/null || {
    echo "[server] ERROR: iperf3 not found"
    exit 1
}

mkdir -p /tmp/www

echo "ok" > /tmp/www/index.html

cd /tmp/www || exit 1

# HTTP server
python3 -m http.server 80 \
    > /tmp/http_server.log 2>&1 &

echo "[server] HTTP server started, PID $!"

# iperf3 TCP server
iperf3 -s -p 5201 \
    > /tmp/iperf3_server.log 2>&1 &

echo "[server] iperf3 server started, PID $!"

echo "[server] application services ready"

wait