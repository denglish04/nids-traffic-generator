#!/bin/bash
# Run this on a "server" host in Mininet, e.g. h2
# Right-click h2 in MiniEdit -> Terminal, then: bash server_setup.sh

echo "Starting services on $(hostname)..."

# Make sure tools are installed (only needs to happen once, shared filesystem)
sudo apt install -y python3 iperf iperf3 2>/dev/null

# HTTP server on port 80 (background)
sudo python3 -m http.server 80 > /tmp/http_server.log 2>&1 &
echo "HTTP server started on port 80 (PID $!)"

# iperf (legacy) server on default port 5001 (background)
iperf -s > /tmp/iperf_server.log 2>&1 &
echo "iperf server started on port 5001 (PID $!)"

# iperf3 server on port 5201 (background) - gives you a UDP-capable option too
iperf3 -s > /tmp/iperf3_server.log 2>&1 &
echo "iperf3 server started on port 5201 (PID $!)"

echo ""
echo "This host's IP addresses:"
ip -4 addr show | grep inet | grep -v 127.0.0.1

echo ""
echo "Servers running. Leave this terminal open."
echo "To stop everything later: sudo pkill -f 'http.server'; pkill iperf; pkill iperf3"