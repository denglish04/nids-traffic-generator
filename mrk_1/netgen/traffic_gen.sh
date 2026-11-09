#!/bin/bash
# Run this on a "client" host in Mininet, e.g. h1, h3, h4, h5, h6
# Usage: bash generate_traffic.sh <server_ip> [duration_seconds]
#
# Example: bash generate_traffic.sh 10.0.0.2 60

TARGET=${1:-10.0.0.2}
DURATION=${2:-60}
END=$((SECONDS + DURATION))

echo "Generating mixed traffic toward $TARGET for $DURATION seconds..."
echo "Target: HTTP=80, iperf=5001, iperf3=5201"
echo ""

# Make sure client tools exist
sudo apt install -y iperf iperf3 curl traceroute iputils-arping 2>/dev/null

while [ $SECONDS -lt $END ]; do

    ACTION=$((RANDOM % 6))

    case $ACTION in
        0)
            echo "[$(date +%T)] ping (4 packets)"
            ping -c 4 "$TARGET"
            ;;
        1)
            echo "[$(date +%T)] curl HTTP GET"
            curl -s -o /dev/null -w "HTTP status: %{http_code}, time: %{time_total}s\n" "http://$TARGET/"
            ;;
        2)
            echo "[$(date +%T)] iperf TCP burst (5s)"
            iperf -c "$TARGET" -t 5
            ;;
        3)
            echo "[$(date +%T)] iperf3 UDP burst (5s)"
            iperf3 -c "$TARGET" -u -t 5 -b 5M
            ;;
        4)
            echo "[$(date +%T)] traceroute"
            traceroute "$TARGET" 2>/dev/null || echo "(traceroute not available)"
            ;;
        5)
            echo "[$(date +%T)] arping (3 packets)"
            sudo arping -c 3 "$TARGET" 2>/dev/null || echo "(arping needs same-subnet target)"
            ;;
    esac

    echo "---"
    sleep $((RANDOM % 4 + 1))
done

echo "Done. Traffic generation finished."