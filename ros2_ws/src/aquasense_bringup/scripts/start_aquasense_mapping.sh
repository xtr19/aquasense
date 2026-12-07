#!/usr/bin/env bash

set -e

cd ~/aquasense_ws

source /opt/ros/humble/setup.bash
source ~/holoocean_ros_ws/install/setup.bash
source ~/aquasense_ws/install/setup.bash

echo "============================================================"
echo "       AQUASENSE LIVE 3D MAPPING SYSTEM"
echo "============================================================"

echo "[1/3] Starting complete HoloOcean + AQUASENSE stack..."

ros2 launch aquasense_bringup full_holoocean_mission.launch.py &
STACK_PID=$!

sleep 12

echo "[2/3] Starting live 3D mapper..."

ros2 run aquasense_mapping live_3d_mapper &
MAPPER_PID=$!

sleep 5

echo "[3/3] Starting RViz..."

rviz2 -d ~/aquasense_ws/src/aquasense_bringup/config/aquasense_live_3d.rviz &
RVIZ_PID=$!

echo ""
echo "============================================================"
echo " AQUASENSE LIVE MAPPING IS RUNNING"
echo "============================================================"
echo " Survey area : 2000 m x 2000 m"
echo " Terrain     : LIVE 3D"
echo " DVL         : LIVE"
echo " Fusion      : LIVE"
echo " AI          : LIVE"
echo " Targets     : LIVE"
echo " RViz        : LIVE"
echo "============================================================"
echo ""
echo "Press Ctrl+C to stop this launcher."

trap '
echo ""
echo "Stopping AQUASENSE..."
kill $RVIZ_PID 2>/dev/null || true
kill $MAPPER_PID 2>/dev/null || true
kill $STACK_PID 2>/dev/null || true
pkill -9 rviz2 2>/dev/null || true
pkill -9 -f holoocean_node 2>/dev/null || true
echo "Stopped."
' INT TERM

wait
