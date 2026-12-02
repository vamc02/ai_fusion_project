#!/usr/bin/env bash
# Play a bag through the node and report output rate, diagnostics and per-stage totals.
# Usage (inside the container, workspace built): scripts/run_bag_check.sh /bags/studentProject
set +u   # ROS setup scripts reference unset variables
set -m   # job control: background jobs must not ignore SIGINT
BAG=${1:?bag directory}
source /opt/ros/humble/setup.bash
source install/setup.bash
DUR=$(awk '/duration:/{getline; print int($2/1e9)+1; exit}' "$BAG/metadata.yaml")

ros2 launch radar_preprocessing radar_preprocessing.launch.py bag:="$BAG" play_delay:=3.0 \
  > /tmp/launch.log 2>&1 &
LAUNCH=$!
sleep 4
timeout $((DUR - 4)) ros2 topic hz /processed/radar --window 400 > /tmp/hz.log 2>&1 &
HZ=$!
[ -n "${EXTRA:-}" ] && { timeout 20 python3 -u $EXTRA > /tmp/extra.log 2>&1 & }
timeout $((DUR - 4)) ros2 topic hz /PointCloudDetection --window 400 > /tmp/hz_in.log 2>&1 &
sleep $((DUR / 2))
timeout 5 ros2 topic echo --once /radar/diagnostics > /tmp/diag.log 2>&1
timeout 5 ros2 topic echo --once --no-arr /processed/radar > /tmp/cloud.log 2>&1
wait $HZ
# wait for the bag player to exit, then give the node a moment to drain
for _ in $(seq 60); do grep -q 'ros2-2\]: process has finished' /tmp/launch.log && break; sleep 0.5; done
sleep 1
kill -INT $LAUNCH
for _ in $(seq 20); do kill -0 $LAUNCH 2>/dev/null || break; sleep 0.5; done
kill -TERM $LAUNCH 2>/dev/null; wait $LAUNCH

echo "===== ros2 topic hz /PointCloudDetection (input)"; grep -A1 'average rate' /tmp/hz_in.log | tail -2
echo "===== ros2 topic hz /processed/radar (output)"; grep -A1 'average rate' /tmp/hz.log | tail -2
echo "===== one diagnostics message";  grep -E 'key|value|message' /tmp/diag.log | paste - - | sed 's/  */ /g'
echo "===== one output cloud header"; head -30 /tmp/cloud.log | grep -E 'frame_id|sec|width|point_step|name'
echo "===== warnings/errors"; grep -E 'WARN|ERROR' /tmp/launch.log | grep -v rosout | sort | uniq -c | head
echo "===== node log"; grep -E 'radar_preprocessor|Summary|^  [a-z_]+ ' /tmp/launch.log | grep -vE 'process started' | tail -16
echo "===== extra"; cat /tmp/extra.log 2>/dev/null
