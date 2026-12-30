#!/usr/bin/env bash
# Open the whole pipeline in one tmux window: a pane per launch file, plus RViz2 and the bag.
# Every command is already typed in; go to each pane in order and press Enter.
#
#   scripts/tmux.sh                  # start, or return to it if it is already open
#   scripts/tmux.sh studentProject1  # with another bag
#   STAMP_OFFSET=0 scripts/tmux.sh studentProject3   # bag whose lidar is already on Unix time
#   scripts/tmux.sh stop             # close the panes and the container
set -euo pipefail

# Until a re-login after joining the docker group, docker only works through `sg docker`.
if ! docker info >/dev/null 2>&1; then
    exec sg docker -c "$(printf '%q ' "$0" "$@")"
fi

SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION=fusion
export IMAGE="${IMAGE:-ai_fusion:$([ "$(uname -m)" = aarch64 ] && echo jetson || echo amd64)}"
export BAGS="${BAGS:-$HOME/rosbags}"
# Overrides lidar_preprocessing's and the odometry's stamp_offset when set (0 for
# studentProject3 and 4).
STAMP_OFFSET="${STAMP_OFFSET:-}"

open_session() {
    if [ -n "${TMUX:-}" ]; then
        exec tmux switch-client -t "=$SESSION"
    fi
    exec tmux attach-session -t "=$SESSION"
}

if [ "${1:-}" = stop ]; then
    container="$(tmux show-environment -t "=$SESSION" CONTAINER 2>/dev/null | cut -d= -f2 || true)"
    if [ -n "$container" ]; then
        docker kill "$container" >/dev/null 2>&1 || true
    fi
    tmux kill-session -t "=$SESSION" 2>/dev/null || echo "No $SESSION session is open."
    exit 0
fi

if tmux has-session -t "=$SESSION" 2>/dev/null; then
    open_session
fi

BAG="${1:-studentProject}"
if [ ! -d "$BAGS/$BAG" ]; then
    echo "No bag $BAGS/$BAG" >&2
    exit 1
fi

# Nodes in another container would publish on the same topics and mix with these.
running="$(docker ps -q --filter "ancestor=$IMAGE")"
if [ -n "$running" ]; then
    echo "A $IMAGE container is already running. Type exit in its terminals, or stop it with:" >&2
    echo "  sg docker -c 'docker kill $(echo $running)'" >&2
    exit 1
fi

TITLES=("1 PointPillars" "2 YOLO" "3 preprocessing" "4 fusion" "5 odometry" "6 tracking"
        "7 RViz" "8 bag (last)")
COMMANDS=(
    "ros2 launch pointpillars_ros pointpillars.launch.py"
    "ros2 launch yolo_ros yolo.launch.py"
    "ros2 launch preprocessing_bringup preprocessing.launch.py${STAMP_OFFSET:+ lidar_stamp_offset:=$STAMP_OFFSET}"
    "ros2 launch late_fusion late_fusion.launch.py"
    "ros2 launch odometry odometry.launch.py${STAMP_OFFSET:+ stamp_offset:=$STAMP_OFFSET}"
    "ros2 launch tracking tracking.launch.py"
    "rviz2 -d config/ai_fusion.rviz --ros-args -p use_sim_time:=true"
    "ros2 bag play /bags/$BAG --clock --topics /PointCloudDetection /tf_static /velodyne/points_raw /blackfly_s/cam0/image_rectified /velodyne/imu /sd_current_twist"
)

# A shell in the container with ROS and the workspace already sourced.
setup='source /opt/ros/humble/setup.bash; source install/setup.bash; exec bash'
shell_in() {
    printf 'IMAGE=%q BAGS=%q %q bash -c %q' "$IMAGE" "$BAGS" "$SCRIPTS/$1" "$setup"
}

# The first pane starts the container and the others join it.
panes=("$(tmux new-session -d -P -F '#{pane_id}' -s "$SESSION" -x 220 -y 60 \
    -e "DISPLAY=${DISPLAY:-}" "$(shell_in run_container.sh)")")
tmux set-option -t "$SESSION" mouse on
tmux set-option -w -t "$SESSION" remain-on-exit on      # keep error messages readable
tmux set-option -w -t "$SESSION" pane-border-status top
tmux set-option -w -t "$SESSION" pane-border-format ' #{@title} '

echo "Starting the container..."
container=
for _ in $(seq 60); do
    container="$(docker ps -q --filter "ancestor=$IMAGE" | head -1)"
    [ -n "$container" ] && break
    sleep 0.5
done
if [ -z "$container" ]; then
    echo "The container did not start:" >&2
    tmux capture-pane -p -t "${panes[0]}" | grep -v '^$' >&2 || true
    tmux kill-session -t "=$SESSION"
    exit 1
fi
tmux set-environment -t "$SESSION" CONTAINER "$container"

for _ in "${COMMANDS[@]:1}"; do
    panes+=("$(tmux split-window -d -P -F '#{pane_id}' -t "${panes[0]}" \
        -e "DISPLAY=${DISPLAY:-}" "$(shell_in attach.sh)")")
    tmux select-layout -t "$SESSION" tiled >/dev/null
done

# New panes are inserted after the first one, so put them in screen order before labelling.
mapfile -t panes < <(tmux list-panes -t "$SESSION" -F '#{pane_id}')
for i in "${!COMMANDS[@]}"; do
    tmux set-option -p -t "${panes[$i]}" @title "${TITLES[$i]}"
    for _ in $(seq 40); do                              # wait for the shell prompt
        tmux capture-pane -p -t "${panes[$i]}" | grep -q '/ws\$' && break
        sleep 0.25
    done
    tmux send-keys -t "${panes[$i]}" -l "${COMMANDS[$i]}"
done
tmux select-pane -t "${panes[0]}"
open_session
