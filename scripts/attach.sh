#!/usr/bin/env bash
# Open another shell in the most recently started container of $IMAGE, so it shares ROS
# topics with the first one.
#
#   scripts/attach.sh
#   IMAGE=other_image scripts/attach.sh
set -euo pipefail

if ! docker info >/dev/null 2>&1; then
    exec sg docker -c "$(printf '%q ' "$0" "$@")"
fi

IMAGE="${IMAGE:-ai_fusion:$([ "$(uname -m)" = aarch64 ] && echo jetson || echo amd64)}"
CONTAINER="$(docker ps -q --filter "ancestor=$IMAGE" | head -1)"
if [ -z "$CONTAINER" ]; then
    echo "No running $IMAGE container. Start one with scripts/run_container.sh" >&2
    exit 1
fi

args=(-u "$(id -u):$(id -g)" -e HOME=/tmp -e DISPLAY -w /ws)
[ -t 0 ] && args+=(-it)

if [ $# -eq 0 ]; then
    set -- bash
fi
exec docker exec "${args[@]}" "$CONTAINER" "$@"
