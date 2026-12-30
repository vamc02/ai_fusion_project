#!/usr/bin/env bash
# Start a container with the workspace mounted at /ws, the bags at /bags (read-only),
# the GPU, and X11 for RViz2. With no arguments it opens a shell; otherwise it runs them.
#
#   scripts/run_container.sh                     # interactive shell
#   IMAGE=other_image scripts/run_container.sh   # a different image
#   BAGS=/path/to/bags scripts/run_container.sh
set -euo pipefail

# Until a re-login after joining the docker group, docker only works through `sg docker`.
if ! docker info >/dev/null 2>&1; then
    exec sg docker -c "$(printf '%q ' "$0" "$@")"
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-ai_fusion:$([ "$(uname -m)" = aarch64 ] && echo jetson || echo amd64)}"
BAGS="${BAGS:-$HOME/rosbags}"

if [ "$(uname -m)" = aarch64 ]; then
    # Jetson: the GPU comes from the nvidia runtime, and its devices belong to these groups.
    gpu=(--runtime nvidia)
    for group in video render; do
        gid="$(getent group "$group" | cut -d: -f3)"
        [ -n "$gid" ] && gpu+=(--group-add "$gid")
    done
else
    gpu=(--gpus all)
fi

args=(--rm "${gpu[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp
      -v "$ROOT/ws:/ws" -v "$BAGS:/bags:ro" -w /ws)
if [ -n "${DISPLAY:-}" ]; then
    xhost +local: >/dev/null 2>&1 || true
    args+=(-e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix)
fi
[ -t 0 ] && args+=(-it)

if [ $# -eq 0 ]; then
    set -- bash
fi
exec docker run "${args[@]}" "$IMAGE" "$@"
