#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: %s [start|stop|restart]\nDefault: restart\n' "${0##*/}"
}

action=${1:-restart}
if (( $# > 1 )); then
    usage >&2
    exit 2
fi
case "$action" in
    start|stop|restart) ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repo_root"

state_dir="$repo_root/cache/trackio"
export TRACKIO_DIR="${TRACKIO_DIR:-$state_dir}"
pid_file="$state_dir/dashboard.pid"
log_file="$state_dir/dashboard.log"
lock_dir="$state_dir/lock"
umask 077
mkdir -p -- "$state_dir"
if ! mkdir -- "$lock_dir" 2>/dev/null; then
    printf 'Another Trackio command is using %s.\n' "$state_dir" >&2
    exit 1
fi
trap 'rmdir -- "$lock_dir"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

process_start_time() {
    local state started
    read -r state started < <(LC_ALL=C ps -p "$1" -o stat= -o lstart=) || return 1
    [[ $state != Z* && -n $started ]] || return 1
    printf '%s\n' "$started"
}

running() {
    # The start time prevents an old PID file from targeting a reused PID.
    local expected_start actual_start
    [[ -f $pid_file ]] || return 1
    read -r pid expected_start < "$pid_file" || return 1
    [[ $pid =~ ^[1-9][0-9]+$ && -n $expected_start ]] || return 1
    actual_start=$(process_start_time "$pid") || return 1
    [[ $actual_start == "$expected_start" ]]
}

start() {
    if running; then
        printf 'Trackio is already running (PID %s).\n' "$pid"
        return
    fi

    nohup uv run python -u -m metrics.dashboard "$state_dir/frontend" \
        >> "$log_file" 2>&1 < /dev/null &
    pid=$!
    local started
    if ! started=$(process_start_time "$pid"); then
        printf 'Trackio could not start. See %s.\n' "$log_file" >&2
        return 1
    fi
    printf '%s %s\n' "$pid" "$started" > "$pid_file"
    printf 'Trackio launched (PID %s). Log: %s\n' "$pid" "$log_file"
}

stop() {
    if ! running; then
        rm -f -- "$pid_file"
        printf 'Trackio is not running.\n'
        return
    fi

    kill -TERM "$pid" 2>/dev/null || true
    local elapsed
    for ((elapsed = 0; elapsed < 50; elapsed++)); do
        if ! running; then
            rm -f -- "$pid_file"
            printf 'Trackio stopped.\n'
            return
        fi
        sleep 0.2
    done
    printf 'Trackio did not stop (PID %s). See %s.\n' "$pid" "$log_file" >&2
    return 1
}

case "$action" in
    start) start ;;
    stop) stop ;;
    restart) stop; start ;;
esac
