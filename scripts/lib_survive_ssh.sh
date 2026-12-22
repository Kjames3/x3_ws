# Sourced by the record_*.sh scripts: keep recording when the SSH connection drops.
#
#   source scripts/lib_survive_ssh.sh
#   survive_ssh <session-name> "$0" "$@"
#
# From a terminal, the script is re-run inside a tmux session on the robot and this
# shell only watches it. Ctrl+C still reaches the recorder. After a dropped connection,
# run the same command again to get back to the recording. Without a terminal or tmux
# (or with X3_NO_TMUX=1) nothing changes.
survive_ssh() {
    local ses="$1" script="$2" log rc cmd; shift 2
    if [ -n "${X3_REC_INNER:-}${X3_NO_TMUX:-}" ] || ! [ -t 0 ] || ! [ -t 1 ] \
        || ! command -v tmux >/dev/null; then return 0; fi
    log="/tmp/$ses-$(id -u).log"
    if tmux has-session -t "=$ses" 2>/dev/null; then
        echo "A recording is already running; going back to it (new arguments ignored)."
        sleep 2
    else
        rm -f "$log" "$log.rc"
        cmd="$(printf '%q ' env X3_REC_INNER=1 bash "$(realpath "$script")" "$@")"
        # tee -i: Ctrl+C must not kill it before the summary is written.
        tmux new-session -d -s "$ses" "bash -c $(printf '%q' \
            "$cmd 2>&1 | tee -i $log; echo \${PIPESTATUS[0]} > $log.rc")"
        tmux set-option -t "$ses" status off 2>/dev/null || true
    fi
    # A plain TERM: the robot may not know the laptop terminal's own entry.
    # The session may already be over (a bad argument): then only the log is shown.
    TERM=xterm-256color tmux attach -t "=$ses" 2>/dev/null || true
    if tmux has-session -t "=$ses" 2>/dev/null; then
        echo "Still recording on the robot. Run the same command to go back to it."
        exit 0
    fi
    cat "$log" 2>/dev/null || true
    rc=$(cat "$log.rc" 2>/dev/null || echo 1)
    exit "$rc"
}
