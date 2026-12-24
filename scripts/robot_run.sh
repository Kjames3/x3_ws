#!/usr/bin/env bash
# Run a job on the robot, over its own Wi-Fi if that is the only way to reach it.
#
#   scripts/robot_run.sh [options] STEP [STEP ...]
#
# Steps run in the order given; the first failure stops the job:
#   --cmd 'COMMAND'     run on the robot (bash, in ~/x3_ws)
#   --script FILE       run a local script on the robot
#   --put SRC DST       copy laptop -> robot
#   --get SRC DST       copy robot -> laptop
#   --local 'COMMAND'   run on the laptop while connected; $ROBOT_HOST is set
# Options:
#   --label NAME        name for the log file (default: job)
#   --timeout SEC       limit per step (default 60)
#   --max SEC           limit for the whole job (default 600)
#   --ros               set up ROS 2 for --cmd and --script
#   --status            only report whether the robot is reachable, and how
#
# If the robot already answers, the network is left alone. Otherwise the laptop
# joins the robot's Wi-Fi and always goes back to the network it was on: after a
# failure, after Ctrl+C, and if this command itself is killed. The laptop may
# have no internet meanwhile.
#
# Log: ~/.local/state/x3-robot-runs/<time>-<label>.log. Commands are written to
# it, so never put a password in one.
# Exit: 0 ok, 2 usage, 3 robot not reached, 4 could not return to the old
# network, 124 time limit, otherwise the failed step's own code.
set -uo pipefail

ROBOT_WIFI=${ROBOT_WIFI:-GL-AXT1800-6a0-5G}
ROBOT_USER=${ROBOT_USER:-jetson}
ROBOT_LAN=${ROBOT_LAN:-192.168.1.50}
ROBOT_NAME=${ROBOT_NAME:-orin}
LOGDIR=${ROBOT_RUN_LOGS:-$HOME/.local/state/x3-robot-runs}
# HostKeyAlias + strict checking: a home network can have its own 192.168.1.50.
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=6 -o "HostKeyAlias=$ROBOT_NAME"
          -o StrictHostKeyChecking=yes -o ServerAliveInterval=5 -o ServerAliveCountMax=3)

usage() { sed -n '2,/^set -uo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 2; }
active_wifi() { nmcli -t -f UUID,TYPE con show --active | awk -F: '$2=="802-11-wireless"{print $1; exit}'; }
con_name() { nmcli -g connection.id con show "$1" 2>/dev/null; }

find_robot() {   # sets HOST
    local h
    for h in "$ROBOT_NAME" "$ROBOT_LAN"; do
        if timeout 12 ssh "${SSH_OPTS[@]}" "$ROBOT_USER@$h" true </dev/null 2>/dev/null; then
            HOST=$h; return 0
        fi
    done
    return 1
}

go_back() {   # idempotent; needs PREV and SWITCHED
    [ "${SWITCHED:-0}" = 1 ] || return 0
    local i
    for i in 1 2 3 4; do
        if [ "$(active_wifi)" = "$PREV" ] || timeout 40 nmcli con up uuid "$PREV" >/dev/null 2>&1; then
            SWITCHED=0; rm -f "$RUN/switched"
            echo "== back on $(con_name "$PREV")"
            return 0
        fi
        sleep 3
    done
    echo "== COULD NOT RETURN to $(con_name "$PREV"). Run: nmcli con up uuid $PREV"
    return 1
}

finish() {
    local rc=$?
    trap - EXIT; trap '' INT TERM HUP
    [ -e "$RUN/limit" ] && rc=124
    go_back || rc=4
    echo "== finished $(date '+%F %T'), exit $rc"
    echo "$rc" > "$RUN/rc"
    exit "$rc"
}

step() {   # step KIND A [B]
    local pre="cd ~/x3_ws || exit 1"
    [ "$ROS" = 1 ] && pre+=$'\nexport ROS_DOMAIN_ID=42 ROS_DISCOVERY_SERVER=127.0.0.1:11811 ROS_SUPER_CLIENT=TRUE\nsource /opt/ros/humble/setup.bash; source install/setup.bash'
    local remote=(timeout --foreground -k 5 "$STEP_MAX" ssh "${SSH_OPTS[@]}" "$ROBOT_USER@$HOST" bash -s)
    local copy=(timeout --foreground -k 5 "$STEP_MAX" scp -q "${SSH_OPTS[@]}")
    case $1 in
        cmd)    printf '%s\n' "$pre" "$2" | "${remote[@]}" ;;
        script) { printf '%s\n' "$pre"; cat -- "$2"; } | "${remote[@]}" ;;
        put)    "${copy[@]}" -r -- "$2" "$ROBOT_USER@$HOST:$3" ;;
        get)    "${copy[@]}" -r -- "$ROBOT_USER@$HOST:$2" "$3" ;;
        local)  ROBOT_HOST=$HOST timeout --foreground -k 5 "$STEP_MAX" bash -c "$2" </dev/null ;;
    esac
}

worker() {   # runs in its own session, so killing the caller cannot strand the laptop
    SWITCHED=0; PREV=$(active_wifi)
    trap finish EXIT; trap 'exit 130' INT; trap 'exit 143' TERM HUP
    echo "== $LABEL, started $(date '+%F %T')"
    if find_robot; then
        echo "== robot answers at $HOST, network unchanged"
    elif [ "$STATUS" = 1 ]; then
        nmcli dev wifi rescan >/dev/null 2>&1; sleep 4
        if nmcli -t -f SSID dev wifi list | grep -qxF "$ROBOT_WIFI"; then
            echo "== robot not reachable from here, but its Wi-Fi ($ROBOT_WIFI) is in range"
        else echo "== robot not reachable and its Wi-Fi is not in range: probably off"; fi
        exit 3
    else
        [ -n "$PREV" ] || { echo "== laptop is not on Wi-Fi, so there is no network to return to; not switching"; exit 3; }
        [ "$(con_name "$PREV")" != "$ROBOT_WIFI" ] || { echo "== already on $ROBOT_WIFI but the robot does not answer"; exit 3; }
        nmcli dev wifi rescan >/dev/null 2>&1; sleep 4
        nmcli -t -f SSID dev wifi list | grep -qxF "$ROBOT_WIFI" || { echo "== $ROBOT_WIFI is not in range: is the robot on?"; exit 3; }
        echo "== switching $(con_name "$PREV") -> $ROBOT_WIFI"
        echo "$PREV" > "$RUN/switched"; SWITCHED=1
        timeout 40 nmcli con up "$ROBOT_WIFI" >/dev/null || { echo "== could not join $ROBOT_WIFI"; exit 3; }
        local ok=0 i
        for i in 1 2 3 4; do sleep 2; if find_robot; then ok=1; break; fi; done
        [ $ok = 1 ] || { echo "== joined $ROBOT_WIFI but the robot does not answer (still booting?)"; exit 3; }
        echo "== connected to the robot at $HOST"
    fi
    [ "$STATUS" = 1 ] && exit 0
    local i=0 n=0 rc
    while [ $i -lt ${#STEPS[@]} ]; do
        n=$((n+1)); printf -- '-- step %d: %s %s %s\n' $n "${STEPS[i]}" "${STEPS[i+1]}" "${STEPS[i+2]}"
        step "${STEPS[i]}" "${STEPS[i+1]}" "${STEPS[i+2]}"; rc=$?
        echo "-- step $n exit $rc"
        [ $rc = 0 ] || exit $rc
        i=$((i+3))
    done
}

LABEL=job STEP_MAX=60 JOB_MAX=600 ROS=0 STATUS=0 STEPS=()
need() { [ "$1" -ge "$2" ] || { echo "missing value for $3" >&2; exit 2; }; }
while [ $# -gt 0 ]; do
    case $1 in
        --cmd|--local) need $# 2 "$1"; STEPS+=("${1#--}" "$2" ""); shift 2 ;;
        --script) need $# 2 "$1"; [ -r "$2" ] || { echo "cannot read $2" >&2; exit 2; }; STEPS+=(script "$2" ""); shift 2 ;;
        --put) need $# 3 "$1"; [ -e "$2" ] || { echo "no such file: $2" >&2; exit 2; }; STEPS+=(put "$2" "$3"); shift 3 ;;
        --get) need $# 3 "$1"; STEPS+=(get "$2" "$3"); shift 3 ;;
        --label) need $# 2 "$1"; LABEL=${2//[^A-Za-z0-9_.-]/-}; shift 2 ;;
        --timeout) need $# 2 "$1"; STEP_MAX=$2; shift 2 ;;
        --max) need $# 2 "$1"; JOB_MAX=$2; shift 2 ;;
        --ros) ROS=1; shift ;;
        --status) STATUS=1; shift ;;
        -h|--help) usage ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
[[ $STEP_MAX =~ ^[0-9]+$ && $JOB_MAX =~ ^[0-9]+$ ]] || { echo "--timeout and --max take whole seconds" >&2; exit 2; }
[ $STATUS = 1 ] || [ ${#STEPS[@]} -gt 0 ] || usage

mkdir -p "$LOGDIR"
exec 9>"$LOGDIR/.lock"
flock -w 5 9 || { echo "another robot_run.sh job is running" >&2; exit 2; }
RUN=$(mktemp -d /tmp/robot-run.XXXXXX)   # two tiny state files; left for the reboot to clear
LOG="$LOGDIR/$(date +%Y%m%d-%H%M%S)-$LABEL.log"; : > "$LOG"

export -f active_wifi con_name find_robot go_back finish step worker
export LABEL STEP_MAX ROS STATUS RUN ROBOT_WIFI ROBOT_USER ROBOT_LAN ROBOT_NAME
# Arrays cannot be exported; hand them over as a sourced file.
declare -p SSH_OPTS STEPS > "$RUN/arrays"
setsid bash -c 'set -uo pipefail; source "$RUN/arrays"; worker' >>"$LOG" 2>&1 </dev/null &
W=$!
# Guard: ends an overlong job, and returns the Wi-Fi even if the worker was SIGKILLed.
setsid bash -c '
    W=$1; end=$((SECONDS+$2))
    while kill -0 "$W" 2>/dev/null; do
        if [ $SECONDS -ge $end ]; then
            echo "== job limit reached, stopping"; : > "$RUN/limit"; kill -TERM -- "-$W"
            for _ in $(seq 200); do kill -0 "$W" 2>/dev/null || break; sleep 1; done
            kill -KILL -- "-$W" 2>/dev/null; break
        fi; sleep 1
    done
    if [ -f "$RUN/switched" ]; then PREV=$(cat "$RUN/switched"); SWITCHED=1; echo "== worker died, guard is returning the Wi-Fi"; go_back; fi' _ "$W" "$JOB_MAX" >>"$LOG" 2>&1 </dev/null &

trap 'kill -INT -- "-$W" 2>/dev/null; kill -TERM -- "-$W" 2>/dev/null' INT TERM HUP
tail -n +1 -f --pid="$W" "$LOG" 9>&- &
T=$!
while kill -0 "$W" 2>/dev/null; do wait "$W" 2>/dev/null; done
wait "$T" 2>/dev/null
RC=$(cat "$RUN/rc" 2>/dev/null || echo 1)
echo "log: $LOG"
exit "$RC"
