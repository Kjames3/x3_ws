#!/usr/bin/env bash
# Record one run for the body-pose trajectory test, ON THE ROBOT (parked, x3_server up).
#
#   bash scripts/record_pose_traj.sh <scenario> <people> [seconds]
#   scenario: trial startstop starts turns passby approach free
#             starts: like startstop but standing 6-10 s each time, so there is enough plain standing
#             before each start to test an early start signal (2-5 s stops left too little, 2026-12-04)
#   people:   codes, not names: p01, or p01+p02
#
# From the laptop, with the cues spoken aloud so the walker need not see a screen:
#   ssh jetson@orin 'cd x3_ws && bash scripts/record_pose_traj.sh turns p01' | bash scripts/speak_cues.sh
#
# Runs record_person_lidar.sh (bag, tracker, C3, side rays) and adds, in the same folder:
#   cams/        all four cameras with capture times (src/camera_recorder.py)
#   cues.ndjson  what was asked and when. The label is the Livox path, not the cue.
#   meta.json    scenario, people, code version, server flags
# Cues are random so nobody can prepare the next move. Ends with check_pose_traj.py.
set -euo pipefail
usage() { echo "usage: record_pose_traj.sh <trial|startstop|starts|turns|passby|approach|free> <p01[+p02..]> [seconds]" >&2; exit 2; }
scenario="${1:-}"; people="${2:-}"; secs="${3:-}"
case "$scenario" in trial|startstop|starts|turns|passby|approach|free) ;; *) usage ;; esac
[[ "$people" =~ ^p[0-9]{2}(\+p[0-9]{2})*$ ]] || usage
[ -n "$secs" ] || { if [ "$scenario" = trial ]; then secs=60; else secs=180; fi; }
[[ "$secs" =~ ^[0-9]+$ ]] && [ "$secs" -ge 20 ] || usage
cd "${X3_WS:-$HOME/x3_ws}"
flag=/tmp/x3_cam_record
systemctl is-active --quiet x3_server || { echo "x3_server is not running" >&2; exit 1; }
[ ! -e "$flag" ] || { echo "$flag exists: another recording is running (or delete it)" >&2; exit 1; }
free=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
[ "$free" -ge 15 ] || { echo "only ${free} GB free" >&2; exit 1; }

day=$(date +%F); n=1
while [ -e "artifacts/person-lidar-$day/pose-$scenario-$people-r$n" ]; do n=$((n+1)); done
name="pose-$scenario-$people-r$n"; out="$PWD/artifacts/person-lidar-$day/$name"
log=$(mktemp)
setsid bash scripts/record_person_lidar.sh "$name" "$((secs + 10))" > "$log" 2>&1 < /dev/null & rec=$!
cleanup() {
    rm -f "$flag"
    if kill -0 "$rec" 2>/dev/null; then kill -INT -- "-$rec" 2>/dev/null || true; kill -TERM -- "-$rec" 2>/dev/null || true; fi
    rm -f /tmp/x3_lidar_persons_record /tmp/x3_c3_record
    rm -f "$log"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP PIPE
for _ in $(seq 60); do
    compgen -G "$out/bag/*.db3" > /dev/null && break
    kill -0 "$rec" 2>/dev/null || break
    sleep 0.5
done
compgen -G "$out/bag/*.db3" > /dev/null || { echo "the bag did not start:" >&2; cat "$log" >&2; exit 1; }
echo "$out/cams" > "$flag"
for _ in $(seq 10); do [ -e "$out/cams/frames.ndjson" ] && break; sleep 0.5; done
[ -e "$out/cams/frames.ndjson" ] || { echo "cameras did not start: is camera_recorder deployed and x3_server restarted?" >&2; exit 1; }

python3 - "$out" "$scenario" "$people" "$secs" <<'PY'
import json, pathlib, subprocess, sys
out, scenario, people, secs = sys.argv[1:]
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
env = sh("systemctl show x3_server -p Environment --value")
pathlib.Path(out, 'meta.json').write_text(json.dumps({
    'scenario': scenario, 'people': people.split('+'), 'seconds': int(secs),
    'git': sh('git rev-parse HEAD'), 'git_dirty': sh('git diff --name-only HEAD').split(),
    'env': sorted(w for w in env.split() if w.startswith('X3_'))}, indent=1))
PY
echo "recording $name"
python3 -u - "$out/cues.ndjson" "$scenario" "$secs" <<'PY'
import json, random, sys, time
path, scenario, secs = sys.argv[1], sys.argv[2], float(sys.argv[3])
rng = random.Random()
f = open(path, 'w', buffering=1)
def cue(text):
    f.write(json.dumps({'stamp': time.time(), 't_mono': time.monotonic(), 'cue': text}) + '\n')
    print('CUE ' + text, flush=True)
end = time.monotonic() + secs
wait = lambda s: time.sleep(max(0.0, min(s, end - time.monotonic())))
cue('get ready'); wait(4)
walking, prev = False, None
while time.monotonic() < end - 4:
    if scenario in ('startstop', 'trial'):
        walking = not walking
        cue('walk' if walking else 'stop'); wait(rng.uniform(2, 4.5) if walking else rng.uniform(2, 5))
    elif scenario == 'starts':           # stands first, random lengths so a start cannot be timed
        cue('walk' if walking else 'stop'); wait(rng.uniform(2, 4.5) if walking else rng.uniform(6, 10))
        walking = not walking
    elif scenario == 'turns':
        if not walking or rng.random() < .15:
            walking = True; cue('walk straight')
        else:
            cue(rng.choice(['turn left', 'turn right', 'turn around', 'keep straight']))
        wait(rng.uniform(2.5, 4.5))
    elif scenario == 'passby':
        cue(rng.choice(['pass on the left', 'pass on the right', 'cross in front', 'cross behind'])); wait(rng.uniform(7, 10))
    elif scenario == 'approach':
        cue(rng.choice(['walk toward the robot and stop', 'walk toward the robot, then turn away left',
                        'walk toward the robot, then turn away right', 'walk away'])); wait(rng.uniform(6, 9))
    else:
        if prev is None: cue('move naturally'); prev = 1
        wait(5)
wait(end - time.monotonic())
cue('finished')
PY
rm -f "$flag"
wait "$rec" || true
cp "$log" "$out/recorder.out" 2>/dev/null || true
grep -E "^WARNING" "$log" || true
python3 src/tools/perception/check_pose_traj.py "$out"
