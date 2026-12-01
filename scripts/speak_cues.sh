#!/usr/bin/env bash
# Laptop side: print record_pose_traj.sh output and speak its cues.
trap 'spd-say -S 2>/dev/null || true' EXIT
while IFS= read -r line; do
    printf '%s\n' "$line"
    case "$line" in "CUE "*) spd-say -C 2>/dev/null; spd-say -- "${line#CUE }" 2>/dev/null || true ;; esac
done
