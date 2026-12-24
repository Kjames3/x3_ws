---
name: robot-wifi
description: Run commands on the X3 robot, or copy files to or from it, when the laptop is on a different network (home, away from campus). Switches the laptop to the robot's Wi-Fi, does the job, switches back and leaves a log. Use when `ssh jetson@orin` times out but the robot is on, or the user says they are at home with the robot.
---

# Working on the robot over its own Wi-Fi

```bash
scripts/robot_run.sh --status                      # reachable? changes nothing
scripts/robot_run.sh --label odom --ros \
    --cmd 'timeout 6 ros2 topic echo --once /odom' \
    --get x3_ws/some/file artifacts/some-dir/
```

`--help` lists every option. Steps run in order and the first failure stops the
job. If the robot already answers (campus, Tailscale) the network is untouched.
Logs: `~/.local/state/x3-robot-runs/`.

- **The laptop loses internet while switched**, and you with it. Put everything
  into one job of a minute or two; prepare files and scripts beforehand.
- Tell the user before the first switch of a session. If they have the GUI
  open or a download running, ask first.
- The tool only runs what it is given. The rules for the robot still apply:
  no motion and no server restart unless that is the task, and `sudo` that
  needs a password goes to the user (`ssh -t jetson@192.168.1.50 ...`).
- **No internet on the robot at home**: `git pull` fails there. Send a bundle:
  `git bundle create up.bundle <robot HEAD>..main`, `--put` it, then on the robot
  `git fetch /tmp/up.bundle main:refs/remotes/origin/main && git merge --ff-only origin/main`.
- **The robot's clock is wrong after a power-up without internet.** Check
  `date` before any recording.
- Do not add the home network to the Orin: home and robot both use
  192.168.1.x, which can break the lidar link.
- Exit 3 means the robot was not reached (off, booting or out of range). Exit
  4 means the laptop could not get back; the log has the command to fix it.
- Stopping a job, or a step running out of time, cuts the connection. A command
  already running on the robot may carry on there, so check before repeating it.
