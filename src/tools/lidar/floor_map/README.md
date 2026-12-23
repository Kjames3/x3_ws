# Offline floor map from a recording

Planar map of one level floor, from `/livox/lidar`, `/tf` and `/tf_static`. The recorded SLAM poses are not used.

```bash
python3 keyframes.py BAG WORK              # sourced X3 ROS environment
python3 pose_graph.py WORK scale           # read "scale med" and "angle deg"
python3 keyframes.py BAG WORK 0.934 0.92   # those two values (these are for 2026-12-22)
python3 pose_graph.py WORK
python3 render_map.py WORK OUT
python3 seal_drops.py WORK OUT
```

- Drive with `floor.pgm` only after `seal_drops.py`. `floor_raw.pgm` shows open drops and stairs as free floor.
- Compare `floor_barriers.png` (red) with the building before any autonomous run.
