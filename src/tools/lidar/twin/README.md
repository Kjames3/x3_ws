# Digital twin from a floor recording

Turns a map made by `../floor_map/` into a MuJoCo scene, plus OBJ meshes that also load in Isaac Sim.

```bash
python3 build_twin.py WORK MAP_YAML OUT                  # WORK = floor_map work folder (kf.npz, X.npy, void.npz)
python3 walk_twin.py OUT                                 # move through it: WASD + mouse, Tab = drive as the robot
python3 build_twin.py WORK MAP_YAML HELD --holdout 10    # leave out every 10th lidar position ...
python3 score_twin.py WORK HELD                          # ... and score the scene on those
python3 twin_sim.py OUT POSES_CSV [--barriers]           # drive the recorded path; TwinSim is the class to import
MUJOCO_GL=egl python3 render_twin.py OUT POSES_CSV RECORDING PICTURES
```

## Better surface with NKSR (optional)

```bash
python3 nksr_points.py WORK OUT points.npz               # OUT = a twin already built from WORK
PYTHONNOUSERSITE=1 ~/miniconda3/envs/nksr/bin/python nksr_mesh.py points.npz surface.npz .05 8     # 2-3 min, 4 GB of GPU memory
python3 build_twin.py WORK MAP_YAML OUT2 --surface surface.npz
```

Error 1.8 to 1.6 cm on left-out scans, and posts and railings become whole shapes. For a fair score, build OUT with the same `--holdout`.
Run glass and pictures on OUT2 afterwards.

## Glass and pictures (optional)

```bash
python3 glass.py WORK OUT [--drop 499,352]               # window panes and glass doors; correct mistakes by number (glass.json)
MUJOCO_GL=egl python3 twin_photos.py WORK OUT RECORDING PHOTOS       # picks ~13,000 photos (19 GB), masks people
python3 paint_twin.py PHOTOS OUT                         # 8 min on the laptop GPU; walk_twin.py then uses the pictures
```

Glass returns 69% of straight-on rays and 3-5% at a slant; railings return over half from any angle. That difference finds the panes,
and simulated lidars use it (`glass_return` in `meta.json`). Panes are geom group 4 and stop the robot.
Look at every pane on a photo before trusting it: 16 of about 150 were concrete or open air on this floor.

## Drive it with Nav2

```bash
python3 ../../../../scripts/isaac/mid360_pattern_export.py LIVOX_BAG pattern.npz
./twin_nav.sh OUT MAP_YAML results.json pattern.npz "x,y,yaw_deg;x,y,yaw_deg"
PARAMS=other_params.yaml ./twin_nav.sh ...               # compare settings: NAME_s1.json, NAME_s2.json ... in one folder
python3 compare_nav.py MAP_YAML RUN_DIR NAME_A NAME_B    # paired by seed
```

Real Nav2, AMCL, `livox_scan_node` code and parameter file; simulated lidar and motion, in real time. Runs on ROS domain 77 on
this laptop only. Needs the `x3-navsim` Docker image. Not simulated: CBF gate, wheel stalls, people, camera obstacles.

## Narrow gaps and tuning

```bash
python3 gaps.py make MAP_YAML OUT --seed 1               # doorways drawn into the map, plus doors.json for twin_nav.py --doors
python3 gaps.py report RUN_DIR NAME_A NAME_B
~/venvs/x3-tune/bin/python tune_nav.py --help         # Optuna search over 13 Nav2 values; stops and resumes safely
python3 tune_view.py RUN_DIR                             # progress page on http://localhost:8790
```

At most two simulations at once: more slows the simulated lidar too far. The overnight winner is `nav2_params_x3_omni_narrow.yaml`
(alias `omni_narrow`). It has not been driven on the robot.

## Isaac Sim

`scripts/isaac/run_twin_on_real1.sh OUT POSES_CSV RESULTS` loads the meshes on REAL-1, saves `twin.usd` and checks rays against MuJoCo.

## Notes

- `scene.xml` has real drops: the robot falls. `scene_barriers.xml` adds the red walls from the sealed map.
- Meshes carry the lidar rays and the looks, boxes up to 0.85 m carry the collisions.
- `wall.obj`, `floor.obj` etc. are square to the building; turn them by `building_yaw_deg` in `meta.json` to get map coordinates.
- `build_twin.py` caches its counting step as `counts_*.npz` in WORK; delete it if `kf.npz` or `X.npy` changes.

Walls and ceilings are a smooth surface (`smooth_surface.py`) with flat walls and sharp corners (`planes.py`), typically 1-2 cm from the real one. Railings, legs and plants
stay 5 cm blocks. `--blocks` gives the old all-block version. Collision boxes are always 5 cm blocks, so contact comes up to
a few cm before the visible wall.

Limits: some panes are still missing, mostly high ones. Surfaces have one side only: from behind, Isaac's rays pass through them. Rooms only seen through a
doorway or window are fragments. The pictures have the
shadows and reflections of the recording day baked in, and color comes from the rear camera only. The robot is a sliding box without wheel slip.
