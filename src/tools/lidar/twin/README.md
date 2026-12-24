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

## Drive it with Nav2

```bash
python3 ../../../../scripts/isaac/mid360_pattern_export.py LIVOX_BAG pattern.npz
./twin_nav.sh OUT MAP_YAML results.json pattern.npz "x,y,yaw_deg;x,y,yaw_deg"
PARAMS=other_params.yaml ./twin_nav.sh ...               # compare settings
```

Real Nav2, AMCL, `livox_scan_node` code and parameter file; simulated lidar and motion, in real time. Runs on ROS domain 77 on
this laptop only. Needs the `x3-navsim` Docker image. Not simulated: CBF gate, wheel stalls, people, camera obstacles.

## Isaac Sim

`scripts/isaac/run_twin_on_real1.sh OUT POSES_CSV RESULTS` loads the meshes on REAL-1, saves `twin.usd` and checks rays against MuJoCo.

## Notes

- `scene.xml` has real drops: the robot falls. `scene_barriers.xml` adds the red walls from the sealed map.
- Meshes carry the lidar rays and the looks, boxes up to 0.85 m carry the collisions.
- `wall.obj`, `floor.obj` etc. are square to the building; turn them by `building_yaw_deg` in `meta.json` to get map coordinates.
- `build_twin.py` caches its counting step as `counts_*.npz` in WORK; delete it if `kf.npz` or `X.npy` changes.

Walls and ceilings are a smooth surface (`smooth_surface.py`), typically 1-2 cm from the real one. Railings, legs and plants
stay 5 cm blocks. `--blocks` gives the old all-block version. Collision boxes are always 5 cm blocks, so contact comes up to
a few cm before the visible wall.

Limits: glass is partly missing. Surfaces have one side only: from behind, Isaac's rays pass through them. Rooms only seen through a
doorway or window are fragments. No textures, so not for camera models. The robot is a sliding box without wheel slip.
