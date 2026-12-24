# Digital twin from a floor recording

Turns a map made by `../floor_map/` into a MuJoCo scene, plus OBJ meshes for Isaac Sim (not tried there yet).

```bash
python3 build_twin.py WORK MAP_YAML OUT                  # WORK = floor_map work folder (kf.npz, X.npy, void.npz)
python3 walk_twin.py OUT                                 # move through it: WASD + mouse, Tab = drive as the robot
python3 build_twin.py WORK MAP_YAML HELD --holdout 10    # leave out every 10th lidar position ...
python3 score_twin.py WORK HELD                          # ... and score the scene on those
python3 twin_sim.py OUT POSES_CSV [--barriers]           # drive the recorded path; TwinSim is the class to import
MUJOCO_GL=egl python3 render_twin.py OUT POSES_CSV RECORDING PICTURES
```

- `scene.xml` has real drops: the robot falls. `scene_barriers.xml` adds the red walls from the sealed map.
- Meshes carry the lidar rays and the looks, boxes up to 0.85 m carry the collisions.
- `wall.obj`, `floor.obj` etc. are square to the building; turn them by `building_yaw_deg` in `meta.json` to get map coordinates.
- `build_twin.py` caches its counting step as `counts_*.npz` in WORK; delete it if `kf.npz` or `X.npy` changes.

Limits: surfaces come out about 5 cm too near (5 cm cells). Glass is partly missing. Rooms only seen through a
doorway or window are fragments. No textures, so not for camera models. The robot is a sliding box without wheel slip.
