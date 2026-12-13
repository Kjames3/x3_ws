"""Run inside the Isaac Sim 5.1 container: does it keep our Mid-360S pattern?

    ./python.sh mid360_isaac.py --route rtx|physx --pattern A.npz --out DIR

A closed room with three person-sized boxes; the sensor sits 0.31 m up.  Each
rendered step is 0.1 s of sim time.  Writes DIR/<route>.npz (frame, az, el of
returned points, sensor convention) and DIR/<route>.json (counts and timing).
See notes/plans/isaac_mid360_test_2026-12-13.md for the pass rule.
"""
import argparse
import json
import time

p = argparse.ArgumentParser()
p.add_argument('--route', choices=['smoke', 'rtx', 'physx'], required=True)
p.add_argument('--pattern')
p.add_argument('--out', required=True)
p.add_argument('--frames', type=int, default=600)
p.add_argument('--states', type=int, default=50)
p.add_argument('--cpu-buffer', action='store_true', help='RTX output buffer on the CPU')
p.add_argument('--prims', type=int, choices=[1, 4], default=4, help='RTX sensors the pattern is split over')
p.add_argument('--render-hz', type=int, default=10, choices=[10, 60], help='RTX render rate')
p.add_argument('--scan-buffer', action='store_true', help='read full-scan accumulator instead')
p.add_argument('--tag', default='', help='suffix for the output files')
a = p.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({'headless': True, 'extra_args': (
    ['--/app/sensors/nv/lidar/outputBufferOnGPU=false'] if a.cpu_buffer else [])})

import numpy as np  # noqa: E402
import omni.kit.commands  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from pxr import Gf, UsdGeom, UsdPhysics, Vt  # noqa: E402

N, LINES, DT_NS = 20064, 4, 4947
SENSOR_Z = 0.31
BOXES = [(2.31, 0.0), (3.80, 120.0), (4.33, 240.0)]     # range to front face, azimuth
W, D, H = 0.45, 0.25, 1.75

SUB = a.render_hz // 10                      # rendered steps per 0.1 s frame
world = World(stage_units_in_meters=1.0, physics_dt=1.0 / a.render_hz, rendering_dt=1.0 / a.render_hz)
stage = omni.usd.get_context().get_stage()


def cube(path, centre, size, yaw=0.0):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(*centre))
    c.AddRotateZOp().Set(float(yaw))
    c.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())


# 14 x 14 x 6 m room: every ray from the sensor hits something.
cube('/World/floor', (0, 0, -0.1), (14.4, 14.4, 0.2))
cube('/World/ceil', (0, 0, 6.1), (14.4, 14.4, 0.2))
for i, (x, y, sx, sy) in enumerate([(7.1, 0, .2, 14.4), (-7.1, 0, .2, 14.4),
                                    (0, 7.1, 14.4, .2), (0, -7.1, 14.4, .2)]):
    cube(f'/World/wall{i}', (x, y, 3.0), (sx, sy, 6.0))
for i, (rng, az) in enumerate(BOXES):
    c, s = np.cos(np.radians(az)), np.sin(np.radians(az))
    cube(f'/World/person{i}', ((rng + D / 2) * c, (rng + D / 2) * s, H / 2), (D, W, H), az)

frames_az, frames_el, info = [], [], dict(route=a.route, counts=[], box=[], sim_t=[], lines=[])


def record(xyz):
    """Keep one step's returns (sensor frame, metres)."""
    r = np.linalg.norm(xyz, axis=1)
    keep = r > 0.45
    xyz, r = xyz[keep], r[keep]
    az = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    el = np.degrees(np.arcsin(np.clip(xyz[:, 2] / r, -1, 1)))
    keep = el > -8.0                      # padding rays for no-return slots point straight down
    xyz, az, el = xyz[keep], az[keep], el[keep]
    frames_az.append(az.astype('f4'))
    frames_el.append(el.astype('f4'))
    info['counts'].append(int(len(az)))
    box = []
    for rng, baz in BOXES:
        c, s = np.cos(np.radians(baz)), np.sin(np.radians(baz))
        u = xyz[:, 0] * c + xyz[:, 1] * s
        v = -xyz[:, 0] * s + xyz[:, 1] * c
        z = xyz[:, 2] + SENSOR_Z
        box.append(int(((u > rng - .05) & (u < rng + D + .05) & (np.abs(v) < W / 2 + .03)
                        & (z > 0.15) & (z < H + .03)).sum()))
    info['box'].append(box)


if a.pattern:
    pat = np.load(a.pattern)
    paz = np.where(np.isnan(pat['az']), 0.0, pat['az'])
    pel = np.where(np.isnan(pat['el']), -89.0, pat['el'])

sensors = []
if a.route in ('smoke', 'rtx'):
    for line in range(1 if a.route == 'smoke' else a.prims):
        _, prim = omni.kit.commands.execute(
            'IsaacSensorCreateRtxLidar', path=f'/World/lidar{line}', config=None,
            translation=Gf.Vec3d(0, 0, SENSOR_Z))
        if a.route == 'rtx':
            n = N // a.prims

            def put(name, value, obj=prim):
                attr = obj.GetAttribute(name)
                assert attr, f'missing attribute {name}'
                attr.Set(value)

            for k in range(a.states):
                inst = f's{k + 1:03d}'
                prim.ApplyAPI('OmniSensorGenericLidarCoreEmitterStateAPI', inst)
                pre = f'omni:sensor:Core:emitterState:{inst}:'
                idx = slice(line, N, a.prims)
                put(pre + 'azimuthDeg', Vt.FloatArray.FromNumpy(paz[k, idx].astype('f4')))
                put(pre + 'elevationDeg', Vt.FloatArray.FromNumpy(pel[k, idx].astype('f4')))
                put(pre + 'fireTimeNs', Vt.UIntArray.FromNumpy((np.arange(line, N, a.prims) * DT_NS).astype('u4')))
                put(pre + 'channelId', Vt.UIntArray.FromNumpy(np.arange(1, n + 1, dtype='u4')))
            for name, value in [('scanType', 'SOLID_STATE'), ('numberOfEmitters', n),
                                ('numberOfChannels', n), ('scanRateBaseHz', 10),
                                ('reportRateBaseHz', 10), ('nearRangeM', 0.45), ('farRangeM', 70.0),
                                ('maxReturns', 1), ('azimuthErrorStd', 0.0), ('elevationErrorStd', 0.0)]:
                put('omni:sensor:Core:' + name, value)
            for name in ('omni:sensor:tickRate',):
                if prim.GetAttribute(name):
                    put(name, 10.0)
        product = rep.create.render_product(prim.GetPath(), [1, 1])
        ann = rep.AnnotatorRegistry.get_annotator(
            'IsaacCreateRTXLidarScanBuffer' if a.scan_buffer else 'IsaacExtractRTXSensorPointCloudNoAccumulator')
        ann.attach([product.path])
        sensors.append(ann)
else:
    from isaacsim.core.utils.extensions import enable_extension
    enable_extension('isaacsim.sensors.physx')
    app.update()
    from isaacsim.sensors.physx import _range_sensor
    api = _range_sensor.acquire_generic_sensor_interface()
    _, sensor = omni.kit.commands.execute(
        'RangeSensorCreateGeneric', path='/World/generic', parent=None,
        min_range=0.45, max_range=70.0, draw_points=False, draw_lines=False,
        sampling_rate=float(N * 10))
    sensor.GetPrim().GetAttribute('xformOp:translate').Set(Gf.Vec3d(0, 0, SENSOR_Z))
    path = str(sensor.GetPath())
    # The whole loop in one batch: (azimuth, angle below horizontal) radians.
    batch = np.stack([np.radians(paz[:a.states]).ravel(), np.radians(-pel[:a.states]).ravel()])

world.reset()
for _ in range(5):
    if a.route == 'physx' and api.send_next_batch(path):
        api.set_next_batch_rays(path, batch)
    world.step(render=True)

t0 = time.time()
for f in range(a.frames):
    if a.route == 'physx' and api.send_next_batch(path):
        api.set_next_batch_rays(path, batch)
    per_line, chunks = [0] * len(sensors), []
    for _ in range(SUB):
        world.step(render=True)
        if a.route != 'physx':
            for i, sens in enumerate(sensors):
                part = np.array(sens.get_data()['data'], dtype=float).reshape(-1, 3)
                per_line[i] += len(part)
                chunks.append(part)
    info['sim_t'].append(float(world.current_time))
    if a.route == 'physx':
        xyz = np.asarray(api.get_point_cloud_data(path)).reshape(-1, 3)
    else:
        info['lines'].append(per_line)
        xyz = np.concatenate(chunks)
    record(xyz)
    if f in (0, 1, 2, 10, 50) or f % 100 == 99:
        print(f'FRAME {f} points {info["counts"][-1]} box {info["box"][-1]} '
              f'raw {len(xyz)} mean|xyz| {np.abs(xyz).mean() if len(xyz) else 0:.2f}', flush=True)
info['wall_s'] = time.time() - t0

frame = np.concatenate([np.full(len(v), i, 'i4') for i, v in enumerate(frames_az)])
np.savez_compressed(f'{a.out}/{a.route}{a.tag}.npz', frame=frame,
                    az=np.concatenate(frames_az), el=np.concatenate(frames_el))
with open(f'{a.out}/{a.route}{a.tag}.json', 'w') as fh:
    json.dump(info, fh)
print('DONE', a.route, 'wall_s', round(info['wall_s'], 1), flush=True)
app.close()
