"""Run inside the Isaac Sim 5.1 container: load the digital twin meshes and check them.

    ./python.sh twin_isaac.py --twin /x3/twin --check rays.npz --out /x3/out

Writes twin.usd (open that in Isaac), ranges for the rays in rays.npz (o, d in the map frame),
two pictures, and what a dropped ball did over floor and over an open drop.
"""
import argparse
import json
import time

p = argparse.ArgumentParser()
p.add_argument('--twin', required=True)
p.add_argument('--check', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({'headless': True, 'width': 1280, 'height': 720})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from omni.physx import get_physx_scene_query_interface  # noqa: E402
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics, Vt  # noqa: E402

meta = json.load(open(f'{a.twin}/meta.json'))
world = World(stage_units_in_meters=1.0, physics_dt=1 / 60, rendering_dt=1 / 60)
stage = omni.usd.get_context().get_stage()
info = {}


def load_obj(path):
    v, f = [], []
    for line in open(path):
        if line[0] == 'v':
            v.append(line[2:])
        elif line[0] == 'f':
            f.append(line[2:])
    return np.loadtxt(v, dtype='f4'), np.loadtxt(f, dtype='i4') - 1


t0 = time.time()
root = UsdGeom.Xform.Define(stage, '/World/twin')
root.AddRotateZOp().Set(float(meta['building_yaw_deg']))
for name, rgb in (('floor', (.55, .55, .52)), ('wall', (.80, .82, .86)), ('ceiling', (.6, .7, .8)), ('barrier', (.9, .2, .2))):
    v, f = load_obj(f'{a.twin}/{name}.obj')
    m = UsdGeom.Mesh.Define(stage, f'/World/twin/{name}')
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, 'i4')))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.reshape(-1).astype('i4')))
    m.CreateSubdivisionSchemeAttr('none')
    m.CreateDoubleSidedAttr(True)
    m.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    if name == 'barrier':
        UsdGeom.Imageable(m).MakeInvisible()          # present in the file, off by default
        continue
    UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('none')   # exact triangles
    info[name] = len(f)
UsdLux.DomeLight.Define(stage, '/World/sky').CreateIntensityAttr(700.)
info['build_s'] = round(time.time() - t0, 1)
stage.Export(f'{a.out}/twin.usd')
print('SAVED', info, flush=True)

C = np.load(a.check)
balls = {}
for k in ('floor_xy', 'hole_xy'):
    b = UsdGeom.Sphere.Define(stage, f'/World/ball_{k}')
    b.CreateRadiusAttr(.1)
    b.AddTranslateOp().Set(Gf.Vec3d(float(C[k][0]), float(C[k][1]), .5))
    UsdPhysics.CollisionAPI.Apply(b.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(b.GetPrim())
    balls[k] = b
t0 = time.time()
world.reset()
info['physics_load_s'] = round(time.time() - t0, 1)
for _ in range(90):
    world.step(render=False)
for k, b in balls.items():
    info[k + '_ball_z'] = round(float(UsdGeom.XformCache().GetLocalToWorldTransform(b.GetPrim()).ExtractTranslation()[2]), 3)

q = get_physx_scene_query_interface()
r = np.full(len(C['o']), np.inf)
t0 = time.time()
for i, (o, d) in enumerate(zip(C['o'].tolist(), C['d'].tolist())):
    h = q.raycast_closest(carb.Float3(*o), carb.Float3(*d), 40.0)
    if h['hit']:
        r[i] = h['distance']
info['ray_loop_s'] = round(time.time() - t0, 1)
np.savez_compressed(f'{a.out}/ranges.npz', r=r)
print('RAYS', len(r), flush=True)

for name, eye, look in (('corridor', C['eye'], C['look']), ('above', C['eye2'], C['look2'])):
    if name == 'above':
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/twin/ceiling')).MakeInvisible()
    cam = rep.create.camera(position=tuple(map(float, eye)), look_at=tuple(map(float, look)), focal_length=16)
    ann = rep.AnnotatorRegistry.get_annotator('rgb')
    ann.attach([rep.create.render_product(cam, (1280, 720))])
    for _ in range(40):
        world.step(render=True)
    np.save(f'{a.out}/{name}.npy', np.asarray(ann.get_data())[:, :, :3])
json.dump(info, open(f'{a.out}/info.json', 'w'), indent=1)
print('DONE', json.dumps(info), flush=True)
app.close()
