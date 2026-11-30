// Memory / guessed shading and grey wall textures of the Reality view.
const assert = require('assert').strict;
const F = require('../../src/web/reality-furniture');
const T = require('../../src/web/reality-texture');
const S = require('../../src/web/reality-structure');

// fade: none while fresh, half at 10 s, full for never-witnessed furniture
assert.equal(F.memoryFade(1), 0);
assert.ok(Math.abs(F.memoryFade(10) - .5) < 1e-9);
assert.equal(F.memoryFade(Infinity), 1);

// evidence: one cloud is not enough; only the seen side counts; turning the
// robot (box yaw moves, tracker heading does not) keeps it, a real turn resets.
const cells = [];
for (let y = -.35; y <= .35; y += .05) for (let z = .1; z < .75; z += .05) cells.push({x: 1.6, y, z});
const o = {x: 2, y: 0, yaw: 0, L: .8, D: .8, H: .75}, ev = F.evidence();
F.observe(ev, o, 0, cells);
assert.ok(ev.hits.every(h => h < F.EVID_HITS));
F.observe(ev, o, 0, cells);
for (let k = 0; k < ev.hits.length; k++)
    assert.equal(ev.hits[k] >= F.EVID_HITS, k % F.EVID_N === 0, 'only the near column of the box is measured');
const q = Math.PI / 2;
F.observe(ev, {...o, x: 0, y: -2, yaw: -q}, 0, []);
assert.ok(ev.hits.some(h => h >= F.EVID_HITS), 'robot turn keeps evidence');
F.observe(ev, o, q, []);
assert.ok(ev.hits.every(h => h === 0), 'furniture turn resets evidence');
// Same axes as the model: base-left (+y) at yaw 0 is local -Z, i.e. D bin 0.
const side = F.evidence();
for (let i = 0; i < 2; i++) F.observe(side, o, 0, [{x: 2, y: .39, z: .1}]);
assert.equal(Math.floor(side.hits.findIndex(h => h >= F.EVID_HITS) / F.EVID_N), 0);

// restored landmarks are remembered, not fresh
const tr = new S.Tracker({});
tr.importLandmarks([{kind: 'table', X: 2, Y: 0, yaw: 0, L: 1.2, D: .7, H: .74}], 5);
const out = tr.update([], new Map(), new Set(), [], {x: 0, y: 0, theta: 0}, 5, {mapped: true});
assert.equal(out.length, 1);
assert.equal(out[0].memoryAge, Infinity);
assert.equal(out[0].age, 0);

// camera axes: Front looks forward, Left left, Right right
const hit = (role, x, y, z) => T.project(T.CAMERAS[role], x, y, z, [0, 0, 0]);
assert.ok(hit('Front', 2, 0, .3) && !hit('Front', -2, 0, .3));
assert.ok(hit('Left', 0, 2, .5) && !hit('Left', 0, -2, .5));
assert.ok(hit('Right', 0, -2, .5) && !hit('Right', 0, 2, .5));
assert.ok(hit('Front', 2, .5, .3)[0] < hit('Front', 2, -.5, .3)[0], 'left of scene is left in image');
assert.ok(hit('Front', 2, 0, .8)[1] < hit('Front', 2, 0, .2)[1], 'up in scene is up in image');

// bake: a wall ahead, left half bright; a box in front leaves a hole
const n = 640 * 400, data = new Uint8Array(n);
for (let k = 0; k < n; k++) data[k] = k % 640 < 326 ? 200 : 50;
const wall = {x0: 2.5, y0: 1, x1: 2.5, y1: -1, top: 2}, pose = {x: 3, y: 1, yaw: .4};
const frames = {Front: {data, w: 640, h: 400, gain: 1}};
const bake = cells => {
    const t = T.create(wall, pose);
    T.bake(t, wall, pose, frames, {Front: T.depthBuffer(T.CAMERAS.Front, cells)});
    return t;
};
const tex = bake([]);
const at = (t, y, z) => { const i = Math.floor(T.along(t, 2.5, y, pose) * T.W), j = Math.floor(z / T.TEXEL);
    return [t.rgba[4*(j*T.W+i)], t.rgba[4*(j*T.W+i)+3]]; };
assert.deepEqual(at(tex, .6, .4), [200, 255]);
assert.deepEqual(at(tex, -.6, .4), [50, 255]);
const block = [];
for (let y = .4; y < .8; y += .03) for (let z = .1; z < .7; z += .03) block.push({x: 1.5, y, z});
assert.equal(at(bake(block), .8, .4)[1], 0, 'occluded wall is not painted with the object');
// same wall seen after the robot turned and moved still matches, reversed ends too
const p2 = {x: 3.5, y: 1.2, yaw: 1};
const toBase = (x, y) => { const X = pose.x+Math.cos(pose.yaw)*x-Math.sin(pose.yaw)*y-p2.x, Y = pose.y+Math.sin(pose.yaw)*x+Math.cos(pose.yaw)*y-p2.y;
    return [Math.cos(p2.yaw)*X+Math.sin(p2.yaw)*Y, -Math.sin(p2.yaw)*X+Math.cos(p2.yaw)*Y]; };
const [a, b] = [toBase(2.5, -1), toBase(2.5, 1)];
assert.ok(T.matches(tex, {x0: a[0], y0: a[1], x1: b[0], y1: b[1]}, p2));
assert.ok(Math.abs(T.along(tex, a[0], a[1], p2) - T.along(tex, 2.5, -1, pose)) < 1e-9);
console.log('memory fade, measured/guessed grid, restored age, wall texture bake: ok');
