// Avatar smoothing: moves between tracker samples, no jumps, stays still for a still person.
const assert = require('node:assert/strict');
const { Follower, toRobot } = require('../../src/web/person-motion');
const DT = 1 / 30;

// A 1 m/s walker sampled every 0.2 s, each sample 0.35 s old on arrival.
function walk(noise = 0) {
    const f = new Follower(), steps = [];
    let prev = null, out;
    for (let i = 0; i < 180; i++) {
        const k = Math.floor(i / 6), t = i * DT;
        out = f.step({ key: k, x: k * 0.2 + (k % 2 ? noise : -noise), y: 0, vx: 1, vy: 0, age: 0.35 + (i % 6) * DT }, DT);
        if (prev !== null && i > 30) steps.push(out.x - prev);
        prev = out.x;
    }
    return { steps, out, truth: 179 * DT + 0.35 };
}
const clean = walk();
assert.ok(Math.min(...clean.steps) > 0.025 && Math.max(...clean.steps) < 0.042, 'even per-frame motion');
assert.ok(Math.abs(clean.out.x - clean.truth) < 0.05, 'latency predicted away');
assert.ok(Math.abs(clean.out.speed - 1) < 0.1, 'stride speed matches travel');
assert.ok(Math.max(...walk(0.08).steps.map(Math.abs)) < 0.09, 'a 16 cm correction is spread over frames');

// Velocity noise on a standing person does not move the avatar.
const s = new Follower();
let o;
for (let i = 0; i < 90; i++) o = s.step({ key: Math.floor(i / 6), x: 2, y: 1, vx: 0.2, vy: 0, age: 0.4 }, DT);
assert.ok(Math.hypot(o.x - 2, o.y - 1) < 1e-9 && o.speed < 1e-6);

// No new sample: coast, then hold.
const h = new Follower(), q = { key: 1, x: 0, y: 0, vx: 1, vy: 0, age: 0.35 };
for (let i = 0; i < 90; i++) o = h.step(q, DT);
assert.ok(Math.abs(o.x - 0.80) < 1e-6, 'lead 0.35 + coast 0.45');

// A large jump (odom reset, wrong match) is shown at once.
o = h.step({ key: 2, x: 5, y: 0, vx: 0, vy: 0, age: 0.35 }, DT);
assert.equal(o.x, 5);

const r = toRobot({ x: 1, y: 1, theta: Math.PI / 2 }, 1, 3);
assert.ok(Math.abs(r.fwd - 2) < 1e-9 && Math.abs(r.left) < 1e-9);
console.log('Person motion smoothing OK');
