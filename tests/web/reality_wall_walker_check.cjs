// A walker's trail must not become a wall; a real wall still must.
const assert = require('node:assert/strict');
const {WallHistory, WALL_SPAN_S} = require('../../src/web/reality-structure');
function run(minSpanS, speed) {
    const h = new WallHistory({minSpanS}); let walker = 0, wall = 0;
    for (let i=0;i<40;i++) {
        const xyz=[];
        for (let a=0;a<2*Math.PI;a+=.2) for (const z of [.3,.5,.8,1.1,1.4,1.7])
            xyz.push(-3+speed*i*.2+.25*Math.cos(a), 1+.03*Math.sin(a), z);
        for (let x=-2;x<2;x+=.05) for (const z of [.4,.85,1.35,1.75]) xyz.push(x,3,z);
        for (const w of h.update(xyz,{x:0,y:0,yaw:0},i*.2)) if (w.y0>2) wall++; else walker++;
    }
    return {walker,wall};
}
assert.ok([.5,.7,.9].some(v => run(0,v).walker > 0), 'test must reproduce the fault');
for (const v of [.3,.5,.7,.9,1.2]) {
    const r = run(WALL_SPAN_S,v);
    assert.equal(r.walker,0,`walker at ${v} m/s`); assert.ok(r.wall>=30);
}
console.log('Walker trail is not a wall; real wall kept');
