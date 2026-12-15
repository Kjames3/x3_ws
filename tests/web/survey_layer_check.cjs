const assert = require('node:assert/strict');
const T = require('../../src/web/vendor/three/three.min.js');
require('../../src/web/survey-layer.js');

const scene = new T.Scene();
const controls = {saved:{checked:true}, scan:{checked:true}, opacity:{value:'.45'}};
const map = new Int16Array([2000,3000,500]);
let frame;
const layer = X3SurveyLayer.attach(T,scene,()=>{},map,()=>frame,controls);
const [saved,scan] = scene.children;
for (const yaw of [0,Math.PI/2,-Math.PI/2,Math.PI,.7]) {
    const c=Math.cos(yaw), s=Math.sin(yaw);
    // Map landmark (2,3) viewed from (1,1).
    const fwd=c+2*s, left=-s+2*c;
    frame = {pose:[1,1,yaw], points:new Int16Array([Math.round(fwd*1000),Math.round(left*1000),500])};
    layer.update();
    scene.updateMatrixWorld(true);
    const world = saved.localToWorld(new T.Vector3().fromBufferAttribute(saved.geometry.attributes.position,0));
    const observed = new T.Vector3().fromBufferAttribute(scan.geometry.attributes.position,0);
    assert.ok(world.distanceTo(observed)<.001);
}
assert.equal(saved.material.opacity,.45);
controls.saved.checked=false;
layer.update();
assert.ok(!saved.visible && scan.visible);
controls.scan.checked=false;
controls.saved.checked=true;
layer.update();
assert.ok(saved.visible && !scan.visible);
frame=null;
layer.update();
assert.ok(!saved.visible && !scan.visible);
assert.deepEqual([...map],[2000,3000,500]);
console.log('Survey layer alignment, independent toggles and missing samples passed');
