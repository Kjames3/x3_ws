const assert=require('node:assert/strict');
const {diameters}=require('../../src/web/oak-splats.js');
const xyz=new Float32Array([0,0,1,.02,0,1,2,2,2]);
const colors=new Float32Array([1,0,0,1,0,0,1,0,0]);
const d=diameters(xyz,colors);
assert(Math.abs(d[0]-.027)<1e-6 && Math.abs(d[1]-.027)<1e-6);
assert(Math.abs(d[2]-.01)<1e-6);
colors.fill(160/255,0,3);
assert(Math.abs(diameters(xyz,colors)[0]-.01)<1e-6);
assert(diameters(new Float32Array(),new Float32Array()).length===0);
// Coincident returns cannot collapse the patch or cause division by zero.
const duplicate=diameters(new Float32Array([0,0,0,0,0,0]),new Float32Array(6));
assert([...duplicate].every(v=>Number.isFinite(v)&&v>=.008&&v<=.035));
console.log('Splat spacing, isolated points, uncertainty, duplicates and bounds passed');
// A dense plane covers grid-cell corners, even with one almost-coincident pair.
const plane=[];for(let y=-2;y<=2;y++)for(let x=-2;x<=2;x++)plane.push(x*.02,y*.02,1);
plane.push(.0001,0,1);
const rgb=new Float32Array(plane.length);for(let i=0;i<rgb.length;i+=3)rgb[i]=1;
const sizes=diameters(new Float32Array(plane),rgb);
assert(sizes[12]>.028,'close pair must not collapse interior coverage');
assert([...sizes].every(v=>v>=.008-1e-7&&v<=.035+1e-7));
// Strong color edges constrain expansion to half the distance (radius).
rgb[13*3]=0;rgb[13*3+2]=1;
assert(diameters(new Float32Array(plane),rgb)[12]<=.020001);
// Depth-disconnected surfaces cannot provide support across the 3 cm search gate.
assert(Math.abs(diameters(new Float32Array([0,0,1,0,0,1.1]),new Float32Array(6))[0]-.01)<1e-6);
console.log('Plane coverage, close-pair stability, color boundaries and depth gaps passed');
