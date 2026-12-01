const assert=require('node:assert/strict'),fs=require('node:fs');
const source=fs.readFileSync('src/web/scene-view.js','utf8');
// Exercise the matrix arguments from the renderer itself against the former
// per-point equations across translated/rotated poses and world points.
const start=source.indexOf('oakPoints.matrix.set('),end=source.indexOf(');',start);
const expression=source.slice(start+'oakPoints.matrix.set('.length,end);
const matrix=new Function('pose','s','c',`return [${expression}];`);
for(const yaw of [-Math.PI,-1.2,0,.8,Math.PI])for(const x of [-3,0,2]){
 const pose={x,y:1.7,yaw},s=Math.sin(yaw),c=Math.cos(yaw),m=matrix(pose,s,c);
 for(const [px,py,pz] of [[1,2,3],[-4,.2,-.1],[0,0,0]]){
  const actual=[m[0]*px+m[1]*py+m[2]*pz+m[3],m[4]*px+m[5]*py+m[6]*pz+m[7],m[8]*px+m[9]*py+m[10]*pz+m[11]];
  const expected=[s*(px-pose.x)-c*(py-pose.y),pz,-c*(px-pose.x)-s*(py-pose.y)];
  actual.forEach((v,i)=>assert(Math.abs(v-expected[i])<1e-12));
 }
}
assert(source.includes('oakPoints.matrixAutoUpdate=false'));
console.log('Renderer matrix matches prior placement for 45 point/pose combinations');
