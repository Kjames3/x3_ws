const assert=require('node:assert/strict');
const {normals,surfaces,differences}=require('../../scripts/lab_surfaces.cjs');
const map=[];
for(let x=-600;x<=600;x+=40)for(let y=-400;y<=400;y+=40)map.push(x,y,750);
map.push(9000,9000,9000);
const n=normals(map);
assert.equal(n[2],127);
assert.equal(n.at(-1),0);
for(let x=-1200;x<=1200;x+=40)if(Math.abs(x)>400)
    for(let z=80;z<=2100;z+=40)map.push(x,2000,z);
const {boxes,patches}=surfaces(map,new Map([['0,0',6],['0,1',1]]));
assert.equal(patches,1);
assert.equal(boxes.filter(b=>b[6]===4).length,1);
const walls=boxes.filter(b=>b[6]===2);
assert.ok(walls.length>0);
assert.ok(walls.every(([x,,,w])=>Math.abs(x)>w/2),'wall crossed doorway');
const angle=.61,c=Math.cos(angle),s=Math.sin(angle);
const rotated=map.slice();
for(let i=0;i<map.length;i+=3){
    rotated[i]=Math.round(c*map[i]-s*map[i+1]);
    rotated[i+1]=Math.round(s*map[i]+c*map[i+1]);
}
const diagonal=surfaces(rotated,new Map());
assert.equal(diagonal.planes.length,1);
assert.ok(Math.abs(diagonal.planes[0].angle-angle)<.002);
assert.ok(diagonal.planes[0].p95mm<1);
for(const [x,y,,w,,,k] of diagonal.boxes)
    if(k===2)assert.ok(Math.abs(x*c+y*s)>w/2+200,'diagonal opening lost');
const {rectangles}=require('../../scripts/lab_planes.cjs');
const filled=new Set();
rectangles([[-1,0],[0,0],[1,0],[-1,1],[1,1]],(x,y,w,h)=>{
    for(let a=x-w/2;a<x+w/2;a++)for(let b=y-h/2;b<y+h/2;b++)filled.add(a+','+b);
});
assert.equal(filled.size,5);
assert.ok(!filled.has('0,1'));
const scan=[0,0,750, 1510,0,500, 1520,10,500, 1530,10,500];
const flags=differences(map,[[0,0,0,0],[.3,0,0,0],[2,0,0,0]],[scan,scan,scan]);
assert.deepEqual(flags.map(f=>Array.from(f)),[[0,0,0,0],[0,1,1,1],[0,0,0,0]]);
const repeated=[[0,0,0,0],[.3,0,0,0]];
assert.deepEqual([...differences(map,repeated,[scan,scan],new Map())[1]],[0,0,0,0]);
assert.deepEqual([...differences(map,repeated,[scan,scan],new Map([['10,0',5]]))[1]],[0,1,1,1]);
console.log('Normals, isolated points, fitted surfaces, doorway and temporal differences passed');
