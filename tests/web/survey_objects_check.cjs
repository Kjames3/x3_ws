const assert=require('node:assert/strict');
const {cluster,differences,describe,match,evidence,displayCopy,planeContext,partialFit}=require('../../scripts/survey_objects.cjs');

const body=[];
for(let x=0;x<20;x++)for(let y=0;y<12;y++)for(let z=0;z<3;z++)
    body.push([.01+x*.02,.01+y*.02,.31+z*.01]);
const moved=body.map(([x,y,z])=>[2-y,x,z]);
assert.deepEqual(differences(body.flat(),body.flat()),[]);
const bridge=Array.from({length:22},(_,i)=>[.43+i*.06,.02,.31]);
assert.equal(cluster([...body,...moved,...bridge]).length,2);
assert.equal(describe(body.map(([x,y,z])=>[x,z,3*y])).shape,'vertical sheet');
const a={...describe(body),id:'A1'},b={...describe(moved),id:'B1'};
const {annotate,dominantPlane}=require('../../scripts/survey_objects.cjs');
const tilted=dominantPlane(body.map(([x,y])=>[x,y*.5,y*Math.sqrt(.75)]));
assert.ok(Math.abs(tilted.tiltFromVertical-30)<.01);
const example={before:[a],after:[b],pairs:[{from:a.id,to:b.id,accepted:false}]};
const labels=[{label:'Test',observations:[a,b].map(({id,origin,count})=>({id,origin,count}))}];
annotate(example,labels);
assert.equal(example.pairs[0].confirmed,true);
assert.equal(example.pairs[0].accepted,false);
labels[0].observations[0].count++;
assert.throws(()=>annotate(example,labels),/Stale/);
assert.equal(match([a],[b])[0].accepted,true);
const panel=body.map(([x,y,z])=>[x,z,3*y]);
const remote=panel.map(([x,y,z])=>[x+1,y,z]);
const scene=[...panel,...remote].flat();
const plane=planeContext(describe(panel),scene,scene);
assert.ok(plane.width<.45 && plane.height>.6);
assert.equal(plane.shared,1);
assert.equal(planeContext(describe(panel),scene,remote.flat()).shared,0);
assert.ok(partialFit(a,b).score>.95);
assert.equal(partialFit(a,describe(moved.map(([x,y,z])=>[x,y,z+1]))).score,0);
assert.ok(match([a],[b,{...b,id:'B2'}]).every(p=>!p.accepted));

const groups={
    before:[{id:'A1',points:[.01,.16,.31].map(y=>[1,y,.31]),size:[.4,.2]}],
    after:[{id:'B1',points:[.02,.32,.62].map(y=>[2,y,.31]),size:[.4,.2]}],
    pairs:[{from:'A1',to:'B1',accepted:true}]
};
const frames=Array.from({length:10},(_,i)=>[i,0,0,0]);
const scan=new Int16Array([2000,20,310,2000,320,310,2000,620,310]);
const map=Object.freeze([1000,10,310,1049,70,360,1049,70,360]);
function replay(n){
    evidence(groups,frames,frames.map((_,i)=>i<n?scan:new Int16Array()),[0,0,.31]);
    return displayCopy(groups,map);
}
assert.deepEqual(replay(0).map,map);
assert.deepEqual(replay(2).map,map);
assert.equal(groups.before[0].support,0);
assert.deepEqual(replay(9).map,map);
const result=replay(10);
assert.equal(result.removed,1);
assert.equal(result.added,3);
assert.deepEqual(result.map.slice(0,6),map.slice(3));
// A confirmed replacement can obscure the exact old point. Its neighbor
// remains, and the replacement is inserted after clearing the old samples.
const original=groups.before[0],arrival=groups.after[0];
groups.pairs[0]={from:'A1',to:'B1',accepted:false,confirmed:true};
const blocked=[1.4,.01,.31];
original.points.push(blocked);
const saved=[1400,10,310,1401,10,310];
assert.deepEqual(displayCopy(groups,saved).map.slice(0,6),saved);
const replacement={...arrival,id:'B2',replaces:'A1'};
groups.after.push(replacement);
const preview=displayCopy(groups,saved);
assert.deepEqual(preview.map.slice(0,3),saved.slice(3));
assert.equal(preview.removedBy.A1,1);
assert.equal(preview.addedBy.B2,3);
assert.equal(preview.addedBy.B1,0);
replacement.frames=2;
assert.deepEqual(displayCopy(groups,saved).map.slice(0,6),saved);
console.log('Survey object checks passed');
