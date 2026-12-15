const assert=require('node:assert/strict');
const {reconstruct,overlappingTop,onTop}=require('../../scripts/lab_furniture.cjs');
const {supports,splitDesks,rollingBase,storageEvidence}=require('../../scripts/lab_parts.cjs');
const points=[],yaw=.43;
function add(x,y,z){
    points.push([Math.cos(yaw)*x-Math.sin(yaw)*y,Math.sin(yaw)*x+Math.cos(yaw)*y,z]);
}
function surface(cx,width,depth,z){
    for(let x=-width/2;x<=width/2;x+=.018)
        for(let y=-depth/2;y<=depth/2;y+=.018)add(cx+x,y,z);
}
surface(0,1.4,.74,.74);
surface(2,.48,.46,.44);
assert.equal(reconstruct(points).filter(m=>m.kind==='chair').length,0,'A low shelf alone is insufficient');
for(let z=.45;z<=1;z+=.018)
    for(let x=1.78;x<=2.22;x+=.018)add(x,.24,z);
for(let z=.05;z<.42;z+=.018)add(2,0,z);
for(const x of [-.6,.6])for(const y of [-.3,.3])
    for(let z=.05;z<.7;z+=.018)add(x,y,z);
const models=reconstruct(points);
assert.equal(models.length,2);
const chair=models.find(m=>m.kind==='chair'),table=models.find(m=>m.kind==='table');
assert.ok(Math.cos(chair.yaw-yaw)>.96,'Backrest must resolve the heading sign');
assert.ok(Math.abs(chair.H-1)<.07&&chair.centralSupport);
assert.ok(Math.abs(table.L-1.4)<.09&&Math.abs(table.D-.74)<.09);
assert.ok(Math.abs(Math.sin(table.yaw-yaw))<.05);
assert.equal(table.legs.length,4);
assert.deepEqual(supports([],table,.74),[]);
assert.deepEqual(reconstruct([]),[]);
const tall=[];
for(let x=-.8;x<.8;x+=.018)for(let y=-.55;y<.55;y+=.018)tall.push([x,y,1.14]);
for(const x of [-.7,.7])for(const y of [-.45,.45])
    for(let z=.05;z<1.14;z+=.018)tall.push([x,y,z]);
const fragments=[0,.2,3].map((x,i)=>({id:'C'+i,x,y:0,kind:'table',review:{status:'fragment'}}));
require('../../scripts/lab_furniture.cjs').elevatedTables(tall,fragments);
assert.equal(fragments.length,4);
assert.equal(fragments[0].parent,fragments[3].id);
assert.equal(fragments[1].parent,fragments[3].id);
assert.equal(fragments[2].parent,undefined);
assert.equal(fragments[3].legs.length,4);
const top=[];
for(let i=0;i<90;i++)for(let j=0;j<80;j++)top.push([i*.02,j*.02,.72]);
assert.equal(splitDesks(top.filter(([x,y])=>x<.65||y>.76)).length,2);
const long=top.filter(([,y])=>y<.72);
assert.equal(splitDesks(long).length,1);
assert.equal(splitDesks(long.filter(([x])=>Math.abs(x-.9)>.06)).length,2);
const origin={x:0,y:0,yaw:0},post=[];
for(let z=.14;z<.33;z+=.005)post.push([0,0,z]);
assert.equal(rollingBase(post,origin,.44),null);
for(let i=0;i<5;i++)for(let d=.08;d<.31;d+=.008){
    const angle=i*2*Math.PI/5;
    post.push([d*Math.cos(angle),d*Math.sin(angle),.09]);
}
assert.equal(rollingBase(post,origin,.44).spokes.length,5);
const {applyReview,eligible}=require('../../scripts/lab_furniture.cjs');
const entry={key:'small-table',kind:'table',id:'C5',status:'partial',note:'Under desk',
    x:chair.x,y:chair.y,z:chair.seat,samples:chair.samples};
const review={survey:'lab',entries:[entry]};
const revised=applyReview(models,review,'lab').find(m=>m.review);
assert.equal(revised.kind,'table');
assert.equal(revised.H,null);
assert.equal(revised.back,null);
assert.equal(eligible(revised),false);
assert.equal(chair.kind,'chair');
assert.equal(eligible({...table,review:{status:'group'}}),false);
assert.throws(()=>applyReview(models,review,'other'),/another survey/);
assert.throws(()=>applyReview(models,{...review,entries:[entry,entry]},'lab'),/invalid/);
assert.throws(()=>applyReview(models,{...review,entries:[{...entry,x:100}]},'lab'),/Stale/);
const nearby=[{key:'nearby-chair',kind:'chair',samples:table.samples,x:table.x,y:table.y,z:table.seat}];
const annotated=applyReview(models,{...review,nearby,entries:[{...entry,kind:'equipment',status:'exclude'}]},'lab');
assert.equal(annotated.length,models.length);
assert.equal(annotated.find(m=>m.nearby).nearby[0].location,'unresolved');
assert.equal(eligible(annotated.find(m=>m.kind==='equipment')),false);
assert.throws(()=>applyReview(models,{...review,nearby:[{...nearby[0],x:100}]},'lab'),/Invalid nearby/);
const desk={...origin,H:.75,L:1.2,D:.7,kind:'table'};
const layer=[];
for(let i=-4;i<=4;i++)for(let j=-4;j<=4;j++)layer.push([i*.04,j*.04,.75]);
assert.equal(overlappingTop([desk],origin,.42,[]),undefined);
assert.equal(overlappingTop([desk],origin,.42,layer),desk);
assert.ok(!onTop(desk,[0,0,.42])&&!onTop(desk,[1,0,.75]));
assert.equal(overlappingTop([desk],{...origin,x:2},.42,layer),undefined);
const shelves=[];
for(let i=-14;i<=14;i++)for(let j=-8;j<=8;j++)
    for(const z of [.24,.47,.75])shelves.push([i*.04,j*.04,z]);
assert.match(storageEvidence(shelves,desk,.75).reason,/Stacked/);
const panel=[];
for(let z=.08;z<.69;z+=.02)for(let i=-15;i<=15;i++)panel.push([.6,i*.02,z]);
assert.equal(storageEvidence(panel,desk,.75).reason,null);
const cabinet=panel.concat(panel.map(([x,y,z])=>[-x,y,z]),panel.map(([x,y,z])=>[2*y,.35,z]));
assert.match(storageEvidence(cabinet,desk,.75).reason,/cabinet/);
console.log('Desk splitting, rolling bases, overhead masking and storage checks passed');
console.log('Table edges, isolated supports, seat, backrest and missing evidence passed');
