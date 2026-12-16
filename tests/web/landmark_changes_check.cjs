// Synthetic checks for scripts/landmark_changes.cjs. No recordings needed.
const assert=require('node:assert/strict');
const {analyseDrive,report}=require('../../scripts/landmark_changes.cjs');
const chair={id:'c',source:'C1',kind:'chair',x:0,y:0,yaw:0,L:.5,D:.5,H:1,seat:.45};
const table={id:'t',source:'T1',kind:'table',x:0,y:0,yaw:0,L:1,D:.7,H:.7,seat:.7};
const origin=[.0432,0,.31];
// Two viewpoints, two metres out, each facing the landmark.
const poses=[{x:-2,y:0,yaw:0,score:.95},{x:0,y:-2,yaw:Math.PI/2,score:.95}];
function local(p,[x,y,z]){
    const c=Math.cos(p.yaw),s=Math.sin(p.yaw);
    return [c*(x-p.x)+s*(y-p.y),c*(y-p.y)-s*(x-p.x),z];
}
// Returns lying on the ray through each target, at `reach` times its distance.
function cast(p,targets,reach){
    return new Float32Array(targets.flatMap(t=>local(p,t).map((v,k)=>origin[k]+reach*(v-origin[k]))));
}
function grid(m,z){
    const out=[];
    for(const u of [-.35,-.12,.12,.35])for(const v of [-.35,-.12,.12,.35])out.push([u*m.L,v*m.D,z]);
    return out;
}
function drive(scanAt,edit=()=>{}){
    const rows=[];
    poses.forEach((p,view)=>{
        for(let i=0;i<8;i++){
            const stamp=1000+view*20+i*.4;
            const row={pose:{stamp},received:stamp*1000+1000,corrected:{...p},scan:scanAt(p)};
            edit(row);rows.push(row);
        }
    });
    return rows;
}
function run(m,rows,live=[],map=[]){
    return report([m],[{name:'d',...analyseDrive([m],rows,live)}],map).drives[0];
}
const status=(m,rows)=>run(m,rows).landmarks[0].status;

const present=p=>new Float32Array(grid(chair,.45).concat([[0,.25,.65],[0,.25,.9]]).flatMap(q=>local(p,q)));
assert.equal(status(chair,drive(present)),'confirmed');

const gone=m=>p=>cast(p,grid(m,m.seat-.01),2.2);
assert.equal(status(chair,drive(gone(chair))),'likely absent');
assert.equal(status(table,drive(gone(table))),'likely absent');

// Something in front of the seat: unknown, not absent.
const blocked=drive(p=>cast(p,grid(chair,.44),.45));
assert.equal(status(chair,blocked),'insufficiently observed');
assert.ok(run(chair,blocked).landmarks[0].blocked>0);

// Seeing under a tabletop is normal.
assert.equal(status(table,drive(p=>cast(p,grid(table,.4),2.2))),'insufficiently observed');

// No returns, poor alignment, stale data and a single viewpoint are unknown.
assert.equal(status(chair,drive(()=>new Float32Array())),'insufficiently observed');
assert.equal(status(chair,drive(gone(chair),r=>r.corrected.score=.6)),'insufficiently observed');
assert.equal(status(chair,drive(gone(chair),r=>r.corrected=null)),'insufficiently observed');
const late=drive(gone(chair));
late.push(...Array.from({length:20},(_,i)=>({...late[0],pose:{stamp:2000+i},received:(2000+i)*1000+1000})));
for(const r of late.slice(0,16))r.received+=5000;
assert.equal(run(chair,late).skipped.stale,16);
assert.equal(status(chair,drive(gone(chair)).slice(0,8)),'insufficiently observed');

// One full sighting vetoes absence.
const once=drive(gone(chair));once[0].scan=present(poses[0]);
assert.equal(status(chair,once),'insufficiently observed');

// Strong evidence both ways is flagged for review.
const both=drive(gone(chair)).concat(drive(present).map(r=>({...r,
    pose:{stamp:r.pose.stamp+100},received:r.received+100000})));
assert.equal(status(chair,both),'conflicting');

// A few see-through frames among many full sightings are not a conflict.
const mostly=Array.from({length:5},(_,n)=>drive(present).map(r=>({...r,
    pose:{stamp:r.pose.stamp+100*(n+1)},received:r.received+100000*(n+1)}))).flat();
assert.equal(status(chair,drive(gone(chair)).filter((_,i)=>i%3===0).concat(mostly)),'confirmed');

// A move needs matching evidence at a destination.
const rows=drive(gone(chair));
const track=(patch={})=>rows.map(r=>({live:[{kind:'chair',L:.5,D:.5,H:1,seat:.45,age:0,
    ...Object.fromEntries(['x','y'].map((k,i)=>[k,local(r.corrected,[1.5,1.5,0])[i]])),...patch}]}));
const moved=run(chair,rows,track()).landmarks[0];
assert.equal(moved.status,'possibly moved');
assert.ok(Math.hypot(moved.destinations[0].x-1.5,moved.destinations[0].y-1.5)<.05);
// A chair that was already in the master scan is not a destination.
const existing=Array.from({length:60},()=>[1500,1500,450]).flat();
assert.equal(run(chair,rows,track(),existing).landmarks[0].status,'likely absent');
assert.equal(run(chair,rows,track({seat:.75})).landmarks[0].status,'likely absent');
assert.equal(run(chair,rows,track({age:3})).landmarks[0].status,'likely absent');

console.log('Confirmed, absent, occluded, under-table, stale, conflicting and moved cases passed');
