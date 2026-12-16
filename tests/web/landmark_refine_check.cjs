// Synthetic checks for scripts/landmark_refine.cjs. No recordings needed.
const assert=require('node:assert/strict');
const {refine}=require('../../scripts/landmark_refine.cjs');
const table={id:'t',source:'T1',kind:'table',x:0,y:0,yaw:0,L:1.2,D:.7,H:.7,seat:.7};
const neighbour={...table,id:'n',source:'T2',y:.82};
function top(m){
    const points=[],c=Math.cos(m.yaw),s=Math.sin(m.yaw);
    for(let u=-m.L/2+.01;u<m.L/2;u+=.02)for(let v=-m.D/2+.01;v<m.D/2;v+=.02)
        points.push(m.x+c*u-s*v,m.y+s*u+c*v,m.seat);
    return new Float32Array(points);
}
function drive(actual,score=.97){
    const scan=top(actual);
    return Array.from({length:6},(_,i)=>({pose:{stamp:i+1},corrected:{x:0,y:-2,yaw:0,score},
        scan:scan.map((v,k)=>k%3===0?v:k%3===1?v+2:v)}));
}
const ok=new Map([['t','confirmed'],['n','confirmed']]);
const shifted={...table,x:.08,y:-.06};

let [result]=refine([table],ok,[drive(shifted),drive(shifted)]);
assert.equal(result.decision,'propose');
assert.ok(Math.abs(result.fit.x-.08)<.035&&Math.abs(result.fit.y+.06)<.035,JSON.stringify(result));
assert.ok(result.heldOut.every(h=>h.after>h.before));

assert.equal(result.fit.L,undefined,'dimensions are not fitted');

// A correction at the search limit needs a person to look at it.
[result]=refine([table],ok,[drive({...table,x:.2}),drive({...table,x:.2})]);
assert.equal(result.reason,'correction reached the search limit');

// Already correct: nothing to propose.
[result]=refine([table],ok,[drive(table),drive(table)]);
assert.equal(result.decision,'keep');

// One drive says it shifted and the other does not.
[result]=refine([table],ok,[drive(shifted),drive(table)]);
assert.equal(result.decision,'keep');

// Suspected moves and poorly aligned frames stay out of the fit.
for(const status of ['possibly moved','likely absent','conflicting'])
    assert.equal(refine([table],new Map([['t',status]]),[drive(shifted),drive(shifted)])[0].decision,'excluded');
[result]=refine([table],ok,[drive(shifted,.82),drive(shifted,.82)]);
assert.equal(result.reason,'too few surface cells');

// An adjacent table's surface does not drag this fit toward it.
const pair=p=>{const a=drive(p[0]),b=drive(p[1]);return a.map((r,i)=>({...r,
    scan:new Float32Array([...r.scan,...b[i].scan])}))};
const both=refine([table,neighbour],ok,[pair([table,neighbour]),pair([table,neighbour])]);
for(const r of both)assert.equal(r.decision,'keep',JSON.stringify(r));

console.log('Recovered offset, held-out rejection, exclusions and adjacent tables passed');
