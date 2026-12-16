// Synthetic checks for scripts/landmark_refine.cjs. No recordings needed.
const assert=require('node:assert/strict');
const {refine,edgePoints,measure}=require('../../scripts/landmark_refine.cjs');
const table={id:'t',source:'T1',kind:'table',x:0,y:0,yaw:0,L:1.2,D:.8,H:.7,seat:.7};
let state=7;
const random=()=>(state=Math.imul(state,1664525)+1013904223>>>0)/4294967296;
const gaussian=()=>Math.sqrt(-2*Math.log(random()+1e-12))*Math.cos(2*Math.PI*random());
// A flat top with blurred returns, viewed twice from each side.
function drive(actual,{blur=.03,farInset=0,extra=[],sides=[0,1,2,3]}={}){
    const rows=[],c=Math.cos(actual.yaw),s=Math.sin(actual.yaw);
    let stamp=0;
    for(let visit=0;visit<2;visit++)for(const side of sides){
        stamp+=20;
        const axis=side>>1,sign=side&1?-1:1,out=(axis?actual.D:actual.L)/2+.9;
        const px=axis?0:sign*out,py=axis?sign*out:0;
        for(let frame=0;frame<15;frame++){
            const scan=[];
            const add=(u,v)=>scan.push(actual.x+c*u-s*v+gaussian()*blur-px,actual.y+s*u+c*v+gaussian()*blur-py,actual.seat);
            const box=[-actual.L/2,actual.L/2,-actual.D/2,actual.D/2];
            // Pull in the edge opposite this viewpoint.
            box[2*axis+(sign>0?0:1)]+=sign*farInset;
            for(let n=0;n<1200;n++)add(box[0]+random()*(box[1]-box[0]),box[2]+random()*(box[3]-box[2]));
            for(const [u0,u1,v0,v1] of extra)for(let n=0;n<700;n++)add(u0+random()*(u1-u0),v0+random()*(v1-v0));
            rows.push({pose:{stamp:stamp+=.4},corrected:{x:px,y:py,yaw:0,score:.97},scan:new Float32Array(scan)});
        }
    }
    return rows;
}
const ok=new Map([['t','confirmed']]);
const run=(actual,options)=>refine([table],ok,[drive(actual,options),drive(actual,options)])[0];

// Symmetric blur must not move an edge or grow the table.
const rows=drive(table);
for(let e=0;e<4;e++){
    const r=measure(edgePoints(table,e,rows));
    assert.ok(Math.abs(r.offset)<.01,`edge ${e}: ${JSON.stringify(r)}`);
}
let result=run(table);
assert.equal(result.decision,'keep');
for(const a of result.axes){
    assert.equal(a.reason,'centre is already within 2 cm');
    assert.ok(Math.abs(a.sizeDifference)<.015,JSON.stringify(a));
}

// A real offset is recovered on each axis.
result=run({...table,x:.04,y:-.035});
assert.equal(result.decision,'propose',JSON.stringify(result));
assert.ok(Math.abs(result.fit.x-.04)<.01&&Math.abs(result.fit.y+.035)<.01,JSON.stringify(result.fit));

// So is a rotation.
result=run({...table,yaw:3*Math.PI/180},{blur:.015});
assert.equal(result.yaw.decision,'propose',JSON.stringify(result.yaw));
assert.ok(Math.abs(result.yaw.yaw*180/Math.PI-3)<.8,JSON.stringify(result.yaw));

// An inset far rim does not bias the fit: each edge uses its near-side views.
result=run(table,{farInset:.1});
for(const a of result.axes)assert.ok(Math.abs(a.shift)<.015,JSON.stringify(a));

// A surface abutting one edge leaves that axis unknown.
result=run(table,{extra:[[-.6,.6,.4,.75]]});
assert.equal(result.axes[1].decision,'keep');
assert.match(result.axes[1].reason,/^\+v .*(beyond the edge|plateau)/);
assert.equal(result.axes[1].shift,undefined);

// One clean edge cannot separate a shift from a size error.
result=run({...table,x:.04},{sides:[0,2,3]});
assert.equal(result.axes[0].decision,'keep');
assert.match(result.axes[0].reason,/^-u .*too few views/);

// Drives that disagree do not produce a proposal.
result=refine([table],ok,[drive({...table,x:.06}),drive(table)])[0];
assert.equal(result.axes[0].reason,'drives disagree on the shift');

// A large offset goes to hand review.
result=run({...table,x:.14});
assert.equal(result.axes[0].decision,'keep');

// Landmarks that are not confirmed stay out of the fit.
for(const status of ['possibly moved','likely absent','conflicting'])
    assert.equal(refine([table],new Map([['t',status]]),[rows,rows])[0].decision,'excluded');

console.log('Blur, shift, yaw, far-rim, abutting surface, single edge and disagreement cases passed');
