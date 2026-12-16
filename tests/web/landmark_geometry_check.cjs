// Measured furniture parts: selection rules, decoding, and placement in the Reality view.
const assert=require('node:assert');
const {tableParts,chairParts}=require('../../scripts/landmark_geometry.cjs');
const RF=require('../../src/web/reality-furniture.js');
const {decode}=globalThis.X3LiveSurvey;

const m={x:2,y:-1,yaw:.7,L:1.4,D:.7,H:.72,seat:.72};
function leg(u,v,top=.64){
    const out=[];
    for(let z=.08;z<top;z+=.01)for(let i=0;i<4;i++)out.push([u+.01*(i&1),v+.01*(i>>1),z]);
    return out;
}
function panelAt(u){
    const out=[];
    for(let t=-.3;t<=.3;t+=.02)for(let z=.09;z<.66;z+=.02)out.push([u,t,z]);
    return out;
}
const real=[...leg(-.6,.2),...panelAt(.69)];
const candidates=[{u:-.6,v:.2},{u:0,v:-.2}];
let r=tableParts(m,candidates,[real,real,real]);
assert.deepStrictEqual(r.parts.legs,[[-.6,.2]],'a full-height column is kept and an empty one is not');
assert.deepStrictEqual(r.parts.panels.map(p=>p.side),['+u']);
assert(Math.abs(r.parts.panels[0].at-.69)<.015,'panel plane');
assert(r.parts.panels[0].from<-.25&&r.parts.panels[0].to>.25,'panel extent');

r=tableParts(m,candidates,[real,real,panelAt(.69)]);
assert.deepStrictEqual(r.parts.legs,[],'a leg missing from one drive is not drawn');
r=tableParts(m,candidates,[real,leg(-.6,.2),real]);
assert.deepStrictEqual(r.parts.panels,[],'a panel missing from one drive is not drawn');
r=tableParts(m,candidates,[real,[...leg(-.6,.2),...panelAt(.61)],real]);
assert.deepStrictEqual(r.parts.panels,[],'recordings must put the panel in the same place');
r=tableParts(m,candidates,[leg(-.6,.2,.35),real,real]);
assert.deepStrictEqual(r.parts.legs,[],'a short object under the table is not a leg');
const clutter=[];
for(let x=-.78;x<-.42;x+=.015)for(let y=.02;y<.38;y+=.015)for(let z=.08;z<.64;z+=.03)clutter.push([x,y,z]);
r=tableParts(m,candidates,[clutter,clutter,clutter]);
assert.deepStrictEqual(r.parts.legs,[],'a column with no contrast against its surroundings is not a leg');

const chair={x:0,y:0,yaw:0,L:.5,D:.5,H:1,seat:.4};
const backPoints=[];
for(let u=-.22;u<=.22;u+=.01)for(let z=.52;z<1;z+=.01)backPoints.push([u,.2+.15*(z-.52),z]);
for(let z=.43;z<.52;z+=.01)backPoints.push([0,.2,z]); // narrow spine
const c=chairParts(chair,{back:{depth:.23,top:1},base:{u:.02,v:.03,spokes:[0,2,4].map(angle=>({angle,length:.35}))}},backPoints);
assert(c.parts.back.bottom>.47&&c.parts.back.bottom<.54,'the spine is not part of the backrest');
assert(c.parts.back.upper>c.parts.back.lower+.02,'lean is measured');
assert.strictEqual(c.parts.base.arms.length,3);
assert.deepStrictEqual(chairParts(chair,{},[]).parts,{},'nothing is invented without detections');

// Decoding keeps valid parts and rejects malformed ones.
const points=Buffer.from(new Int16Array([0,0,0]).buffer).toString('base64');
const survey=parts=>JSON.stringify({format:'x3-survey-1',objects:[],reference:points,landmarks:{survey:'a'.repeat(64),
    items:[{id:'lm-aaaaaaaaaaaa-bbbbbbbbbbbb',source:'T1',kind:'table',...m,matches:0,...(parts===undefined?{}:{parts})}]}});
const good={legs:[[-.6,.2]],panels:[{side:'+u',at:.69,from:-.3,to:.3,bottom:.09}]};
assert.deepStrictEqual(decode(survey(good)).landmarks[0].parts,good);
assert(!('parts' in decode(survey()).landmarks[0]),'surveys without parts still load');
for(const bad of [null,{legs:[[1]]},{legs:[[1e9,0]]},{panels:[{side:'up'}]},{back:{}},{base:{u:0,v:0,arms:[[0,-1]]}}])
    assert.throws(()=>decode(survey(bad)),/Invalid furniture parts/,JSON.stringify(bad));

// Placement: apply the group transform reality-mode.js uses and compare with the
// landmark frame. Asymmetric parts, so a mirrored axis cannot pass.
function world(o,part){
    const t=o.yaw+Math.PI/2,sx=-o.y+Math.cos(t)*part.x+Math.sin(t)*part.z,sz=-o.x-Math.sin(t)*part.x+Math.cos(t)*part.z;
    return [-sz,-sx,part.y];
}
function at(u,v){return [m.x+Math.cos(m.yaw)*u-Math.sin(m.yaw)*v,m.y+Math.sin(m.yaw)*u+Math.cos(m.yaw)*v]}
function near(got,want,what){want.forEach((v,i)=>assert(Math.abs(got[i]-v)<1e-9,what+' '+got+' != '+want))}
let parts=RF.layout('table',{...m,parts:{legs:[[.5,.2]],panels:[{side:'-u',at:-.68,from:-.1,to:.3,bottom:.1},{side:'+v',at:.33,from:-.6,to:.2,bottom:.1}]}});
assert.strictEqual(parts.length,4,'top, one leg, two panels and nothing else');
near(world(m,parts[0]),[m.x,m.y,m.H-.015],'top face is at the measured height');
near(world(m,parts[1]).slice(0,2),at(.5,.2),'leg');
near(world(m,parts[2]).slice(0,2),at(-.68,.1),'u panel');
near(world(m,parts[3]).slice(0,2),at(-.2,.33),'v panel');

parts=RF.layout('chair',{...m,H:1,seat:.4,parts:{back:{from:-.1,to:.3,bottom:.5,top:1,lower:.2,upper:.3},base:{u:.05,v:-.04,arms:[[.6,.35]]}}});
const back=parts.find(p=>p.rx),arm=parts.find(p=>p.ry);
near(world(m,back),[...at(.1,.25),.75],'backrest centre');
// The top of the backrest leans towards +v.
const topZ=back.z+Math.sin(back.rx)*back.sy/2;
near(world(m,{...back,z:topZ}).slice(0,2),at(.1,.25+Math.sin(-back.rx)*back.sy/2),'backrest lean');
assert(back.rx<0);
near(world(m,arm).slice(0,2),at(.05+Math.cos(.6)*.175,-.04+Math.sin(.6)*.175),'arm centre');
// three.js Y rotation takes local +X to (cos ry, 0, -sin ry).
const tip={x:arm.x+Math.cos(arm.ry)*.175,y:arm.y,z:arm.z-Math.sin(arm.ry)*.175};
near(world(m,tip).slice(0,2),at(.05+Math.cos(.6)*.35,-.04+Math.sin(.6)*.35),'arm direction');

// Objects without measured parts keep the generic model.
assert.strictEqual(RF.layout('table',m).filter(p=>p.sx<.06&&p.sz<.06).length,4);
console.log('landmark geometry checks passed');
