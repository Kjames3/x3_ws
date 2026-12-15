const assert=require('node:assert/strict'),fs=require('node:fs');
const T=require('../../src/web/vendor/three/three.min.js');
require('../../src/web/survey-match.js');
require('../../src/web/survey-live.js');
const {decode,follow,attach}=X3LiveSurvey;
const table={id:'survey-1',kind:'table',x:2,y:2,yaw:1,L:1.45,D:.75,H:.72};
const chair={id:'survey-2',kind:'chair',x:1,y:2,yaw:0,L:.52,D:.45,H:.96,seat:.46};
const observed=[{...table,x:1.2,y:-1,yaw:.7,L:.9},{...chair,x:.95,y:.1,seat:.43}];
const matched=X3LiveSurvey.projectFurniture([table,chair],{x:1,y:1,yaw:Math.PI/2},
    [...observed,observed[0],{...chair,x:9}]);
assert.equal(matched.length,2);
const top=matched.find(m=>m.kind==='table');
assert.ok(Math.abs(top.x-1)<1e-6&&Math.abs(top.y+1)<1e-6);
assert.equal(top.L,table.L);
assert.equal(top.yaw,1-Math.PI/2);
assert.equal(matched.find(m=>m.kind==='chair').seat,.46);
assert.equal(observed[0].L,.9);
assert.throws(()=>decode('{}'));
const anchor={fit:{x:2,y:1,yaw:Math.PI/2},odom:{x:1,y:0,yaw:0}};
assert.deepEqual(follow(anchor,{x:2,y:0,yaw:0}),[2,2,Math.PI/2]);
const els={};
global.document={getElementById:id=>els[id]??={add(){},replaceChildren(){}}};
global.Option=class {};
global.Worker=class{
    postMessage({map,scan}){this.onmessage({data:X3Match.index(map).locate(scan)})}
    terminate(){}
};
async function test(){
    const scene=new T.Scene(),adapter=attach(T,scene),group=scene.children[0];
    const el=id=>document.getElementById('survey-'+id);
    const points=[];
    for(let i=0;i<200;i++)points.push(30*i-2300,Math.round(1600*Math.sin(i*.12)),300+i*5);
    const map=Buffer.from(new Int16Array(points).buffer).toString('base64');
    const input=JSON.stringify({format:'x3-survey-1',reference:map,updated:map,objects:[]});
    await el('file').onchange({target:{files:[{text:async()=>input}]}});
    assert.equal(el('fitted').disabled,true);
    const roles=Buffer.alloc(points.length/3);roles[0]=2;roles[1]=3;
    const wall=[1200,500,700,600,12,1400,2,Math.PI/2];
    const table=[0,0,800,500,600,32,3,0];
    const fitted={kind:roles.toString('base64'),boxes:[wall,table]};
    const survey={...JSON.parse(input),fitted,updatedFitted:fitted};
    const {build}=require('../../scripts/lab_landmarks.cjs');
    const master='a'.repeat(64);
    const models=[{id:'T1',kind:'table',x:1,y:0,yaw:0,L:1,D:.5,H:.7,seat:.7,matches:3},
        {id:'C1',kind:'chair',x:2,y:0,yaw:0,L:.5,D:.5,H:1,seat:.45}];
    const registry=build(models,master,null,()=>true,true);
    const changed=build([{...models[1],id:'C8',x:2.03},models[0]],master,registry,()=>true,false);
    assert.equal(changed.items[0].id,registry.items[1].id);
    assert.equal(changed.items[0].matches,null);
    assert.equal(changed.items[1].matches,3);
    assert.throws(()=>build(models,'b'.repeat(64),registry,()=>true,false));
    assert.throws(()=>build([models[0],models[0]],master,registry,()=>true,false));
    survey.landmarks=registry;
    assert.throws(()=>decode(JSON.stringify({...survey,landmarks:{...registry,items:[registry.items[0],registry.items[0]]}})));
    assert.throws(()=>decode(JSON.stringify({...survey,fitted:{...fitted,kind:'AA=='}})));
    assert.throws(()=>decode(JSON.stringify({...survey,fitted:{...fitted,boxes:[[...wall,1]]}})));
    await el('file').onchange({target:{files:[{text:async()=>JSON.stringify(survey)}]}});
    el('fitted').checked=true;el('alpha').value='0.4';
    const scan=Float32Array.from(points,x=>x*.001);scan.stamp=1;
    const pose={stamp:1,x:0,y:0,yaw:0,receivedAt:0};
    const d={surroundingsCloud:scan,surroundingsCloudAt:0,surroundingsPoses:[pose]};
    el('align').onclick();adapter.update(d,0);
    assert.equal(group.visible,true);
    const [dots,,mesh]=group.children;
    assert.equal(mesh.visible,false);
    adapter.update(d,0,true);
    assert.equal(mesh.visible,true);
    assert.equal(mesh.material.opacity,.4);
    assert.equal(dots.geometry.drawRange.count,roles.length-2);
    const matrix=new T.Matrix4();
    mesh.getMatrixAt(0,matrix);
    assert.ok(new T.Vector3().applyMatrix4(matrix).distanceTo(new T.Vector3(-.5,.7,-1.2))<1e-6);
    assert.ok(new T.Vector3(0,0,1).applyMatrix4(matrix).distanceTo(new T.Vector3(.1,.7,-1.2))<1e-6);
    el('fitted').checked=false;adapter.update(d,0,true);
    assert.equal(mesh.visible,false);
    assert.equal(dots.geometry.drawRange.count,roles.length);
    el('edits').checked=false;el('edits').onchange();
    assert.equal(mesh.parent,null);
    assert.equal(group.children.length,4);
    el('fitted').checked=el('stable').checked=el('landmarks').checked=true;
    adapter.update(d,0,true);
    const lines=group.children[3];
    assert.equal(lines.geometry.attributes.position.count,22);
    assert.ok(lines.visible);
    assert.deepEqual(adapter.project([]),[]);
    assert.equal(adapter.project([models[0]])[0].id,registry.items[0].id);
    el('landmarks').checked=false;adapter.update(d,0,true);assert.equal(lines.visible,false);
    d.surroundingsPoses=[];adapter.update(d,40);assert.equal(group.visible,true);
    adapter.update(d,260);assert.equal(group.visible,false);
    d.surroundingsPoses=[pose];adapter.update(d,280);assert.equal(group.visible,true);
    adapter.update(d,701);assert.equal(group.visible,false);
    el('clear').onclick();assert.equal(el('tools').hidden,true);
    assert.equal(group.children.length,2);
    console.log('Survey import, tracking, synchronization and timeout passed');
    if(!process.argv[2])return;
    const dir=process.argv[2];
    if(process.argv[3]?.endsWith('.ndjson')){
        const map=decode(fs.readFileSync(dir+'/surroundings.survey.json','utf8')).map;
        const index=X3Match.index(map,false);
        const lines=require('node:readline').createInterface({input:fs.createReadStream(process.argv[3])});
        let current,min=1,original=1,count=0;
        for await(const line of lines){
            const {pose,estimate,overlap,scan}=JSON.parse(line);
            if(!estimate)continue;
            const xyz=new Float32Array(Uint8Array.from(Buffer.from(scan,'base64')).buffer);
            const fit=index.track(X3Match.sample(xyz),...(current?follow(current,pose):estimate));
            current={fit,odom:pose};
            original=Math.min(original,overlap);min=Math.min(min,fit.score);count++;
        }
        console.log({count,original,min,final:current?.fit});
        assert.ok(count>0&&min>=.55&&min>=original-.02);
        return;
    }
    if(process.argv[3]){
        // Optional stationary capture. Each row holds a base64 float32 XYZ cloud.
        const surveyMap=decode(fs.readFileSync(dir+'/surroundings.survey.json','utf8'));
        const index=X3Match.index(surveyMap.map);
        const frames=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
        assert.ok(frames.length>=3);
        const fits=frames.map(({scan})=>{
            const bytes=Uint8Array.from(Buffer.from(scan,'base64'));
            const fit=index.locate(new Float32Array(bytes.buffer));
            assert.ok(fit,'No unique stationary match');
            return fit;
        });
        const span=axis=>Math.max(...fits.map(axis))-Math.min(...fits.map(axis));
        const dx=span(p=>p.x),dy=span(p=>p.y);
        const yaw=span(p=>Math.atan2(Math.sin(p.yaw-fits[0].yaw),Math.cos(p.yaw-fits[0].yaw)));
        console.log({samples:fits.length,dx,dy,yawDegrees:yaw*180/Math.PI});
        assert.ok(dx<.05&&dy<.05&&yaw<.03);
        return;
    }
    const data=decode(fs.readFileSync(dir+'/comparison.survey.json','utf8'));
    const s=JSON.parse(fs.readFileSync(dir+'/comparison.html','utf8').split('<script>const survey=')[1].split('</script>')[0]);
    for(const [fit,source] of [[data.fitted,s.surfaces],[data.updatedFitted,s.updated?.surfaces]]){
        if(!source)continue;
        assert.deepEqual(fit.boxes,source.boxes.filter(b=>[2,3].includes(b[6])));
        assert.equal(Buffer.from(fit.roles).toString('base64'),source.kind);
    }
    const scans=new Int16Array(Buffer.from(s.scans,'base64').buffer),m=X3Match.index(data.updated||data.map);
    assert.equal(m.locate(new Float32Array(0)),null);
    let n=0,max=0,angle=0;
    for(let i=0;i<s.frames.length;i+=100){
        const [,x,y,t]=s.frames[i],row=Float32Array.from(scans.subarray(i*s.count*3,(i+1)*s.count*3),v=>v/1000);
        const p=m.locate(row);assert.ok(p,'No match for frame '+i);
        max=Math.max(max,Math.hypot(p.x-x,p.y-y));angle=Math.max(angle,Math.acos(Math.cos(p.yaw-t)));n++;
    }
    console.log({frames:n,maxMetres:max,maxDegrees:angle*180/Math.PI});
    assert.ok(max<.15&&angle<.08);
}
test().catch(e=>{console.error(e);process.exitCode=1});
