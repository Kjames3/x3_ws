const assert=require('node:assert/strict'),fs=require('node:fs');
require('../../src/web/survey-live.js');
const {association,decode,projectFurniture}=X3LiveSurvey;
const pose={x:0,y:0,yaw:0},base={kind:'table',id:'a',x:0,y:0,yaw:0,L:1,D:.7,H:1.15,seat:1.15};
const copy={...base,id:'b',x:.06};
const other={...base,id:'c',x:1.05};
const track={...base,id:1};
const live=association();
const run=(t,objects,scan=[],models=[base])=>live.update(models,pose,objects,scan,t);
assert.equal(run(0,[track,{...track,id:2}],[],[base,copy]).length,1);
assert.equal(run(.3,[track,{...other,id:2}],[],[base,other]).length,2);
live.clear();
assert.equal(run(1,[track,{...other,id:1}],[],[base,other]).length,1);
assert.equal(run(1.4,[])[0].evidence,'held');
run(2,[]);
assert.equal(run(2.4,[]).length,0);
assert.equal(run(3,[{...track,H:.7,seat:.7}]).length,0);
const surface=[];
for(const x of [-.4,0,.4])for(const y of [-.3,0,.3])surface.push(x,y,1.15);
for(let i=0;i<5;i++)assert.equal(run(4,[],surface).length,0);
assert.equal(run(4.3,[],surface).length,0);
assert.equal(run(4.6,[],surface)[0].evidence,'scan');
assert.equal(run(4.8,[track],surface).length,1);
assert.equal(run(7,[]).length,0);
const chair={...base,id:'seat',kind:'chair',seat:.45,H:.95};
const seat=surface.map((v,i)=>i%3===2?.45:v);
for(let i=0;i<4;i++)assert.equal(run(8+i*.2,[],seat,[chair]).length,0);
seat.push(0,.3,.65,0,.3,.9);
for(let i=0;i<3;i++)run(9+i*.2,[],seat,[chair]);
assert.equal(run(9.6,[],seat,[chair])[0].id,'seat');
live.clear();
assert.deepEqual(run(10,[]),[]);
const partial=surface.slice(0,6);
for(let i=0;i<6;i++)assert.equal(run(11+i*.4,[],partial).length,0);
for(let i=0;i<=4;i++)run(14+i*.5,[track]);
for(let i=1;i<=8;i++)assert.equal(run(16+i*.5,[],partial)[0].evidence,'held');
assert.equal(run(20.5,[],partial).length,0);
for(let i=0;i<=4;i++)run(21+i*.5,[track]);
run(24,[]);
assert.equal(run(24.5,[]).length,0);
assert.equal(run(25,[],partial).length,0);
live.clear();
const far={...base,x:3},screen=[1.5,-.14,.75,1.5,0,.75,1.5,.14,.75];
const behind=screen.map((v,i)=>i%3===0?4:v);
for(const cloud of [screen,behind]){
    live.clear();
    for(let i=0;i<=4;i++)run(26+i*.5,[far],[],[far]);
    for(let i=1;i<=8;i++){
        const shown=run(28+i*.5,[],cloud,[far]);
        assert.equal(shown.length,cloud===screen||i<=2?1:0);
    }
    assert.equal(run(32.5,[],cloud,[far]).length,0);
}
live.clear();
console.log('Duplicate fits, adjacent tables, stale poses, height gates, seat and back evidence passed');
if(process.argv[2]){
    const file=process.argv[3],frames=JSON.parse(fs.readFileSync(file.replace(/\.ndjson$/,'-furniture.json'),'utf8'));
    const models=decode(fs.readFileSync(process.argv[2],'utf8')).landmarks;
    const stats={},lines=fs.readFileSync(file,'utf8').trim().split('\n');
    assert.equal(lines.length,frames.length);
    const lastSeen=new Map();
    let shortGaps=0,missingSamples=0,closePairs=0;
    for(const [i,line] of lines.entries()){
        const r=JSON.parse(line),scan=new Float32Array(Uint8Array.from(Buffer.from(r.scan,'base64')).buffer);
        const input=frames[i].live;
        const prior=projectFurniture(models,r.corrected,input);
        const output=live.update(models,r.corrected,input,scan,r.pose.stamp).filter(m=>m.evidence);
        assert.equal(new Set(output.map(m=>m.id)).size,output.length);
        for(const [j,m] of output.entries()){
            const prev=lastSeen.get(m.id);
            if(prev&&i>prev.i+1&&r.pose.stamp-prev.t<=10){
                missingSamples+=i-prev.i-1;
                if(r.pose.stamp-prev.t<=5)shortGaps++;
            }
            lastSeen.set(m.id,{i,t:r.pose.stamp});
            for(const other of output.slice(j+1)){
                if(m.kind===other.kind&&Math.hypot(m.x-other.x,m.y-other.y)<.30)closePairs++;
            }
        }
        for(const m of models){
            const item=stats[m.source]??={prior:0,track:0,scan:0,held:0,starts:0,oldStarts:0};
            const found=output.find(o=>o.id===m.id),before=prior.some(o=>o.id===m.id);
            if(before){item.prior++;if(!item.before)item.oldStarts++}
            if(found){item[found.evidence]++;if(!item.shown)item.starts++}
            item.shown=!!found;item.before=before;
        }
    }
    const totals=Object.values(stats).reduce((a,r)=>{
        for(const k of ['prior','track','scan','held','starts','oldStarts'])a[k]=(a[k]||0)+r[k];
        return a;
    },{});
    console.log({frames:lines.length,totals,seen:Object.keys(stats).filter(k=>stats[k].track+stats[k].scan>0)});
    console.log({shortGaps,missingSamples,closePairs});
    console.table(stats);
}
