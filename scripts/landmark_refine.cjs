#!/usr/bin/env node
// Propose refined furniture position and yaw from the edges seen in two recorded drives.
//   node scripts/landmark_refine.cjs <survey.json> <drive-a.ndjson> <drive-b.ndjson> [--out report.json]
// Read-only: proposals are for review and are never written into the survey.
//
// An edge is located where the point density falls to half of its interior level.
// Symmetric pose noise leaves that point in place, unlike an overlap score or an
// outer quantile. The LiDAR is below the tabletops and the far rim reads several
// centimetres inset, so each edge only uses frames with the sensor outside it.
// A shift needs both opposite edges; one edge cannot separate shift from size.
const fs=require('node:fs'),path=require('node:path');
const {analyseDrive,report,readDrive,LIMITS:CHANGE}=require('./landmark_changes.cjs');
const {decode}=globalThis.X3LiveSurvey;

const SENSOR_X=.0432; // Mid-360 ahead of base_footprint
const LIMITS={
    alignment:.9,       // minimum scan-to-survey overlap
    range:3,            // metres from the robot; the cloud is 2.5 cm inside this
    outside:.1,         // sensor must be this far outside an edge to measure it
    inward:.3, outward:.35, search:.24,
    plateau:[-.21,-.09],// interior density window, metres from the saved edge
    plateauPoints:300, plateauShare:.25,
    tail:[.04,.15], tailShare:.15,  // density allowed beyond the edge
    soft:.03,           // maximum distance between the 40% and 60% crossings
    frames:20, visits:2, visitGap:5,
    agree:.02,          // maximum shift difference between drives
    minShift:.02, stable:.015, review:.1,
    minYaw:Math.PI/180, agreeYaw:1.5*Math.PI/180,
};
const BASE={sigma:.01,level:.5,slab:.05,band:.35};
// Arbitrary analysis choices. A real edge does not care about any of them.
const VARIANTS=[{sigma:.02},{level:.4},{level:.6},{slab:.03},{band:.25}].map(v=>({...BASE,...v}));
const EDGES=['+u','-u','+v','-v'];
const YAW_SIGN=[-1,1,1,-1]; // outward offset per unit t, for a CCW rotation

// Points near one edge as [outward offset, position along the edge], from frames
// with the sensor outside that edge.
function edgePoints(m,edge,rows){
    const c=Math.cos(m.yaw),s=Math.sin(m.yaw),axis=edge>>1,sign=edge&1?-1:1;
    const half=(axis?m.D:m.L)/2,length=axis?m.L:m.D;
    const points=[];
    let frames=0,visits=0,last=-Infinity,previous=-Infinity;
    for(const r of rows){
        const p=r.corrected,t=r.pose.stamp;
        if(!(t>previous))continue;
        previous=t;
        if(!p||!(p.score>=LIMITS.alignment)||Math.hypot(m.x-p.x,m.y-p.y)>LIMITS.range)continue;
        const a=Math.cos(p.yaw),b=Math.sin(p.yaw);
        const ox=p.x+a*SENSOR_X-m.x,oy=p.y+b*SENSOR_X-m.y;
        if(sign*(axis?c*oy-s*ox:c*ox+s*oy)-half<LIMITS.outside)continue;
        const before=points.length;
        for(let k=0;k<r.scan.length;k+=3){
            const dz=r.scan[k+2]-m.seat;
            if(Math.abs(dz)>.05)continue;
            const x=p.x+a*r.scan[k]-b*r.scan[k+1]-m.x,y=p.y+b*r.scan[k]+a*r.scan[k+1]-m.y;
            const u=c*x+s*y,v=c*y-s*x,n=sign*(axis?v:u)-half,along=(axis?u:v)/length;
            if(Math.abs(along)<.4&&n>-LIMITS.inward&&n<LIMITS.outward)points.push([n,along*length,Math.abs(dz)]);
        }
        if(points.length===before)continue;
        frames++;
        if(t-last>LIMITS.visitGap)visits++;
        last=t;
    }
    return {points,frames,visits,length};
}
function measure(sample,o=BASE,keep=()=>true,minimum=LIMITS.plateauPoints){
    if(sample.frames<LIMITS.frames||sample.visits<LIMITS.visits)return {reject:'too few views from outside this edge'};
    const xs=[];
    for(const [n,t,dz] of sample.points)
        if(dz<=o.slab&&Math.abs(t)<o.band*sample.length&&keep(t))xs.push(n);
    xs.sort((a,b)=>a-b);
    const first=v=>{let lo=0,hi=xs.length;while(lo<hi){const k=lo+hi>>1;if(xs[k]<v)lo=k+1;else hi=k}return lo};
    const count=(a,b)=>first(b)-first(a);
    const density=x=>{
        let sum=0;
        for(let i=first(x-4*o.sigma),end=first(x+4*o.sigma);i<end;i++)sum+=Math.exp(-(((x-xs[i])/o.sigma)**2)/2);
        return sum;
    };
    const [p0,p1]=LIMITS.plateau;
    if(count(p0,p1)<minimum)return {reject:'too few points inside the edge'};
    const inside=[],all=[];
    for(let x=-LIMITS.search;x<=LIMITS.search;x+=.005){
        const f=density(x);all.push(f);
        if(x>p0&&x<p1)inside.push(f);
    }
    inside.sort((a,b)=>a-b);
    const plateau=inside[inside.length>>1];
    if(!(plateau>0)||plateau<LIMITS.plateauShare*Math.max(...all))return {reject:'no surface plateau inside the edge'};
    // First rise to the level, scanning from outside in, then bisection.
    const crossing=level=>{
        const target=level*plateau,top=LIMITS.outward-.03;
        if(density(top)>=target)return null;
        for(let hi=top;hi>-LIMITS.search;hi-=.005)if(density(hi-.005)>=target){
            let lo=hi-.005;
            for(let k=0;k<12;k++){const mid=(lo+hi)/2;if(density(mid)>=target)lo=mid;else hi=mid}
            return (lo+hi)/2;
        }
        return null;
    };
    const offset=crossing(o.level);
    if(offset===null||Math.abs(offset)>LIMITS.search)return {reject:'another surface lies beyond the edge'};
    const [t0,t1]=LIMITS.tail;
    const tail=(count(offset+t0,offset+t1)/(t1-t0))/(count(p0,p1)/(p1-p0));
    if(tail>LIMITS.tailShare)return {reject:'another surface lies beyond the edge'};
    const outer=crossing(.4),inner=crossing(.6);
    if(outer===null||inner===null||outer-inner>LIMITS.soft)return {reject:'edge is not sharp'};
    return {offset};
}

// Centre shift along one local axis, from its two opposite edges in each drive.
function axisShift(samples,axis){
    const edges=[2*axis,2*axis+1],name='uv'[axis];
    const measured=edges.map(e=>samples.map(s=>measure(s[e])));
    for(const [i,e] of edges.entries()){
        const bad=measured[i].findIndex(r=>r.reject);
        if(bad>=0)return {axis:name,decision:'keep',reason:`${EDGES[e]} in drive ${'AB'[bad]}: ${measured[i][bad].reject}`};
    }
    const drives=samples.map((_,d)=>(measured[0][d].offset-measured[1][d].offset)/2);
    const shift=(drives[0]+drives[1])/2,spread=Math.abs(drives[0]-drives[1]);
    const offsets=measured.map(r=>r.map(v=>v.offset));
    const out={axis:name,shift,drives,edgeOffsets:offsets,
        sizeDifference:offsets.flat().reduce((a,b)=>a+b,0)/2};
    const keep=reason=>({...out,decision:'keep',reason});
    if(spread>LIMITS.agree)return keep('drives disagree on the shift');
    if(Math.abs(shift)<LIMITS.minShift)return keep('centre is already within 2 cm');
    if(drives[0]*drives[1]<=0||Math.abs(shift)<=spread)return keep('shift is within the difference between drives');
    for(const o of VARIANTS)for(const [d,s] of samples.entries()){
        const r=edges.map(e=>measure(s[e],o));
        if(r.some(v=>v.reject)||Math.abs((r[0].offset-r[1].offset)/2-drives[d])>LIMITS.stable)
            return keep('shift changes with the analysis settings');
    }
    if(offsets.flat().some(v=>Math.abs(v)>LIMITS.review))return keep('an edge is over 10 cm out: review by hand');
    return {...out,decision:'propose'};
}
// Yaw from the slope of the crossing along an edge. Both parallel edges must agree.
function yawChange(samples){
    const found=[];
    for(const axis of [0,1]){
        const estimates=[];
        for(const e of [2*axis,2*axis+1])for(const s of samples){
            const ends=[-1,1].map(side=>measure(s[e],BASE,t=>t*side>0,LIMITS.plateauPoints/2));
            if(ends.some(r=>r.reject))break;
            estimates.push(YAW_SIGN[e]*Math.atan2(ends[1].offset-ends[0].offset,BASE.band*s[e].length));
        }
        if(estimates.length===4)found.push(estimates);
    }
    if(!found.length)return {decision:'keep',reason:'no pair of parallel edges is measurable in both drives'};
    const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
    const all=found.flat(),yaw=mean(all);
    const out={yaw,estimates:all};
    // Each set is [edge 1 drive A, edge 1 drive B, edge 2 drive A, edge 2 drive B].
    if(found.some(e=>Math.abs(mean([e[0],e[2]])-mean([e[1],e[3]]))>LIMITS.agreeYaw||
                     Math.abs(mean([e[0],e[1]])-mean([e[2],e[3]]))>LIMITS.agreeYaw)||
       Math.max(...found.map(mean))-Math.min(...found.map(mean))>LIMITS.agreeYaw)return {...out,decision:'keep',reason:'edges or drives disagree on yaw'};
    if(Math.abs(yaw)<LIMITS.minYaw)return {...out,decision:'keep',reason:'yaw is already within 1 degree'};
    return {...out,decision:'propose'};
}
function refine(landmarks,statuses,drives){
    return landmarks.map(m=>{
        const out={id:m.id,source:m.source,kind:m.kind};
        if(statuses.get(m.id)!=='confirmed')return {...out,decision:'excluded',reason:statuses.get(m.id)};
        const samples=drives.map(rows=>EDGES.map((_,e)=>edgePoints(m,e,rows)));
        const axes=[0,1].map(a=>axisShift(samples,a)),yaw=yawChange(samples);
        const [du,dv]=axes.map(a=>a.decision==='propose'?a.shift:0);
        const turn=yaw.decision==='propose'?yaw.yaw:0;
        if(!du&&!dv&&!turn)return {...out,decision:'keep',axes,yaw};
        const c=Math.cos(m.yaw),s=Math.sin(m.yaw);
        const fit={x:m.x+c*du-s*dv,y:m.y+s*du+c*dv,yaw:m.yaw+turn};
        return {...out,decision:'propose',axes,yaw,change:{dx:fit.x-m.x,dy:fit.y-m.y,yaw:turn},fit};
    });
}
if(require.main===module){
    const args=process.argv.slice(2),at=args.indexOf('--out');
    const out=at<0?null:args.splice(at,2)[1];
    const [survey,...files]=args;
    if(!survey||files.length!==2||at>=0&&!out?.endsWith('.json')){
        console.error('Usage: node scripts/landmark_refine.cjs <survey.json> <drive-a.ndjson> <drive-b.ndjson> [--out report.json]');
        process.exit(2);
    }
    if(out&&[survey,...files].some(f=>path.resolve(f)===path.resolve(out)))throw Error('Refusing to overwrite an input');
    const {landmarks,map}=decode(fs.readFileSync(survey,'utf8'));
    const drives=files.map(f=>({name:path.basename(f,'.ndjson'),...readDrive(f)}));
    const changes=report(landmarks,drives.map(d=>({name:d.name,...analyseDrive(landmarks,d.rows,d.live)})),map);
    const statuses=new Map(changes.overall.map(e=>[e.id,e.status]));
    const items=refine(landmarks,statuses,drives.map(d=>d.rows));
    const cm=v=>(v<0?'':'+')+(100*v).toFixed(1);
    for(const e of items){
        console.log(`\n${e.source.padEnd(4)} ${e.decision}${e.reason?': '+e.reason:''}`);
        for(const a of e.axes||[])console.log(`     ${a.axis}    ${a.decision==='propose'?'propose':'keep'}`+
            (a.drives?`  shift A ${cm(a.drives[0])}  B ${cm(a.drives[1])} cm`:'')+(a.reason?'  '+a.reason:''));
        if(e.yaw)console.log(`     yaw  ${e.yaw.decision==='propose'?'propose '+(e.yaw.yaw*180/Math.PI).toFixed(1)+'°':'keep  '+e.yaw.reason}`);
    }
    if(out){
        fs.writeFileSync(out,JSON.stringify({format:'x3-landmark-refinement-2',drives:drives.map(d=>d.name),
            limits:{...LIMITS,base:BASE,variants:VARIANTS,changeDetection:CHANGE},items},null,2)+'\n');
        console.log('\nWrote '+out);
    }
}
module.exports={refine,edgePoints,measure};
