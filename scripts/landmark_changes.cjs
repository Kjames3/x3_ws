#!/usr/bin/env node
// Read-only change report for saved furniture landmarks.
//   node scripts/landmark_changes.cjs <survey.json> <drive.ndjson>... [--out report.json]
// Each drive needs its matching <drive>-furniture.json for live track matches.
// Nothing is written except the optional --out report.
const fs=require('node:fs'),path=require('node:path');
require('../src/web/survey-live.js');
const {decode,surfaceEvidence}=globalThis.X3LiveSurvey;

// Mid-360 origin above base_footprint (base_joint + livox_joint in the URDF).
const ORIGIN=[.0432,0,.31];
const LIMITS={
    alignment:.8,        // minimum scan-to-survey overlap for a usable frame
    lateSeconds:1.5,     // reception delay above the drive's median
    near:.8,far:4.5,     // landmark range in which a frame can give evidence
    pastMargin:.18,      // a contradicting return must end this far beyond the part
    passCells:3,         // distinct cells of a solid part crossed in one frame
    visitGap:5,          // seconds without a qualifying frame before a new visit
    frames:5,            // qualifying frames needed for either verdict
    conflictShare:.2,    // see-through frames, relative to full sightings, that need review
    trackFrames:5,       // destination sightings needed to suggest a move
    surveyPoints:40,     // reference points that show a destination was already occupied
};

// Only solid parts can contradict a landmark. Rays under a tabletop, or through
// the open space above a seat, are expected. Parts are shrunk to tolerate fit error.
// [u0,u1,v0,v1,z0,z1], u along L and v along D (+v is the backrest).
function solids(m){
    const w=.4*m.L,d=.4*m.D;
    const parts=[[-w,w,-d,d,m.seat-.05,m.seat+.03]];
    if(m.kind==='chair'&&m.H-m.seat>.3)parts.push([-w,w,.28*m.D,.55*m.D,m.seat+.15,m.H-.05]);
    return parts;
}
// Parameter interval of origin + t*dir inside an axis-aligned box, or null.
function crossing(o,dir,box){
    let lo=0,hi=Infinity;
    for(let k=0;k<3;k++){
        const a=box[2*k],b=box[2*k+1];
        if(Math.abs(dir[k])<1e-9){if(o[k]<a||o[k]>b)return null;continue}
        let p=(a-o[k])/dir[k],q=(b-o[k])/dir[k];
        if(p>q)[p,q]=[q,p];
        lo=Math.max(lo,p);hi=Math.min(hi,q);
        if(lo>hi)return null;
    }
    return [lo,hi];
}
// m is in the robot frame. Count the distinct solid cells that returns passed
// through, and the rays that stopped before reaching any solid part.
function rays(m,scan){
    const c=Math.cos(m.yaw),s=Math.sin(m.yaw);
    const local=(x,y)=>[c*(x-m.x)+s*(y-m.y),c*(y-m.y)-s*(x-m.x)];
    const o=[...local(ORIGIN[0],ORIGIN[1]),ORIGIN[2]];
    const parts=solids(m),cells=new Set();
    let short=0;
    for(let i=0;i<scan.length;i+=3){
        const p=[...local(scan[i],scan[i+1]),scan[i+2]];
        const dir=p.map((v,k)=>v-o[k]),length=Math.hypot(...dir);
        if(!(length>0))continue;
        for(const [n,box] of parts.entries()){
            const hit=crossing(o,dir,box);
            if(!hit)continue;
            if(hit[0]>1){short++;continue}
            if((1-hit[1])*length<LIMITS.pastMargin)continue;
            const t=(hit[0]+hit[1])/2;
            const u=(o[0]+t*dir[0]-box[0])/(box[1]-box[0]);
            const b=n?2:1,v=(o[b]+t*dir[b]-box[2*b])/(box[2*b+1]-box[2*b]);
            cells.add(16*n+4*Math.min(3,Math.floor(4*u))+Math.min(3,Math.floor(4*v)));
        }
    }
    return {cells:cells.size,short};
}
function toRobot(m,pose){
    const c=Math.cos(pose.yaw),s=Math.sin(pose.yaw),dx=m.x-pose.x,dy=m.y-pose.y;
    return {...m,x:c*dx+s*dy,y:c*dy-s*dx,yaw:m.yaw-pose.yaw};
}
function inside(m,x,y,margin=0){
    const c=Math.cos(m.yaw),s=Math.sin(m.yaw),dx=x-m.x,dy=y-m.y;
    return Math.abs(c*dx+s*dy)<=m.L/2+margin&&Math.abs(c*dy-s*dx)<=m.D/2+margin;
}

function tally(){return {frames:0,visits:0,bearings:new Map(),first:null,last:null,examples:[]}}
function note(t,frame,stamp,bearing){
    if(t.last===null||stamp-t.last>LIMITS.visitGap)t.visits++;
    t.frames++;t.first??=stamp;t.last=stamp;
    t.bearings.set(bearing,(t.bearings.get(bearing)||0)+1);
    if(t.examples.length<t.visits&&t.examples.length<6)t.examples.push(frame);
}
function summary(t){
    const iso=v=>v===null?null:new Date(v*1000).toISOString();
    return {frames:t.frames,visits:t.visits,
        bearingsDeg:[...t.bearings.keys()].sort((a,b)=>a-b),
        first:iso(t.first),last:iso(t.last),exampleFrames:t.examples};
}
// Repeated frames from one spot are one look. Require a second visit or bearing.
function strong(t){
    return t.frames>=LIMITS.frames&&(t.visits>=2||(t.bearingsDeg??[...t.bearings]).length>=2);
}

function analyseDrive(landmarks,rows,live=[]){
    const lags=rows.map(r=>r.received/1000-r.pose.stamp).filter(Number.isFinite).sort((a,b)=>a-b);
    const lag=lags[lags.length>>1]??0;
    const skipped={unaligned:0,poorAlignment:0,stale:0,poseJump:0};
    const items=landmarks.map(m=>({m,full:tally(),partial:tally(),through:tally(),track:tally(),
        inRange:0,blocked:0,robotInside:0}));
    const loose=[];
    let previous=null,last=-Infinity,usable=0;
    for(const [frame,r] of rows.entries()){
        const p=r.corrected,t=r.pose.stamp;
        if(!(t>last)||r.received/1000-t-lag>LIMITS.lateSeconds){skipped.stale++;continue}
        last=t;
        if(!p||![p.x,p.y,p.yaw].every(Number.isFinite)){skipped.unaligned++;continue}
        if(!(p.score>=LIMITS.alignment)){skipped.poorAlignment++;continue}
        const before=previous;previous={...p,t};
        if(before&&t-before.t<2){
            const dt=t-before.t;
            if(Math.hypot(p.x-before.x,p.y-before.y)>.5+.8*dt||
               Math.acos(Math.cos(p.yaw-before.yaw))>.4+2*dt){skipped.poseJump++;continue}
        }
        usable++;
        const scan=r.scan;
        const tracks=(live[frame]?.live||[]).filter(o=>!(o.age>1.5)).map(o=>{
            const c=Math.cos(p.yaw),s=Math.sin(p.yaw);
            return {...o,x:p.x+c*o.x-s*o.y,y:p.y+s*o.x+c*o.y};
        });
        for(const o of tracks)
            if((o.kind==='chair'||o.kind==='table')&&!landmarks.some(m=>inside(m,o.x,o.y,.3)))
                loose.push({...o,frame,stamp:t});
        for(const item of items){
            const m=item.m,range=Math.hypot(m.x-p.x,m.y-p.y);
            if(inside(m,p.x,p.y))item.robotInside++;
            if(range>=5)continue;
            const bearing=(Math.round(Math.atan2(p.y-m.y,p.x-m.x)*6/Math.PI)+12)%12*30;
            if(tracks.some(o=>o.kind===m.kind&&Math.abs((o.seat??o.H)-m.seat)<=.16&&
                Math.hypot(o.x-m.x,o.y-m.y)<=(m.kind==='chair' ? .32 : .52)))note(item.track,frame,t,bearing);
            const fit=toRobot(m,p),seen=surfaceEvidence(fit,scan);
            if(range>=LIMITS.near&&range<LIMITS.far)item.inRange++;
            if(seen?.full){note(item.full,frame,t,bearing);continue}
            if(seen?.partial){note(item.partial,frame,t,bearing);continue}
            if(range<LIMITS.near||range>=LIMITS.far)continue;
            const view=rays(fit,scan);
            if(view.cells>=LIMITS.passCells)note(item.through,frame,t,bearing);
            else if(view.short)item.blocked++;
        }
    }
    return {frames:rows.length,usable,skipped,loose,
        landmarks:items.map(({m,full,partial,through,track,...rest})=>({id:m.id,source:m.source,kind:m.kind,
            full:summary(full),partial:summary(partial),through:summary(through),track:summary(track),...rest}))};
}

// Furniture that was never registered is still in the master scan. It cannot
// be where a landmark moved to.
function occupied(map,x,y,z){
    let n=0;
    for(let i=0;i<map.length;i+=3)
        if(Math.abs(map[i+2]/1000-z)<.15&&Math.hypot(map[i]/1000-x,map[i+1]/1000-y)<.3&&
           ++n>=LIMITS.surveyPoints)return true;
    return false;
}
function destinations(m,loose,map){
    const near=(a,b)=>Math.abs(a-b)<=.3*Math.max(a,b);
    const groups=[];
    for(const o of loose){
        if(o.kind!==m.kind||Math.abs((o.seat??o.H)-m.seat)>.1)continue;
        if(!(near(o.L,m.L)&&near(o.D,m.D)||near(o.L,m.D)&&near(o.D,m.L)))continue;
        let g=groups.find(g=>Math.hypot(g.x-o.x,g.y-o.y)<.4);
        if(!g)groups.push(g={x:o.x,y:o.y,frames:new Set()});
        g.frames.add(o.frame);
    }
    return groups.filter(g=>g.frames.size>=LIMITS.trackFrames&&!occupied(map,g.x,g.y,m.seat))
        .map(g=>({x:+g.x.toFixed(2),y:+g.y.toFixed(2),frames:g.frames.size,
            exampleFrames:[...g.frames].slice(0,6)}));
}
function classify(entry,candidates){
    const present=strong(entry.full),absent=strong(entry.through);
    if(present&&absent&&entry.through.frames>=LIMITS.conflictShare*entry.full.frames)
        return {status:'conflicting',confidence:'low'};
    if(present)return {status:'confirmed',
        confidence:entry.full.frames>=30&&entry.through.frames<.1*entry.full.frames?'high':'medium'};
    // Any full sighting vetoes absence: a gap or a sparse sweep is not a removal.
    if(absent&&!entry.full.frames){
        const confidence=entry.through.frames>=30&&entry.through.frames>3*entry.partial.frames?'high':
            entry.through.frames>entry.partial.frames?'medium':'low';
        if(confidence!=='low')return candidates.length?
            {status:'possibly moved',confidence:'low'}:{status:'likely absent',confidence};
    }
    return {status:'insufficiently observed',confidence:'none'};
}
function report(landmarks,drives,map=[]){
    for(const d of drives){
        for(const entry of d.landmarks){
            const candidates=destinations(landmarks.find(m=>m.id===entry.id),d.loose,map);
            Object.assign(entry,classify(entry,candidates));
            if(entry.status==='possibly moved')entry.destinations=candidates;
        }
        delete d.loose;
    }
    const overall=landmarks.map(m=>{
        const each=drives.map(d=>({drive:d.name,status:d.landmarks.find(e=>e.id===m.id).status}));
        const known=[...new Set(each.map(e=>e.status).filter(s=>s!=='insufficiently observed'))];
        return {id:m.id,source:m.source,kind:m.kind,
            status:known.length===0?'insufficiently observed':known.length===1?known[0]:'differs between drives',
            drives:each};
    });
    return {format:'x3-landmark-changes-1',limits:LIMITS,origin:ORIGIN,overall,drives};
}

function readDrive(file){
    const rows=fs.readFileSync(file,'utf8').trim().split('\n').map(line=>{
        const r=JSON.parse(line);
        r.scan=new Float32Array(Uint8Array.from(Buffer.from(r.scan,'base64')).buffer);
        return r;
    });
    const tracks=file.replace(/\.ndjson$/,'-furniture.json');
    const live=fs.existsSync(tracks)?JSON.parse(fs.readFileSync(tracks,'utf8')):[];
    if(live.length&&live.length!==rows.length)throw Error('Track file does not match '+file);
    return {rows,live};
}
if(require.main===module){
    const args=process.argv.slice(2),at=args.indexOf('--out');
    const out=at<0?null:args.splice(at,2)[1];
    const [survey,...files]=args;
    if(!survey||!files.length||at>=0&&!out?.endsWith('.json')){
        console.error('Usage: node scripts/landmark_changes.cjs <survey.json> <drive.ndjson>... [--out report.json]');
        process.exit(2);
    }
    if(out&&[survey,...files].some(f=>path.resolve(f)===path.resolve(out)))throw Error('Refusing to overwrite an input');
    const {landmarks,map}=decode(fs.readFileSync(survey,'utf8'));
    if(!landmarks?.length)throw Error('Survey has no saved landmarks');
    const result=report(landmarks,files.map(file=>{
        const {rows,live}=readDrive(file);
        return {name:path.basename(file,'.ndjson'),...analyseDrive(landmarks,rows,live)};
    }),map);
    const cell=t=>t.frames?`${t.frames}f ${t.visits}v ${t.bearingsDeg.length}b`:'-';
    for(const d of result.drives){
        console.log(`\n${d.name}: ${d.usable}/${d.frames} usable frames`,d.skipped);
        console.table(Object.fromEntries(d.landmarks.map(e=>[e.source,{status:e.status,confidence:e.confidence,
            full:cell(e.full),partial:cell(e.partial),'see-through':cell(e.through),track:cell(e.track),
            blocked:e.blocked,inRange:e.inRange,robotInside:e.robotInside}])));
    }
    console.log('\nAcross drives (f frames, v visits, b 30-degree viewing bearings)');
    console.table(Object.fromEntries(result.overall.map(e=>[e.source,{status:e.status,
        ...Object.fromEntries(e.drives.map(d=>[d.drive,d.status]))}])));
    if(out){fs.writeFileSync(out,JSON.stringify(result,null,2)+'\n');console.log('Wrote '+out)}
}
module.exports={analyseDrive,report,readDrive,rays,solids,LIMITS};
