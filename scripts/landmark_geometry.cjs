#!/usr/bin/env node
// Add measured parts (legs, end panels, backrests, rolling bases) to survey landmarks.
//   node scripts/landmark_geometry.cjs <survey.json> <master-dir> <drive-a.ndjson> <drive-b.ndjson> --out <new.survey.json>
// Writes a copy of the survey. Landmark poses and every other field are unchanged.
//
// <master-dir> holds lab.ply and the furniture.json the landmarks came from. Its
// detected legs and sides are only candidates. A table support is kept when the
// master and both drives show it. Parts are in the landmark frame: u along L,
// v along D (a chair back is at +v), z up from the floor, metres.
const fs=require('node:fs'),path=require('node:path');
const {read}=require('./lab_furniture.cjs');
const {readDrive}=require('./landmark_changes.cjs');
const {decode}=globalThis.X3LiveSurvey;

const LIMITS={
    alignment:.9, range:3,
    legCoverage:.85,    // share of 5 cm height bins with returns in the column
    legContrast:1.5,    // column density over the density of a ring around it
    panelFill:.7,       // share of a 10 x 6 grid over the side with returns
    panelShare:.5,      // share of the returns near that side lying on the plane
    panelOffset:[-.12,.06], // plane position relative to the saved edge
    panelAgree:.041,    // maximum plane disagreement between recordings
};
const SIDES=['-u','+u','-v','+v'];
const round=v=>Math.round(v*1000)/1000;
function quantile(sorted,p){return sorted[Math.floor((sorted.length-1)*p)]}

function masterPoints(m,points){
    const c=Math.cos(m.yaw),s=Math.sin(m.yaw),out=[];
    for(const [x,y,z] of points){
        const u=c*(x-m.x)+s*(y-m.y),v=c*(y-m.y)-s*(x-m.x);
        if(Math.abs(u)<m.L/2+.3&&Math.abs(v)<m.D/2+.3)out.push([u,v,z]);
    }
    return out;
}
function drivePoints(m,rows){
    const c=Math.cos(m.yaw),s=Math.sin(m.yaw),out=[];
    for(const r of rows){
        const p=r.corrected;
        if(!p||!(p.score>=LIMITS.alignment)||Math.hypot(m.x-p.x,m.y-p.y)>LIMITS.range)continue;
        const a=Math.cos(p.yaw),b=Math.sin(p.yaw);
        for(let k=0;k<r.scan.length;k+=3){
            const z=r.scan[k+2];
            if(z<.04||z>m.seat)continue;
            const x=p.x+a*r.scan[k]-b*r.scan[k+1]-m.x,y=p.y+b*r.scan[k]+a*r.scan[k+1]-m.y;
            const u=c*x+s*y,v=c*y-s*x;
            if(Math.abs(u)<m.L/2+.3&&Math.abs(v)<m.D/2+.3)out.push([u,v,z]);
        }
    }
    return out;
}
function column(points,u,v,top){
    const n=Math.floor((top-.08)/.05),bins=new Array(Math.max(0,n)).fill(0);
    let core=0,ring=0;
    for(const [a,b,z] of points){
        if(z<.08||z>=.08+n*.05)continue;
        const d=Math.hypot(a-u,b-v);
        if(d<.06){core++;bins[Math.floor((z-.08)/.05)]++}
        else if(d>=.1&&d<.18)ring++;
    }
    const enough=Math.max(3,core/n*.15);
    return {coverage:n>0?bins.filter(x=>x>=enough).length/n:0,
            contrast:(core/.0036)/((ring+1)/.0224)};
}
function panel(points,m,side){
    const axis=side>>1,sign=side&1?1:-1,half=(axis?m.D:m.L)/2,length=axis?m.L:m.D;
    const near=[];
    for(const [u,v,z] of points){
        const n=sign*(axis?v:u)-half,t=axis?u:v;
        if(Math.abs(t)<length/2&&z>.08&&z<m.seat-.06&&n>-.2&&n<.12)near.push([n,t,z]);
    }
    if(!near.length)return {fill:0,share:0,offset:null};
    const bins=new Array(16).fill(0);
    for(const [n] of near)bins[Math.min(15,Math.floor((n+.2)/.02))]++;
    const offset=-.19+.02*bins.indexOf(Math.max(...bins));
    const on=near.filter(([n])=>Math.abs(n-offset)<.04);
    const cells=new Set(on.map(([,t,z])=>Math.floor(10*(t/length+.5))+10*Math.floor(6*(z-.08)/(m.seat-.14))));
    const t=on.map(p=>p[1]).sort((a,b)=>a-b),z=on.map(p=>p[2]).sort((a,b)=>a-b);
    return {fill:cells.size/60,share:on.length/near.length,offset,
            from:quantile(t,.03),to:quantile(t,.97),bottom:quantile(z,.02)};
}
// sets: landmark-frame points from the master first, then each drive.
function tableParts(m,candidates,sets){
    const legs=[],panels=[],evidence=[];
    for(const {u,v} of candidates){
        const seen=sets.map(p=>column(p,u,v,m.seat-.08));
        const kept=seen.every(e=>e.coverage>=LIMITS.legCoverage&&e.contrast>=LIMITS.legContrast);
        evidence.push({part:`leg ${u.toFixed(2)},${v.toFixed(2)}`,kept,
            detail:seen.map(e=>`${Math.round(100*e.coverage)}% x${e.contrast.toFixed(1)}`)});
        if(kept)legs.push([round(Math.max(.025-m.L/2,Math.min(m.L/2-.025,u))),
                           round(Math.max(.025-m.D/2,Math.min(m.D/2-.025,v)))]);
    }
    // Every side is a candidate. The detector's fill score includes clutter.
    for(let side=0;side<4;side++){
        const seen=sets.map(p=>panel(p,m,side));
        const offsets=seen.map(e=>e.offset).sort((a,b)=>a-b);
        const kept=seen.every(e=>e.offset!==null&&e.fill>=LIMITS.panelFill&&e.share>=LIMITS.panelShare)&&
            offsets.at(-1)-offsets[0]<=LIMITS.panelAgree&&
            offsets[offsets.length>>1]>=LIMITS.panelOffset[0]&&offsets[offsets.length>>1]<=LIMITS.panelOffset[1];
        evidence.push({part:'panel '+SIDES[side],kept,
            detail:seen.map(e=>e.offset===null?'no returns':
                `fill ${Math.round(100*e.fill)}% on-plane ${Math.round(100*e.share)}% at ${Math.round(100*e.offset)} cm`)});
        if(!kept)continue;
        const half=(side>>1?m.D:m.L)/2,sign=side&1?1:-1;
        panels.push({side:SIDES[side],at:round(sign*Math.min(half-.01,half+offsets[offsets.length>>1])),
            from:round(seen[0].from),to:round(seen[0].to),bottom:round(seen[0].bottom)});
    }
    return {parts:{legs,panels},evidence};
}
function chairParts(m,detected,points){
    const parts={},evidence=[],b=detected.back;
    if(b){
        const slab=points.filter(([u,v,z])=>Math.abs(u)<.35&&Math.abs(v-b.depth)<.09&&z>m.seat+.03&&z<b.top+.02);
        // The backrest starts at the first height where it is at least half its full width.
        const rows=new Map();
        for(const [u,,z] of slab){
            const k=Math.floor((z-m.seat)/.04);
            if(!rows.has(k))rows.set(k,new Set());
            rows.get(k).add(Math.floor(u/.04));
        }
        const widest=Math.max(0,...[...rows.values()].map(r=>r.size));
        const first=Math.min(...[...rows].filter(([,r])=>r.size>=widest/2).map(([k])=>k));
        const panel=slab.filter(p=>p[2]>=m.seat+first*.04);
        if(panel.length>=300){
            const sorted=(list,i)=>list.map(p=>p[i]).sort((x,y)=>x-y);
            const u=sorted(panel,0),bottom=m.seat+first*.04,third=(b.top-bottom)/3;
            const low=sorted(panel.filter(p=>p[2]<bottom+third),1),high=sorted(panel.filter(p=>p[2]>b.top-third),1);
            if(low.length&&high.length)parts.back={from:round(quantile(u,.03)),to:round(quantile(u,.97)),
                bottom:round(bottom),top:round(b.top),
                lower:round(quantile(low,.5)),upper:round(quantile(high,.5))};
        }
        evidence.push({part:'backrest',kept:!!parts.back,detail:[panel.length+' master returns']});
    }
    const base=detected.base;
    if(base?.spokes?.length>=3){
        parts.base={u:round(base.u),v:round(base.v),arms:base.spokes.map(a=>[round(a.angle),round(a.length)])};
        evidence.push({part:'rolling base',kept:true,detail:[base.spokes.length+' arms in the master']});
    }
    return {parts,evidence};
}
function measure(landmarks,furniture,master,drives){
    return landmarks.map(m=>{
        const detected=furniture.find(f=>f.id===m.source);
        if(!detected||detected.kind!==m.kind||
            ['x','y','yaw'].some(k=>!(Math.abs(detected[k]-m[k])<1e-6)))
            throw Error(m.source+' in furniture.json is not in the frame of its landmark');
        const points=masterPoints(m,master);
        return {id:m.id,source:m.source,...(m.kind==='table'?
            tableParts(m,detected.legs||[],[points,...drives.map(rows=>drivePoints(m,rows))]):
            chairParts(m,detected,points))};
    });
}
if(require.main===module){
    const args=process.argv.slice(2),at=args.indexOf('--out');
    const out=at<0?null:args.splice(at,2)[1];
    const [survey,dir,...files]=args;
    if(!survey||!dir||files.length!==2||!out?.endsWith('.survey.json')){
        console.error('Usage: node scripts/landmark_geometry.cjs <survey.json> <master-dir> <drive-a.ndjson> <drive-b.ndjson> --out <new.survey.json>');
        process.exit(2);
    }
    if([survey,...files].some(f=>path.resolve(f)===path.resolve(out)))throw Error('Refusing to overwrite an input');
    const data=JSON.parse(fs.readFileSync(survey,'utf8'));
    const {landmarks}=decode(JSON.stringify(data));
    if(!landmarks?.length)throw Error('Survey has no landmarks');
    const items=measure(landmarks,JSON.parse(fs.readFileSync(path.join(dir,'furniture.json'))),
        read(dir),files.map(f=>readDrive(f).rows));
    console.log('Table evidence is listed as master | drive A | drive B.');
    for(const e of items){
        console.log('\n'+e.source);
        for(const p of e.evidence)if(p.kept||p.part.startsWith('leg'))
            console.log(`  ${p.kept?'keep':'drop'}  ${p.part.padEnd(15)} ${p.detail.join(' | ')}`);
        if(!e.evidence.some(p=>p.kept))console.log('  no supported parts');
        data.landmarks.items.find(m=>m.id===e.id).parts=e.parts;
    }
    const text=JSON.stringify(data);
    decode(text);
    fs.writeFileSync(out,text);
    console.log('\nWrote '+out);
}
module.exports={measure,tableParts,chairParts,column,panel};
