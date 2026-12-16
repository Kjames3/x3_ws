#!/usr/bin/env node
// Propose refined furniture fits from two recorded drives, each held out in turn.
//   node scripts/landmark_refine.cjs <survey.json> <drive-a.ndjson> <drive-b.ndjson> [--out report.json]
// Read-only: proposals are for review and are never written into the survey.
const fs=require('node:fs'),path=require('node:path');
const {analyseDrive,report,readDrive,LIMITS:CHANGE}=require('./landmark_changes.cjs');
const {decode}=globalThis.X3LiveSurvey;

const LIMITS={
    alignment:.9,   // stricter than change detection: these frames move geometry
    range:4,        // metres from the robot to the landmark centre
    cell:.04,       // occupancy grid
    cellFrames:3,   // distinct frames before a cell counts as surface
    slab:.05,       // half-thickness of the tabletop or seat band
    margin:.25,     // search window around the saved footprint
    cells:40,       // occupied cells needed to fit
    gain:.02,       // held-out IoU improvement required in both directions
    agreeXY:.06, agreeYaw:4*Math.PI/180,
    stableXY:.02, stableYaw:1.5*Math.PI/180, // allowed change under another grid
};
// Position and yaw only. Pose noise smears surfaces outward in both drives, so
// a free length or depth grows to its bound and still passes held-out scoring.
const SEARCH=[ // key, step, bound
    ['dx',.02,.12],['dy',.02,.12],['yaw',Math.PI/180,6*Math.PI/180],
];
function local(m,x,y){
    const c=Math.cos(m.yaw),s=Math.sin(m.yaw);
    return [c*(x-m.x)+s*(y-m.y),c*(y-m.y)-s*(x-m.x)];
}
function within(m,x,y,margin=0){
    const [u,v]=local(m,x,y);
    return Math.abs(u)<=m.L/2+margin&&Math.abs(v)<=m.D/2+margin;
}
// Per landmark: the grid cells in its window and which of them held a surface.
function occupancy(landmarks,targets,rows,g=LIMITS.cell,origin=0){
    const items=targets.map(m=>({m,hits:new Map()}));
    let last=-Infinity;
    for(const r of rows){
        const p=r.corrected,t=r.pose.stamp;
        if(!(t>last))continue;
        last=t;
        if(!p||!(p.score>=LIMITS.alignment))continue;
        const near=items.filter(i=>Math.hypot(i.m.x-p.x,i.m.y-p.y)<LIMITS.range);
        if(!near.length)continue;
        const c=Math.cos(p.yaw),s=Math.sin(p.yaw),seen=near.map(()=>new Set());
        for(let k=0;k<r.scan.length;k+=3){
            const x=p.x+c*r.scan[k]-s*r.scan[k+1],y=p.y+s*r.scan[k]+c*r.scan[k+1],z=r.scan[k+2];
            near.forEach((i,n)=>{
                if(Math.abs(z-i.m.seat)<=LIMITS.slab&&within(i.m,x,y,LIMITS.margin))
                    seen[n].add(Math.floor((x-origin)/g)+','+Math.floor((y-origin)/g));
            });
        }
        near.forEach((i,n)=>{for(const key of seen[n])i.hits.set(key,(i.hits.get(key)||0)+1)});
    }
    return new Map(items.map(({m,hits})=>{
        // Cells belonging to a neighbouring landmark must not pull this fit.
        const others=landmarks.filter(o=>o.id!==m.id&&Math.abs(o.seat-m.seat)<.15);
        const cells=[],reach=Math.hypot(m.L,m.D)/2+LIMITS.margin;
        for(let a=Math.floor((m.x-reach-origin)/g);a<=(m.x+reach-origin)/g;a++)
            for(let b=Math.floor((m.y-reach-origin)/g);b<=(m.y+reach-origin)/g;b++){
                const x=origin+(a+.5)*g,y=origin+(b+.5)*g;
                if(!within(m,x,y,LIMITS.margin))continue;
                if(!within(m,x,y)&&others.some(o=>within(o,x,y)))continue;
                cells.push([x,y,(hits.get(a+','+b)||0)>=LIMITS.cellFrames]);
            }
        return [m.id,cells];
    }));
}
function iou(m,cells){
    let both=0,either=0;
    for(const [x,y,hit] of cells){
        const inBox=within(m,x,y);
        if(hit&&inBox)both++;
        if(hit||inBox)either++;
    }
    return either?both/either:0;
}
const apply=(m,d)=>({...m,x:m.x+d.dx,y:m.y+d.dy,yaw:m.yaw+d.yaw});
// Bounded coordinate search from the saved fit. Ties keep the smaller change.
function fit(m,cells){
    const d={dx:0,dy:0,yaw:0};
    let best=iou(m,cells);
    for(let pass=0;pass<8;pass++){
        let improved=false;
        for(const [key,step,bound] of SEARCH){
            const start=d[key];
            let choice=start;
            for(let n=-Math.round(bound/step);n<=bound/step;n++){
                const score=iou(apply(m,{...d,[key]:n*step}),cells);
                if(score>best+1e-9){best=score;choice=n*step;improved=true}
            }
            d[key]=choice;
        }
        if(!improved)break;
    }
    return d;
}
function refine(landmarks,statuses,drives){
    const targets=landmarks.filter(m=>statuses.get(m.id)==='confirmed');
    const grids=drives.map(rows=>occupancy(landmarks,targets,rows));
    const pooled=drives.flat().map((r,i)=>({...r,pose:{...r.pose,stamp:i}}));
    const all=occupancy(landmarks,targets,pooled);
    // A real offset does not depend on where the grid lines fall or how fine they are.
    const regrids=[[LIMITS.cell,LIMITS.cell/2],[LIMITS.cell/2,0]]
        .map(([g,origin])=>occupancy(landmarks,targets,pooled,g,origin));
    return landmarks.map(m=>{
        const out={id:m.id,source:m.source,kind:m.kind};
        if(statuses.get(m.id)!=='confirmed')return {...out,decision:'excluded',reason:statuses.get(m.id)};
        const cells=grids.map(g=>g.get(m.id));
        if(cells.some(c=>c.filter(q=>q[2]).length<LIMITS.cells))
            return {...out,decision:'keep',reason:'too few surface cells'};
        const fits=cells.map(c=>fit(m,c));
        out.heldOut=fits.map((d,i)=>{
            const test=cells[1-i];
            return {trainedOn:i,before:+iou(m,test).toFixed(3),after:+iou(apply(m,d),test).toFixed(3)};
        });
        if(!out.heldOut.every(h=>h.after-h.before>=LIMITS.gain))
            return {...out,decision:'keep',reason:'no held-out improvement in both directions'};
        const [a,b]=fits;
        if(Math.hypot(a.dx-b.dx,a.dy-b.dy)>LIMITS.agreeXY||Math.abs(a.yaw-b.yaw)>LIMITS.agreeYaw)
            return {...out,decision:'keep',reason:'drives disagree on the correction'};
        const d=fit(m,all.get(m.id)),proposed=apply(m,d);
        if(SEARCH.some(([key,,bound])=>Math.abs(d[key])>bound-1e-9))
            return {...out,decision:'keep',reason:'correction reached the search limit'};
        if(regrids.some(grid=>{
            const e=fit(m,grid.get(m.id));
            return Math.abs(e.dx-d.dx)>LIMITS.stableXY+1e-9||Math.abs(e.dy-d.dy)>LIMITS.stableXY+1e-9||
                Math.abs(e.yaw-d.yaw)>LIMITS.stableYaw||
                ['dx','dy','yaw'].some(k=>e[k]*d[k]<-1e-12);
        }))return {...out,decision:'keep',reason:'correction changes with the grid'};
        if(!['dx','dy','yaw'].some(k=>Math.abs(d[k])>1e-9))return {...out,decision:'keep',reason:'pooled fit is unchanged'};
        const crowded=landmarks.find(o=>o.id!==m.id&&o.kind===m.kind&&
            within(o,proposed.x,proposed.y)&&!within(o,m.x,m.y));
        if(crowded)return {...out,decision:'keep',reason:'centre would enter '+crowded.source};
        return {...out,decision:'propose',change:d,
            fit:Object.fromEntries(['x','y','yaw'].map(k=>[k,proposed[k]]))};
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
    const pct=v=>(100*v).toFixed(1),cm=v=>Math.round(100*v);
    console.table(Object.fromEntries(items.map(e=>[e.source,{decision:e.decision,
        'A→B IoU %':e.heldOut?pct(e.heldOut[0].before)+' → '+pct(e.heldOut[0].after):'',
        'B→A IoU %':e.heldOut?pct(e.heldOut[1].before)+' → '+pct(e.heldOut[1].after):'',
        detail:e.reason??`dx ${cm(e.change.dx)} dy ${cm(e.change.dy)} cm, yaw ${Math.round(e.change.yaw*180/Math.PI)}°`}])));
    if(out){
        fs.writeFileSync(out,JSON.stringify({format:'x3-landmark-refinement-1',drives:drives.map(d=>d.name),
            limits:{...LIMITS,changeDetection:CHANGE},items},null,2)+'\n');
        console.log('Wrote '+out);
    }
}
module.exports={refine,fit,iou,occupancy};
