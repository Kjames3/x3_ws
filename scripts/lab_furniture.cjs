// Full-resolution binary XYZ survey, metres. Keep separate height layers
// so a seat underneath a desk is still a connected surface.
const fs=require('node:fs'),path=require('node:path');
const key=(i,j)=>i*4096+j;
function read(dir){
    const file=fs.readFileSync(path.join(dir,'lab.ply'));
    const start=file.indexOf('end_header\n')+11;
    const meta=JSON.parse(fs.readFileSync(path.join(dir,'summary.json')));
    if(start<11||file.length-start!==12*meta.points)throw Error('Expected binary XYZ master');
    const points=[];
    for(let i=start;i<file.length;i+=12){
        const z=file.readFloatLE(i+8);
        if(z>=.04&&z<=1.25)points.push([file.readFloatLE(i),file.readFloatLE(i+4),z]);
    }
    return points;
}
const step=.06;
function surfaces(points,min=.33,max=.92){
    const bins=new Map();
    for(const p of points){
        if(p[2]<min||p[2]>max)continue;
        const k=key(Math.floor(p[0]/step),Math.floor(p[1]/step));
        if(!bins.has(k))bins.set(k,[]);
        bins.get(k).push(p);
    }
    const layers=new Map(),seeds=[];
    for(const [k,pts] of bins){
        pts.sort((a,b)=>a[2]-b[2]);
        for(let i=0;i<pts.length;){
            let j=i+1;
            while(j<pts.length&&pts[j][2]-pts[i][2]<.032)j++;
            if(j-i<6){i++;continue}
            const patch=pts.slice(i,j);
            const h=pts[(i+j)>>1][2];
            if(pts.filter(p=>Math.abs(p[2]-h)<.08).length>patch.length*(h<.56?3:2)){i++;continue}
            let xx=0,yy=0,xy=0;
            for(const [a,b] of patch)for(const [c,d] of patch){
                xx+=(a-c)**2;yy+=(b-d)**2;xy+=(a-c)*(b-d);
            }
            if(Math.sqrt(Math.max(0,xx*yy-xy*xy))/(2*patch.length**2)>.00012){
                const cell={k,pts:patch,z:pts[(i+j)>>1][2]};
                if(!layers.has(k))layers.set(k,[]);
                layers.get(k).push(cell);seeds.push(cell);
            }
            i=j;
        }
    }
    const groups=[];
    for(const seed of seeds.sort((a,b)=>b.pts.length-a.pts.length)){
        if(seed.used)continue;
        const group=[seed];seed.used=true;
        for(const cell of group)for(const d of [-4096,4096,-1,1]){
            for(const next of layers.get(cell.k+d)||[]){
                if(next.used||Math.abs(next.z-cell.z)>.032||Math.abs(next.z-seed.z)>.052)continue;
                next.used=true;group.push(next);
            }
        }
        if(group.length>=20)groups.push(group.flatMap(c=>c.pts));
    }
    return groups;
}
const {rectangle,bounds,local,backrest,supports,checkSeat,splitDesks,storageEvidence}=require('./lab_parts.cjs');
function reconstruct(points){
    const bins=new Map();
    for(const p of points){
        const k=key(Math.floor(p[0]*2),Math.floor(p[1]*2));
        if(!bins.has(k))bins.set(k,[]);
        bins.get(k).push(p);
    }
    const models=[];
    const patches=surfaces(points).flatMap(p=>p[0][2]>.58?splitDesks(p):[p]);
    // Fit desks before seats so only measured, overlapping tops are masked.
    for(const patch of patches.sort((a,b)=>Number(b[0][2]>.58)-Number(a[0][2]>.58)||b.length-a.length)){
        let rect=rectangle(patch);
        const h=patch.map(p=>p[2]).sort((a,b)=>a-b)[patch.length>>1];
        const chair=h>=.34&&h<=.53;
        if(!chair&&(h<.61||h>.84))continue;
        if(chair?(rect.L>.78||rect.D<.26||rect.L<.33):
            (rect.L<.62||rect.L>2.65||rect.D<.37||rect.D>1.42))continue;
        const kind=chair?'chair':'table';
        if(models.some(m=>m.kind===kind&&Math.hypot(rect.x-m.x,rect.y-m.y)<(chair ? .32 : .55)))continue;
        const near=[],radius=Math.hypot(rect.L,rect.D)/2+.25;
        for(let i=Math.floor((rect.x-radius)*2);i<=Math.floor((rect.x+radius)*2);i++)
            for(let j=Math.floor((rect.y-radius)*2);j<=Math.floor((rect.y+radius)*2);j++)
                for(const p of bins.get(key(i,j))||[])near.push(p);
        const overhead=chair?overlappingTop(models,rect,h,near):null;
        const visible=overhead?near.filter(p=>!onTop(overhead,p)):near;
        const back=chair?backrest(visible,rect,h):null;
        if(chair&&!back)continue;
        if(back){
            const initial=rect;
            rect=bounds(patch,back.yaw);
            back.depth+=local(rect,[initial.x,initial.y,h])[1];
        }
        const storage=storageEvidence(near,rect,h,overhead);
        // A continuous end panel can produce several narrow vertical strips.
        // Count it once, and do not draw those strips as individual legs.
        const legs=supports(near,rect,h).filter(({u,v})=>chair||
            !storage.fill.some((fill,i)=>fill>=.76&&
                Math.abs([u+rect.L/2,u-rect.L/2,v+rect.D/2,v-rect.D/2][i])<.10));
        const supportsSeen=legs.length+storage.panels;
        const evidence=back?checkSeat(visible,rect,h,back,legs,overhead):
            {issues:supportsSeen>5?['Possible joined surfaces']:supportsSeen<2?['Limited support evidence']:[]};
        if(storage.reason)evidence.issues.push(storage.reason);
        const id=kind[0].toUpperCase()+(1+models.filter(m=>m.kind===kind).length);
        models.push({...rect,id,kind,H:back?.top??h,seat:h,back,legs,samples:patch.length,
            under:overhead?.id,storage,...evidence});
    }
    return models;
}
function onTop(t,p){
    if(Math.abs(t.H-p[2])>.055)return false;
    const [u,v]=local(t,p);
    return Math.abs(u)<t.L/2+.045&&Math.abs(v)<t.D/2+.045;
}
function overlappingTop(models,r,h,near){
    return models.find(t=>{
        if(t.kind!=='table'||t.H-h<.18)return false;
        const [u,v]=local(t,[r.x,r.y,h]);
        if(Math.abs(u)>t.L/2+.14||Math.abs(v)>t.D/2+.14)return false;
        const cells=new Set();
        for(const p of near)if(Math.hypot(p[0]-r.x,p[1]-r.y)<.23&&onTop(t,p))
            cells.add(key(Math.floor(p[0]/.05),Math.floor(p[1]/.05)));
        return cells.size>=10;
    });
}
// Keep the measured patch separate from a reviewed object's physical extent.
// Bind reviews to a particular master and geometry, never to list order alone.
function applyReview(models,review,survey){
    const keys=new Set(),seen=new Set();
    if(review.survey!==survey)throw Error('Review belongs to another survey');
    const result=models.map(m=>({...m}));
    // A nearby object can be known without a measured footprint of its own.
    for(const item of review.nearby||[]){
        const parents=result.filter(m=>m.samples===item.samples&&m.kind==='table'&&
            Math.hypot(m.x-item.x,m.y-item.y,m.seat-item.z)<.005);
        if(parents.length!==1||item.kind!=='chair'||keys.has(item.key)||
            !/^[a-z][a-z0-9-]*$/.test(item.key))throw Error('Invalid nearby chair review');
        keys.add(item.key);
        (parents[0].nearby??=[]).push({key:item.key,kind:item.kind,location:'unresolved'});
    }
    for(const entry of review.entries){
        const {id,key,kind,status,note,x,y,z,samples,count}=entry;
        const matches=result.filter(m=>m.samples===samples&&Math.hypot(m.x-x,m.y-y,m.seat-z)<.005);
        if(matches.length!==1||keys.has(key)||seen.has(matches[0])||
            !/^[a-z][a-z0-9-]*$/.test(key)||typeof note!=='string'||
            !['chair','table','robot','storage','equipment'].includes(kind)||
            !['group','partial','fragment','exclude','verified'].includes(status)||
            (status==='group'&&(!Number.isInteger(count)||count<2)))
            throw Error('Stale or invalid furniture review for '+id);
        const m=matches[0];
        keys.add(key);seen.add(m);
        m.review={key,kind,status,note,count};
        m.detectedKind=m.kind;
        if(kind!==m.kind){
            m.observedPatch={level:m.seat,cloudHeight:m.H};
            m.kind=kind;
            m.back=m.base=null;m.centralSupport=false;m.legs=[];
            m.H=m.seat=null;
        }
    }
    return result;
}
function eligible(m){
    return ['chair','table'].includes(m.kind)&&Number.isFinite(m.H)&&
        (m.review?m.review.status==='verified':!m.issues.length);
}
// Search above the ordinary desk band only for user-identified fragments.
// An overhead patch can explain several fragments but creates just one fit.
function elevatedTables(points,models){
    const fragments=models.filter(m=>m.review?.status==='fragment'&&m.kind==='table');
    if(!fragments.length)return;
    for(const patch of surfaces(points,.94,1.24).sort((a,b)=>b.length-a.length)){
        if(patch.length<900)continue;
        const rect=rectangle(patch);
        if(rect.L<.8||rect.L>2.7||rect.D<.45||rect.D>1.5)continue;
        const parts=fragments.filter(m=>{
            const [u,v]=local(rect,[m.x,m.y,0]);
            return !m.parent&&Math.abs(u)<rect.L/2&&Math.abs(v)<rect.D/2;
        });
        if(!parts.length)continue;
        const h=patch.map(p=>p[2]).sort((a,b)=>a-b)[patch.length>>1];
        const nearby=points.filter(p=>Math.hypot(p[0]-rect.x,p[1]-rect.y)<Math.hypot(rect.L,rect.D)/2+.15);
        const storage=storageEvidence(nearby,rect,h),legs=supports(nearby,rect,h);
        const issues=[];
        if(storage.reason)issues.push(storage.reason);
        if(legs.length<2)issues.push('Limited tall support evidence');
        const id='T'+(1+models.filter(m=>/^T\d+$/.test(m.id)).length);
        for(const m of parts)m.parent=id;
        models.push({...rect,id,kind:'table',H:h,seat:h,legs,storage,issues,samples:patch.length,
            parts:parts.map(m=>m.id)});
    }
}
function benchmark(dir,models,drive,original){
    require('../src/web/survey-live.js');
    const {decode,furniture,projectFurniture}=global.X3LiveSurvey;
    global.RealityStructure=require('../src/web/reality-structure.js');
    const previous=furniture(decode(fs.readFileSync(path.join(dir,'surroundings.survey.json'),'utf8')).map);
    const frames=JSON.parse(fs.readFileSync(drive.replace(/\.ndjson$/,'-furniture.json'),'utf8'));
    const lines=fs.readFileSync(drive,'utf8').trim().split('\n');
    if(lines.length!==frames.length)throw Error('Tracker replay and capture lengths disagree');
    const counts={recordedReplay:{table:0,chair:0}};
    const sets={previous,all:original,screened:original.filter(m=>!m.issues.length),
        reviewed:models.filter(eligible)};
    for(const [i,frame] of frames.entries()){
        const pose=JSON.parse(lines[i]).corrected;
        if(frame.i!==i||!pose)throw Error('Missing frame or pose at '+i);
        for(const m of frame.matched)if(m.kind==='chair'||m.kind==='table')counts.recordedReplay[m.kind]++;
        for(const [name,set] of Object.entries(sets)){
            const count=counts[name]??={table:0,chair:0};
            for(const m of projectFurniture(set,pose,frame.live)){
                if(m.kind!=='chair'&&m.kind!=='table')continue;
                count[m.kind]++;
                if(name==='all'||name==='reviewed'){
                    const candidate=models.find(o=>o.id===m.id);
                    const field=name==='all'?'rawMatches':'matches';
                    candidate[field]=(candidate[field]||0)+1;
                }
            }
        }
    }
    return {frames:frames.length,counts};
}
module.exports={read,surfaces,reconstruct,overlappingTop,onTop,applyReview,eligible,elevatedTables};
if(require.main===module){
    const dir=process.argv[2],points=read(dir),original=reconstruct(points);
    const file=path.join(dir,'furniture-review.json');
    const survey=require('node:crypto').createHash('sha256').update(fs.readFileSync(path.join(dir,'lab.ply'))).digest('hex');
    const review=fs.existsSync(file)?JSON.parse(fs.readFileSync(file,'utf8')):{survey,entries:[]};
    const models=applyReview(original,review,survey);
    elevatedTables(points,models);
    const results=process.argv[3]?benchmark(dir,models,process.argv[3],original):null;
    if(results)console.log(results);
    const registry=require('./lab_landmarks.cjs').save(dir,models,survey,eligible,!!results);
    console.log(registry.items.length,'individual landmarks');
    const records=models.map(model=>{
        const xyz=[];
        for(const p of points){
            if(Math.abs(p[0]-model.x)+Math.abs(p[1]-model.y)>model.L+model.D+.6)continue;
            const [u,v,z]=local(model,p);
            if(Math.abs(u)<=model.L/2+.12&&Math.abs(v)<=model.D/2+.12&&z<(model.H??1.25)+.18)
                xyz.push(Math.round(u*1000),Math.round(v*1000),Math.round(z*1000));
        }
        return {model,eligible:eligible(model),landmark:registry.items.find(o=>o.source===model.id),
            cloud:Buffer.from(new Int16Array(xyz).buffer).toString('base64')};
    });
    fs.writeFileSync(path.join(dir,'furniture.json'),JSON.stringify(models,null,2));
    const outline=new Set();
    for(const [x,y,z] of points)if(z>.18)outline.add(key(Math.round(x/.06),Math.round(y/.06)));
    const plan=[...outline].map(k=>[Math.round(k/4096),k-Math.round(k/4096)*4096]);
    fs.writeFileSync(path.join(dir,'furniture.html'),fs.readFileSync(path.join(__dirname,'lab_furniture.html'),'utf8')
        .replace('/* DATA */',()=>JSON.stringify({records,results,plan}).replaceAll('<','\\u003c')));
    console.log(models.length,'candidates');
}
