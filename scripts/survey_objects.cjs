// Offline comparison of aligned XYZ surveys in metres. The reference is immutable.
const fs=require('node:fs'),path=require('node:path');
function cloud(dir,fit){
    const b=fs.readFileSync(path.join(dir,'display/lab.ply'));
    const start=b.indexOf('end_header\n')+11;
    if(start<11 || (b.length-start)%12)throw Error('Expected binary XYZ');
    const a=new Float32Array((b.length-start)/4);
    const c=Math.cos(fit?.yaw_rad??0),s=Math.sin(fit?.yaw_rad??0);
    let n=0;
    for(let i=start;i<b.length;i+=12){
        const z=b.readFloatLE(i+8);
        if(z<.07 || z>2.15)continue;
        const x=b.readFloatLE(i),y=b.readFloatLE(i+4);
        a[n++]=c*x-s*y+(fit?.xy_m[0]??0);
        a[n++]=s*x+c*y+(fit?.xy_m[1]??0);
        a[n++]=z;
    }
    return a.subarray(0,n);
}
const key=(x,y,z)=>(x*8192+y)*8192+z;
const cell=(x,y,z,size)=>key(Math.floor(x/size),Math.floor(y/size),Math.floor(z/size));
function neighbours(radius){
    const offsets=[0];
    for(let x=-radius;x<=radius;x++)for(let y=-radius;y<=radius;y++)
        for(let z=-radius;z<=radius;z++)if(x||y||z)offsets.push(key(x,y,z));
    return offsets;
}
const adjacent=neighbours(1);
function differences(a,b,tolerance=.06){
    const bins=new Map(),out=[];
    for(let i=0;i<b.length;i+=3){
        const k=cell(b[i],b[i+1],b[i+2],tolerance);
        if(!bins.has(k))bins.set(k,[]);
        bins.get(k).push(i);
    }
    outer:for(let i=0;i<a.length;i+=3){
        const x=a[i],y=a[i+1],z=a[i+2],k=cell(x,y,z,tolerance);
        for(const delta of adjacent){
            const bin=bins.get(k+delta);
            if(!bin)continue;
            for(const j of bin)if((b[j]-x)**2+(b[j+1]-y)**2+(b[j+2]-z)**2<=tolerance**2)continue outer;
        }
        out.push([x,y,z]);
    }
    return out;
}
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
function range(a){
    a.sort((x,y)=>x-y);
    return [a[Math.floor(a.length*.01)],a[Math.floor(a.length*.99)]];
}
function describe(points){
    const center=[0,1,2].map(i=>mean(points.map(p=>p[i])));
    const bounds=[0,1,2].map(i=>range(points.map(p=>p[i])));
    const [x,y]=center;
    let xx=0,xy=0,yy=0;
    for(const [a,b] of points){xx+=(a-x)**2;xy+=(a-x)*(b-y);yy+=(b-y)**2}
    const yaw=.5*Math.atan2(2*xy,xx-yy),c=Math.cos(yaw),s=Math.sin(yaw);
    const axes=[range(points.map(([a,b])=>c*a+s*b)),range(points.map(([a,b])=>c*b-s*a)),bounds[2]];
    const size=axes.map(([lo,hi])=>hi-lo);
    const [u,v,h]=axes.map(mean);
    const origin=[u*c-v*s,u*s+v*c,h];
    const profile=Array(10).fill(0);
    for(const [,,z] of points)profile[Math.min(9,Math.floor(z/.15))]+=1/points.length;
    const shape=size[1]<.095 && size[2]>.32?'vertical sheet':
        size[0]>.65 && size[1]>.22 && profile.slice(0,3).reduce((a,b)=>a+b,0)>.65?'low body':
        size[0]>.37 && size[1]>.28 && size[2]>.52?'upright body':'partial surface';
    return {count:points.length,center,origin,bounds,size,yaw,shape,profile,points};
}
function cluster(points){
    const bins=new Map(),groups=[];
    for(const p of points){
        const k=cell(...p,.06);
        if(!bins.has(k))bins.set(k,[]);
        bins.get(k).push(p);
    }
    // Sparse singletons may attach to a body but cannot bridge two objects.
    const dense=new Set();
    for(const [k,bin] of bins)if(bin.length>=3)dense.add(k);
    for(const seed of dense){
        const queue=[seed],body=[];
        dense.delete(seed);
        while(queue.length){
            const k=queue.pop();
            for(const d of adjacent){
                const n=k+d;
                if(dense.delete(n))queue.push(n);
                const bin=bins.get(n);
                if(bin){body.push(...bin);bins.delete(n)}
            }
        }
        if(body.length>=100)groups.push(describe(body));
    }
    // A shiny panel can have separate top and bottom returns. Only join
    // near-coplanar fragments with a similar footprint and a short vertical gap.
    for(let i=0;i<groups.length;i++)for(let j=groups.length-1;j>i;j--){
        const a=groups[i],b=groups[j];
        if(Math.max(a.size[1],b.size[1])>.085 || Math.abs(Math.sin(a.yaw-b.yaw))>.15)continue;
        const gap=Math.max(a.bounds[2][0],b.bounds[2][0])-Math.min(a.bounds[2][1],b.bounds[2][1]);
        if(gap<0 || gap>.28 || Math.hypot(a.origin[0]-b.origin[0],a.origin[1]-b.origin[1])>.12)continue;
        const merged=describe(a.points.concat(b.points));
        if(merged.size[1]<.09){groups[i]=merged;groups.splice(j,1)}
    }
    return groups.sort((a,b)=>b.count-a.count);
}

// Symmetric surface overlap after a planar rigid transform. Height is
// absolute, which helps reject similar silhouettes at different elevations.
function score(a,b){
    const samples=g=>g.points.filter((_,i)=>i%Math.ceil(g.count/500)===0)
        .map(([x,y,z])=>[x-g.origin[0],y-g.origin[1],z]);
    const aa=samples(a),bb=samples(b);
    function index(rows){
        const bins=new Map();
        for(const p of rows){
            const k=cell(...p,.085);
            if(!bins.has(k))bins.set(k,[]);
            bins.get(k).push(p);
        }
        return bins;
    }
    const ia=index(aa),ib=index(bb);
    function overlap(rows,bins,c,s){
        let hits=0;
        outer:for(const [x,y,z] of rows){
            const u=x*c-y*s,v=x*s+y*c,k=cell(u,v,z,.085);
            for(const delta of adjacent){
                const bin=bins.get(k+delta);
                if(!bin)continue;
                for(const p of bin)if((p[0]-u)**2+(p[1]-v)**2+(p[2]-z)**2<.085**2){hits++;continue outer}
            }
        }
        return hits/rows.length;
    }
    let best=0;
    for(let i=0;i<36;i++){
        const angle=i*Math.PI/18,c=Math.cos(angle),s=Math.sin(angle);
        best=Math.max(best,Math.sqrt(overlap(aa,ib,c,s)*overlap(bb,ia,c,-s)));
    }
    const profile=a.profile.reduce((sum,v,i)=>sum+Math.min(v,b.profile[i]),0);
    return .75*best+.25*profile;
}
function match(before,after){
    const pairs=[];
    for(const a of before)for(const b of after){
        if(Math.min(a.count,b.count)<300 || Math.min(a.size[0],b.size[0])<.25)continue;
        if((a.size[1]<.095)!==(b.size[1]<.095))continue;
        const distance=Math.hypot(a.origin[0]-b.origin[0],a.origin[1]-b.origin[1]);
        if(distance<.25)continue;
        pairs.push({from:a.id,to:b.id,distance,score:score(a,b)});
    }
    pairs.sort((a,b)=>b.score-a.score);
    for(const p of pairs){
        const rival=pairs.find(q=>q!==p && (p.from===q.from || p.to===q.to));
        p.margin=p.score-(rival?.score??0);
        p.accepted=p.score>=.72 && p.margin>=.10;
    }
    return pairs;
}
// Grow a thin seed into the original survey, retaining connected measured
// returns only. Shared surfaces often explain apparent panel changes.
function planeContext(g,cloud,other=[]){
    const [x,y,z]=g.center,c=Math.cos(g.yaw),s=Math.sin(g.yaw);
    let zz=0,dz=0;
    for(const [u,v,w] of g.points){
        zz+=(w-z)**2;
        dz+=(w-z)*((v-y)*c-(u-x)*s);
    }
    const slope=dz/(zz||1);
    if(Math.abs(slope)>.22)return;
    const bins=new Map(),queue=[],seen=new Set();
    function locate(u,v,w){
        const t=(u-x)*c+(v-y)*s,d=(v-y)*c-(u-x)*s-slope*(w-z);
        if(Math.abs(d)>.035 || Math.abs(t)>2.5)return;
        return [Math.floor(t/.08)*1024+Math.floor(w/.08),t,d];
    }
    for(let i=0;i<cloud.length;i+=3){
        const p=locate(cloud[i],cloud[i+1],cloud[i+2]);
        if(!p)continue;
        if(!bins.has(p[0]))bins.set(p[0],[]);
        bins.get(p[0]).push([p[1],cloud[i+2],p[2]]);
    }
    function visit(k){
        if(!seen.has(k)&&bins.get(k)?.length>=3){seen.add(k);queue.push(k)}
    }
    for(const p of g.points)visit(locate(...p)?.[0]);
    const rows=[];
    while(queue.length){
        const k=queue.pop();
        rows.push(...bins.get(k));
        for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++)visit(k+i*1024+j);
    }
    if(rows.length<100)return;
    const [l,r]=range(rows.map(p=>p[0])),[b,t]=range(rows.map(p=>p[1]));
    const repeated=new Map();
    for(let i=0;i<other.length;i+=3){
        const k=locate(other[i],other[i+1],other[i+2])?.[0];
        if(seen.has(k))repeated.set(k,(repeated.get(k)||0)+1);
    }
    const profileCells=[...seen].map(k=>[Math.floor(k/1024),k&1023,repeated.get(k)>=3]);
    return {width:r-l,height:t-b,base:b,slope,rms:Math.sqrt(mean(rows.map(p=>p[2]**2))),
        count:rows.length,shared:profileCells.filter(p=>p[2]).length/seen.size,profileCells};
}
// Review only. Vote for horizontal offsets at each yaw using occupied cells
// at similar heights. A small visible fragment can fit multiple larger objects.
function partialFit(a,b){
    function sample(g){
        const cells=new Map();
        for(const [x,y,z] of g.points)
            cells.set(cell(x,y,z,.065),[x-g.origin[0],y-g.origin[1],z]);
        return [...cells.values()];
    }
    const old=sample(a),now=sample(b);
    let best={score:0,fromCoverage:0,toCoverage:0};
    for(let i=0;i<36;i++){
        const yaw=i*Math.PI/18,c=Math.cos(yaw),s=Math.sin(yaw);
        const rotated=old.map(([x,y,z])=>[x*c-y*s,x*s+y*c,z]);
        const votes=new Map();
        for(const [x,y,z] of rotated)for(const [u,v,w] of now){
            if(Math.abs(z-w)>.06)continue;
            const dx=Math.round((u-x)/.08),dy=Math.round((v-y)/.08),k=dx*1024+dy;
            const vote=votes.get(k)||{dx:dx*.08,dy:dy*.08,n:0};
            vote.n++;votes.set(k,vote);
        }
        for(const {dx,dy} of [...votes.values()].sort((p,q)=>q.n-p.n).slice(0,3)){
            const covered=new Set();
            let hits=0;
            for(const [x,y,z] of rotated){
                let hit=false;
                for(let j=0;j<now.length;j++){
                    const [u,v,w]=now[j];
                    if((x+dx-u)**2+(y+dy-v)**2+(z-w)**2<.085**2){hit=true;covered.add(j)}
                }
                if(hit)hits++;
            }
            const fromCoverage=hits/old.length,toCoverage=covered.size/now.length;
            const score=Math.sqrt(fromCoverage*toCoverage);
            if(score>best.score)best={score,fromCoverage,toCoverage,yaw,dx,dy};
        }
    }
    return best;
}
// Fit without a vertical prior. A mixed group may contain only a small
// planar patch, so always expose the inlier fraction alongside the tilt.
function dominantPlane(points){
    let seed=17,best=0,fit;
    const pick=()=>points[(seed=Math.imul(seed,1664525)+1013904223>>>0)%points.length];
    for(let i=0;i<256;i++){
        const p=pick(),a=pick().map((v,j)=>v-p[j]),b=pick().map((v,j)=>v-p[j]);
        const normal=a.map((_,j)=>a[(j+1)%3]*b[(j+2)%3]-a[(j+2)%3]*b[(j+1)%3]);
        const length=Math.hypot(...normal);
        if(length<.005)continue;
        const [x,y,z]=normal.map(v=>v/length);
        let count=0;
        for(const [u,v,w] of points)
            if(Math.abs(x*(u-p[0])+y*(v-p[1])+z*(w-p[2]))<=.02)count++;
        if(count>best){
            best=count;
            fit={fraction:count/points.length,tiltFromVertical:Math.asin(Math.min(1,Math.abs(z)))*180/Math.PI};
        }
    }
    return fit;
}
function annotate(groups,entries){
    const all=[...groups.before,...groups.after];
    for(const {label,observations,replaces} of entries){
        const found=observations.map(({id,count,origin})=>all.find(g=>g.id===id&&g.count===count&&
            Math.hypot(...g.origin.map((v,i)=>v-origin[i]))<.01));
        if(!found.length||found.some(g=>!g))throw Error('Stale survey annotation for '+label);
        for(const g of found){g.label=label;delete g.review}
        if(replaces){
            if(found.length!==1||!groups.after.includes(found[0])||
                !entries.some(e=>e.observations.length===2&&e.observations[0].id===replaces))
                throw Error('Invalid replacement for '+label);
            found[0].replaces=replaces;
        }
        if(found.length===2){
            const pair=groups.pairs.find(p=>p.from===found[0].id&&p.to===found[1].id);
            if(!pair)throw Error('Missing survey comparison for '+label);
            pair.confirmed=true;
        }
    }
}
function compare(reference,query,fit){
    const a=cloud(reference,fit),b=cloud(query);
    const before=cluster(differences(a,b)),after=cluster(differences(b,a));
    for(const [groups,source] of [[before,a],[after,b]])
        for(const g of groups)if(g.shape==='vertical sheet')g.plane=planeContext(g,source,source===a?b:a);
    for(const [prefix,groups] of [['A',before],['B',after]])
        groups.forEach((g,i)=>g.id=prefix+(i+1));
    const pairs=match(before,after);
    const used=new Set(pairs.filter(p=>p.accepted).flatMap(p=>[p.from,p.to]));
    for(const g of after)if(g.shape==='low body'&&!used.has(g.id)){
        g.review=before.filter(h=>!used.has(h.id)&&h.size[1]>.1&&h.bounds[2][0]<g.bounds[2][1])
            .map(h=>({from:h.id,...partialFit(h,g)}))
            .filter(p=>p.score>0)
            .sort((p,q)=>q.score-p.score);
    }
    for(const g of after)if(g.review)g.patch=dominantPlane(g.points);
    return {before,after,pairs};
}

// Sample rays only where this pass could contradict an old surface. The
// endpoint must extend past that surface. Missing returns provide no votes.
function evidence(groups,frames,chunks,mount){
    const bins=new Map(),size=.075;
    for(const g of groups.before.concat(groups.after)){
        g.cells=new Set();g.votes=new Map();g.frames=0;g.bestHits=0;
        delete g.time;
        for(const p of g.points){
            const k=cell(...p,size);
            g.cells.add(k);
            if(!bins.has(k))bins.set(k,[]);
            const owners=bins.get(k);
            if(!owners.includes(g))owners.push(g);
        }
    }
    frames.forEach(([time,x,y,yaw],frame)=>{
        const c=Math.cos(yaw),s=Math.sin(yaw);
        const ox=x+c*mount[0]-s*mount[1],oy=y+s*mount[0]+c*mount[1],oz=mount[2];
        const b=chunks[frame],scan=new Int16Array(b.buffer,b.byteOffset,b.byteLength/2);
        const hits=new Map();
        function vote(k,side){
            const owners=bins.get(k);
            if(!owners)return;
            for(const g of owners)if(g.id[0]===side){
                if(!hits.has(g))hits.set(g,new Set());
                hits.get(g).add(k);
            }
        }
        for(let j=0;j<scan.length;j+=3){
            const u=x+(c*scan[j]-s*scan[j+1])*.001,v=y+(s*scan[j]+c*scan[j+1])*.001,w=scan[j+2]*.001;
            vote(cell(u,v,w,size),'B');
            const dx=u-ox,dy=v-oy,dz=w-oz,dist=Math.hypot(dx,dy,dz);
            for(let r=.25;r<Math.min(dist-.18,5);r+=.055){
                const f=r/dist;
                vote(cell(ox+f*dx,oy+f*dy,oz+f*dz,size),'A');
            }
        }
        for(const [g,keys] of hits)if(keys.size>=3){
            g.frames++;
            for(const k of keys)g.votes.set(k,(g.votes.get(k)||0)+1);
            if(keys.size>(g.bestHits||0)){g.bestHits=keys.size;g.time=time}
        }
    });
    for(const g of groups.before.concat(groups.after)){
        g.support=[...g.votes.values()].filter(n=>n>=3).length/g.cells.size;
        delete g.cells;
    }
    return groups;
}
// Derive a display copy only. Partial matches and wall-like surfaces stay intact.
function displayCopy(groups,map){
    const remove=new Map(),exact=new Map(),add=[],links=[],removedBy={},addedBy={};
    const confirmed=groups.pairs.filter(p=>p.confirmed);
    for(const pair of groups.pairs){
        if(!pair.confirmed && (!pair.accepted ||
            confirmed.some(p=>p.from===pair.from||p.to===pair.to)))continue;
        const a=groups.before.find(g=>g.id===pair.from),b=groups.after.find(g=>g.id===pair.to);
        if(a.support<.6 || b.support<.6 || a.size[1]<.12 || b.size[1]<.12 ||
            a.frames<10 || b.frames<10)continue;
        // A replacement can block rays to the last few old samples. Only
        // retire exact reference samples when both identities are known.
        const retire=pair.confirmed && a.support>=.9 && groups.after.some(g=>
            g.replaces===a.id && g.frames>=10 && g.support>=.6);
        for(const p of a.points){
            if(retire)exact.set(p.map(v=>Math.round(v*1000)).join(),a.id);
            const k=cell(...p,.075);
            if(!(a.votes.get(k)>=3))continue;
            if(!remove.has(k))remove.set(k,[]);
            remove.get(k).push({xyz:p.map(v=>v*1000),id:a.id});
        }
        add.push(b);
        links.push([a.id,b.id]);
    }
    // Restore measured replacement surfaces first, even inside cleared cells.
    const replacements=groups.after.filter(g=>g.replaces&&g.frames>=10&&g.support>=.6&&
        links.some(([from])=>from===g.replaces));
    const result=[],seen=new Set();
    for(let i=0;i<map.length;i+=3){
        const x=map[i],y=map[i+1],z=map[i+2];
        const nearby=remove.get(cell(x,y,z,75));
        const old=nearby?.find(({xyz:[u,v,w]})=>(x-u)**2+(y-v)**2+(z-w)**2<=45**2);
        const id=old?.id||(exact.size&&exact.get([x,y,z].join()));
        if(id){removedBy[id]=(removedBy[id]||0)+1;continue}
        seen.add(cell(x,y,z,45));
        result.push(x,y,z);
    }
    const removed=(map.length-result.length)/3;
    for(const g of [...replacements,...add]){
        addedBy[g.id]=0;
        for(const p of g.points){
            if(!(g.votes.get(cell(...p,.075))>=3))continue;
            const xyz=p.map(v=>Math.round(v*1000)),k=cell(...xyz,45);
            if(seen.has(k))continue;
            seen.add(k);result.push(...xyz);addedBy[g.id]++;
        }
    }
    return {map:result,links,removed,added:(result.length-map.length)/3+removed,removedBy,addedBy};
}

function inspector(dir,groups,map,summary){
    const pack=values=>Buffer.from(new Int16Array(values).buffer).toString('base64');
    const outline=[];
    for(let i=0;i<map.length;i+=3)if(map[i+2]>.1*1000 && map[i+2]<1900)
        outline.push(map[i],map[i+1]);
    const serialize=g=>({...g,votes:undefined,points:pack(g.points.flatMap(p=>p.map(v=>Math.round(v*1000))))});
    const data={outline:pack(outline),summary,groups:[...groups.before,...groups.after].map(serialize),pairs:groups.pairs};
    fs.writeFileSync(path.join(dir,'objects.html'),fs.readFileSync(path.join(__dirname,'survey_objects.html'),'utf8')
        .replace('/* DATA */',()=>JSON.stringify(data)));
}
module.exports={compare,cluster,differences,describe,match,evidence,displayCopy,inspector,planeContext,partialFit,annotate,dominantPlane};
