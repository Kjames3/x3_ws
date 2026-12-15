// Geometric evidence for furniture. Local +Y points towards a chair back.
function quantile(a,p){
    a.sort((x,y)=>x-y);
    return a[Math.floor((a.length-1)*p)];
}
function bounds(pts,yaw){
    const c=Math.cos(yaw),s=Math.sin(yaw);
    const u=[],v=[];
    for(const [x,y] of pts){u.push(c*x+s*y);v.push(c*y-s*x)}
    const a=quantile(u,.015),b=quantile(u,.985),d=quantile(v,.015),e=quantile(v,.985);
    return {x:(c*(a+b)-s*(d+e))/2,y:(s*(a+b)+c*(d+e))/2,L:b-a+.02,D:e-d+.02,yaw};
}
function rectangle(pts){
    let best;
    const sample=pts.filter((_,i)=>i%Math.ceil(pts.length/750)===0);
    for(let i=0;i<45;i++){
        const r=bounds(sample,i*Math.PI/90);
        if(!best||r.L*r.D<best.L*best.D)best=r;
    }
    return bounds(pts,best.yaw+(best.L<best.D?Math.PI/2:0));
}
function local(r,[x,y,z]){
    const c=Math.cos(r.yaw),s=Math.sin(r.yaw);
    return [(x-r.x)*c+(y-r.y)*s,(y-r.y)*c-(x-r.x)*s,z];
}
// Split only on a measured seam or a persistent change in occupied width.
// A row of supports under a continuous surface is not evidence of a seam.
function splitDesks(points){
    const r=rectangle(points);
    if(r.L<1.22||r.L>5||r.D<.46)return [points];
    const coords=points.map(p=>local(r,p));
    let best;
    for(const axis of [0,1]){
        const length=axis?r.D:r.L,width=axis?r.L:r.D;
        const n=Math.ceil(length/.04),rows=Array.from({length:n},()=>new Set());
        for(const p of coords){
            const i=Math.floor((p[axis]+length/2)/.04);
            rows[i]?.add(Math.round(p[1-axis]/.06));
        }
        const fill=rows.map(row=>row.size*.06/width);
        const avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
        for(let i=11;i<n-11;i++){
            const a=avg(fill.slice(i-9,i-1)),b=avg(fill.slice(i+2,i+10));
            const seam=Math.min(a,b)>.6&&fill[i]<.16;
            const corner=width>1.22&&Math.max(a,b)>.8&&Math.min(a,b)>.21&&Math.min(a,b)<.54;
            if(!seam&&!corner)continue;
            const score=seam?2-fill[i]:Math.abs(a-b)+.2*Math.abs(fill[i-1]-fill[i]);
            if(best&&score<=best.score)continue;
            const cut=(i+(seam ? .5 : 0))*.04-length/2;
            const halves=[[],[]];
            points.forEach((p,j)=>halves[Number(coords[j][axis]>=cut)].push(p));
            if(halves.some(g=>g.length<250))continue;
            const parts=halves.map(rectangle);
            if(parts.some(g=>g.L<.62||g.D<.37||g.D>1.42))continue;
            if(!seam&&parts.reduce((sum,g)=>sum+g.L*g.D,0)>.83*r.L*r.D)continue;
            best={halves,score};
        }
    }
    return best?.halves||[points];
}
function backrest(near,r,h){
    const high=near.filter(([x,y,z])=>z>h+.13&&z<h+.78&&Math.hypot(x-r.x,y-r.y)<.52);
    let best;
    for(let i=0;i<72;i++){
        const yaw=i*Math.PI/36,c=Math.cos(yaw),s=Math.sin(yaw);
        // Search for a broad upright strip at the seat edge. Count distinct
        // cells so that one dense shelf or a single post cannot win.
        const bands=Array.from({length:6},()=>new Set());
        for(const [x,y,z] of high){
            const u=(x-r.x)*c+(y-r.y)*s,v=(y-r.y)*c-(x-r.x)*s;
            if(Math.abs(u)>.26)continue;
            const j=Math.floor((v-.135)/.05);
            if(j>=0&&j<6)bands[j].add(Math.floor((z-h)/.05)*32+Math.round(u/.05));
        }
        for(let j=0;j<5;j++){
            const cells=new Set([...bands[j],...bands[j+1]]);
            if(cells.size<24)continue;
            const heights=new Map(),widths=new Set();
            for(const k of cells){
                const z=Math.round(k/32);
                heights.set(z,(heights.get(z)||0)+1);
                widths.add(k-z*32);
            }
            const levels=[...heights.keys()].filter(z=>heights.get(z)>=4);
            if(levels.length<5||widths.size<6||Math.max(...levels)<7)continue;
            const depth=.185+j*.05;
            const score=cells.size*(1-Math.abs(depth-r.D/2)*1.5);
            if(best&&best.score>=score)continue;
            best={yaw,depth,score,rows:levels.length,top:h+.05*(Math.max(...levels)+1),width:widths.size*.05};
        }
    }
    if(!best)return null;
    const edge=high.filter(([x,y,z])=>z<best.top&&
        Math.abs((y-r.y)*Math.cos(best.yaw)-(x-r.x)*Math.sin(best.yaw)-best.depth)<.065);
    const lateral=edge.map(([x,y])=>(x-r.x)*Math.cos(best.yaw)+(y-r.y)*Math.sin(best.yaw));
    const inside=lateral.filter(x=>Math.abs(x)<.28);
    if(!inside.length)return null;
    best.extension=(lateral.length-inside.length)/inside.length;
    best.width=quantile(inside,.98)-quantile(inside,.02)+.02;
    return best;
}
function supports(near,r,h){
    // Require a narrow column across most of the clear space below the top.
    const bins=new Map(),levels=Math.floor((h-.16)/.05);
    for(const p of near){
        const [u,v,z]=local(r,p);
        if(z<.08||z>=.08+levels*.05||Math.abs(u)>r.L/2+.05||Math.abs(v)>r.D/2+.05)continue;
        const k=Math.round(u/.06)*128+Math.round(v/.06);
        if(!bins.has(k))bins.set(k,new Set());
        bins.get(k).add(Math.floor((z-.08)/.05));
    }
    const candidates=[];
    for(const [k,a] of bins){
        if(a.size<Math.ceil(levels*.72))continue;
        const i=Math.round(k/128),j=k-i*128;
        let surround=0;
        for(let x=-2;x<=2;x++)for(let y=-2;y<=2;y++)
            if(Math.max(Math.abs(x),Math.abs(y))===2&&(bins.get(k+x*128+y)?.size||0)>=levels*.5)surround++;
        if(surround>=3)continue;
        candidates.push({u:i*.06,v:j*.06,coverage:a.size/levels});
    }
    const legs=[];
    for(const p of candidates.sort((a,b)=>b.coverage-a.coverage)){
        if(!legs.some(q=>Math.hypot(p.u-q.u,p.v-q.v)<.16))legs.push(p);
    }
    return legs;
}
function checkSeat(near,r,h,back,legs){
    const issues=[],layers=new Set();
    let crowded=0,under=0;
    for(const p of near){
        const [u,v,z]=local(r,p);
        if(Math.abs(u)>.19||Math.abs(v)>.13)continue;
        if(z<h-.10){
            under++;
            if(Math.hypot(u,v)<.14)layers.add(Math.floor(z/.04));
        }
        if(z>h+.12&&z<h+.35)crowded++;
    }
    if(back.extension>.3)issues.push('Back extends beyond seat');
    if(back.rows<6||back.width<.24||r.L<.32||r.D>.62)issues.push('Partial seat or back');
    if(crowded>220)issues.push('Obstructed seat');
    if(under>1500)issues.push('Solid base');
    if(layers.size<5&&legs.length<3)issues.push('Base uncertain');
    return {issues,centralSupport:layers.size>=5&&under<=1500};
}
module.exports={rectangle,bounds,local,backrest,supports,checkSeat,splitDesks};
