// Fit a tangent plane from the strongest pair of covariance columns.
// Millimetre input, packed signed-byte normals in survey coordinates.
function normals(map) {
    const out=new Int8Array(map.length), bins=new Map();
    const key=(x,y,z)=>(x*2000+y)*2000+z;
    const cell=i=>key(Math.floor(map[i]/100),Math.floor(map[i+1]/100),Math.floor(map[i+2]/100));
    for(let i=0;i<map.length;i+=3){
        const k=cell(i);
        if(!bins.has(k))bins.set(k,[]);
        bins.get(k).push(i);
    }
    const offsets=[];
    for(let x=-1;x<=1;x++)for(let y=-1;y<=1;y++)for(let z=-1;z<=1;z++)offsets.push(key(x,y,z));
    for(let i=0;i<map.length;i+=3){
        let a=0,b=0,c=0,d=0,e=0,f=0,u=0,v=0,w=0,n=0;
        const k=cell(i);
        for(const delta of offsets){
            const bin=bins.get(k+delta);
            if(!bin)continue;
            for(const j of bin){
                const x=map[j]-map[i],y=map[j+1]-map[i+1],z=map[j+2]-map[i+2];
                if(x*x+y*y+z*z>10000)continue;
                n++;u+=x;v+=y;w+=z;
                a+=x*x;b+=x*y;c+=x*z;d+=y*y;e+=y*z;f+=z*z;
            }
        }
        if(n<5)continue;
        a-=u*u/n;b-=u*v/n;c-=u*w/n;d-=v*v/n;e-=v*w/n;f-=w*w/n;
        const A=d*f-e*e,B=a*f-c*c,C=a*d-b*b;
        const m=Math.max(A,B,C);
        if(m<1)continue;
        const [x,y,z]=m===A?[A,c*e-b*f,b*e-c*d]:m===B?[c*e-b*f,B,b*c-a*e]:[b*e-c*d,b*c-a*e,C];
        const scale=127/Math.hypot(x,y,z);
        out.set([Math.round(x*scale),Math.round(y*scale),Math.round(z*scale)],i);
    }
    return out;
}

// Build only supported patches. Do not span empty doorways or assume chair legs.
function surfaces(map,floor){
    const normal=normals(map),kind=new Uint8Array(map.length/3);
    const boxes=[];
    for(let i=0;i<normal.length;i+=3)
        if(normal[i] || normal[i+1] || normal[i+2])kind[i/3]=1;
    const {fitWalls,rectangles}=require('./lab_planes.cjs');
    const planes=fitWalls(map,normal,kind,boxes);
    // Fit horizontal patches in a grid aligned with the dominant wall.
    // Keep distinct heights separate even where their footprints overlap.
    const angle=planes[0]?.angle || 0, c=Math.cos(angle),s=Math.sin(angle);
    const bins=new Map();
    for(let i=0;i<map.length;i+=3){
        const z=map[i+2];
        if(Math.abs(normal[i+2])<=122 || z<=360 || z>=1150)continue;
        const x=Math.floor((map[i]*c+map[i+1]*s)/100);
        const y=Math.floor((map[i+1]*c-map[i]*s)/100);
        const level=Math.round(z/50),key=[x,y,level].join(',');
        if(!bins.has(key))bins.set(key,{x,y,level,ids:[],sum:0});
        const cell=bins.get(key);
        cell.ids.push(i);
        cell.sum+=z;
    }
    const furniture=[];
    const height=cell=>cell.sum/cell.ids.length;
    for(const [key,seed] of bins){
        if(seed.ids.length<2)continue;
        const queue=[seed],group=[];
        bins.delete(key);
        while(queue.length){
            const cell=queue.pop(),{x,y,level}=cell;
            group.push(cell);
            for(const [a,b] of [[x+1,y],[x-1,y],[x,y+1],[x,y-1]]){
                for(let z=level-1;z<=level+1;z++){
                    const next=[a,b,z].join(','),item=bins.get(next);
                    if(item?.ids.length>=2 && Math.abs(height(item)-height(seed))<32 &&
                       Math.abs(height(item)-height(cell))<24){
                        bins.delete(next);
                        queue.push(item);
                    }
                }
            }
        }
        if(group.length<10)continue;
        const ids=group.flatMap(g=>g.ids);
        const heights=ids.map(i=>map[i+2]).sort((a,b)=>a-b);
        const h=heights[Math.floor(heights.length/2)];
        if(heights[Math.floor(.9*ids.length)]-heights[Math.floor(.1*ids.length)]>42)continue;
        const cells=group.map(g=>[g.x,g.y]);
        furniture.push({heightMm:h,support:ids.length,areaM2:cells.length/100});
        rectangles(cells,(x,y,w,d)=>boxes.push([(x*c-y*s)*100,(x*s+y*c)*100,h-16,w*100,d*100,32,3,angle]));
        for(const i of ids)kind[i/3]=3;
    }
    const patches=furniture.length;
    const tiles=[];
    for(const [k,n] of floor)if(n>=5)tiles.push(k.split(',').map(Number));
    rectangles(tiles,(x,y,w,d)=>boxes.push([x*150,y*150,-5,w*150,d*150,12,4]));
    return {furniture,normal:Buffer.from(normal.buffer).toString('base64'),kind:Buffer.from(kind).toString('base64'),boxes,patches,planes};
}
// A discrepancy is a repeated return away from the measured map. It may
// also be caused by alignment or occlusion, so it is never a motion label.
function differences(map,frames,scans,referenceFloor=null){
    const index=new Map(), flags=[];
    const key=(x,y,z)=>(Math.floor(x/180)*1024+Math.floor(y/180))*128+Math.floor(z/180);
    for(let i=0;i<map.length;i+=3){
        const k=key(map[i],map[i+1],map[i+2]);
        if(!index.has(k))index.set(k,[]);
        index.get(k).push(i);
    }
    const offsets=[0];
    for(let a=-1;a<=1;a++)for(let b=-1;b<=1;b++)for(let c=-1;c<=1;c++)
        if(a||b||c)offsets.push((a*1024+b)*128+c);
    let previous=new Set(),last=-Infinity;
    frames.forEach(([t,x,y,yaw],i)=>{
        const co=Math.cos(yaw),si=Math.sin(yaw),current=new Map(),p=scans[i];
        const result=new Uint8Array(p.length/3);
        outer:for(let j=0;j<p.length;j+=3){
            if(p[j]**2+p[j+1]**2>5000**2 || p[j+2]<120)continue;
            const X=x*1000+p[j]*co-p[j+1]*si,Y=y*1000+p[j]*si+p[j+1]*co,Z=p[j+2];
            const k=key(X,Y,Z);
            for(const delta of offsets){
                const bin=index.get(k+delta);
                if(!bin)continue;
                for(const m of bin)if((map[m]-X)**2+(map[m+1]-Y)**2+(map[m+2]-Z)**2<=180**2)continue outer;
            }
            // Missing coverage is not evidence of change. For comparisons
            // require a measured baseline floor tile directly below the return.
            if(referenceFloor && !(referenceFloor.get([Math.floor(X/150),Math.floor(Y/150)].join(','))>=5))continue;
            if(!current.has(k))current.set(k,[]);
            current.get(k).push(j/3);
        }
        for(const [k,ids] of current)
            if(ids.length>=3 && t-last<.65 && previous.has(k))for(const j of ids)result[j]=1;
        previous=new Set(current.keys());last=t;flags.push(result);
    });
    return flags;
}
module.exports={surfaces,normals,differences};
