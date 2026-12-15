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
    const columns=new Map(), shelves=new Map(), boxes=[];
    function add(groups,key,i){
        if(!groups.has(key))groups.set(key,[]);
        groups.get(key).push(i);
    }
    for(let i=0;i<map.length;i+=3){
        const x=map[i],y=map[i+1],z=map[i+2];
        const nx=Math.abs(normal[i]),ny=Math.abs(normal[i+1]),nz=Math.abs(normal[i+2]);
        if(!(nx+ny+nz))continue;
        kind[i/3]=1;
        if(Math.max(nx,ny)>121){
            const swap=ny>nx;
            add(columns,[+swap,Math.round((swap?y:x)/100),Math.floor((swap?x:y)/160)].join(','),i);
        }
        if(nz>122 && z>360 && z<1150)
            add(shelves,[Math.floor(x/100),Math.floor(y/100),Math.round(z/50)].join(','),i);
    }
    const strips=new Map();
    for(const [key,ids] of columns){
        const levels=new Set(ids.map(i=>Math.floor(map[i+2]/200)));
        if(levels.size<7 || Math.max(...levels)<8)continue;
        const [swap,,along]=key.split(',').map(Number);
        const axis=ids.reduce((s,i)=>s+map[i+swap],0)/ids.length;
        for(const level of levels){
            add(strips,swap+','+level,{along,axis});
        }
        for(const i of ids)kind[i/3]=2;
    }
    // Merge runs within each height band. Fit the wall slope in map XY.
    for(const [key,row] of strips){
        const [swap,level]=key.split(',').map(Number);
        row.sort((a,b)=>a.along-b.along);
        for(let i=0;i<row.length;){
            let j=i+1;
            while(j<row.length && row[j].along===row[j-1].along+1 &&
                Math.abs(row[j].axis-row[j-1].axis)<55)j++;
            const length=j-i,mid=(row[i].along+length/2)*160;
            let axis=0,num=0,den=0;
            for(let k=i;k<j;k++){
                const dx=(row[k].along+.5)*160-mid;
                axis+=row[k].axis;num+=row[k].axis*dx;den+=dx*dx;
            }
            axis/=length;
            const angle=Math.atan(num/(den||1)), span=length*160/Math.cos(angle)+1;
            const z=level*200+100;
            boxes.push(swap?[mid,axis,z,span,12,200,2,angle]:[axis,mid,z,12,span,200,2,-angle]);
            i=j;
        }
    }
    let patches=0;
    for(const [key,ids] of shelves){
        if(ids.length<2)continue;
        const queue=[key],group=[];
        shelves.delete(key);
        while(queue.length){
            const k=queue.pop(),[x,y,z]=k.split(',').map(Number);
            group.push([x,y,k===key?ids:shelves.get(k)]);
            if(k!==key)shelves.delete(k);
            for(const [a,b] of [[x+1,y],[x-1,y],[x,y+1],[x,y-1]]){
                const next=[a,b,z].join(',');
                if(shelves.get(next)?.length>=2 && !queue.includes(next))queue.push(next);
            }
        }
        if(group.length<10)continue;
        patches++;
        const all=group.flatMap(g=>g[2]);
        const h=all.reduce((s,i)=>s+map[i+2],0)/all.length;
        for(const [x,y,indices] of group){
            boxes.push([x*100+50,y*100+50,h-16,101,101,32,3]);
            for(const i of indices)kind[i/3]=3;
        }
    }
    for(const [k,n] of floor)if(n>=5){
        const [x,y]=k.split(',').map(Number);
        boxes.push([x*150+75,y*150+75,-5,151,151,12,4]);
    }
    return {normal:Buffer.from(normal.buffer).toString('base64'),kind:Buffer.from(kind).toString('base64'),boxes,patches};
}
// A discrepancy is a repeated return away from the measured map. It may
// also be caused by alignment or occlusion, so it is never a motion label.
function differences(map,frames,scans){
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
