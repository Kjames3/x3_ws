// Units are mm. Greedy rectangles partition measured cells without filling holes.
function rectangles(cells, emit) {
    const occupied=new Set(cells.map(([x,y])=>x*65536+y));
    for(const [x,y] of cells.sort((a,b)=>a[1]-b[1] || a[0]-b[0])){
        const start=x*65536+y;
        if(!occupied.has(start))continue;
        let width=1,height=1;
        while(occupied.has(start+width*65536))width++;
        rows:while(true){
            for(let j=0;j<width;j++)if(!occupied.has(start+j*65536+height))break rows;
            height++;
        }
        for(let j=0;j<width;j++)for(let k=0;k<height;k++)occupied.delete(start+j*65536+k);
        emit(x+width/2,y+height/2,width,height);
    }
}

// A vertical plane is a line in XY. Refine the consensus using orthogonal
// distances so the same fit works at any room orientation.
function fitWalls(map,normal,kind,boxes){
    let ids=[],seed=77;
    for(let i=0;i<map.length;i+=3)
        if(Math.hypot(normal[i],normal[i+1])>119)ids.push(i);
    const pick=()=>ids[((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296*ids.length)|0];
    const planes=[];
    for(let pass=0;pass<48 && ids.length>=120;pass++){
        const probe=Array.from({length:Math.min(ids.length,1400)},pick);
        let best=0, nx=0,ny=0,r=0;
        for(let trial=0;trial<260;trial++){
            const i=pick(),j=pick();
            let a=map[i+1]-map[j+1],b=map[j]-map[i];
            const len=Math.hypot(a,b);
            if(len<400)continue;
            a/=len;b/=len;
            const d=a*map[i]+b*map[i+1];
            let score=0;
            for(const k of probe)if(Math.abs(a*map[k]+b*map[k+1]-d)<30 &&
                Math.abs(a*normal[k]+b*normal[k+1])>116)score++;
            if(score>best){best=score;nx=a;ny=b;r=d}
        }
        if(!best)break;
        const residual=i=>Math.abs(nx*map[i]+ny*map[i+1]-r);
        const aligned=i=>Math.abs(nx*normal[i]+ny*normal[i+1])>116;
        for(const limit of [35,26,22]){
            let x=0,y=0,xx=0,xy=0,yy=0,n=0;
            for(const i of ids)if(residual(i)<limit && aligned(i)){
                const a=map[i],b=map[i+1];
                x+=a;y+=b;xx+=a*a;xy+=a*b;yy+=b*b;n++;
            }
            if(n<40)break;
            const angle=.5*Math.atan2(2*(xy-x*y/n),xx-yy-(x*x-y*y)/n);
            nx=-Math.sin(angle);ny=Math.cos(angle);r=(nx*x+ny*y)/n;
        }
        const columns=new Map();
        ids=ids.filter(i=>{
            if(residual(i)>32 || !aligned(i))return true;
            const col=Math.floor((ny*map[i]-nx*map[i+1])/120);
            if(!columns.has(col))columns.set(col,new Map());
            const levels=columns.get(col),z=Math.floor(map[i+2]/150);
            if(!levels.has(z))levels.set(z,[]);
            levels.get(z).push(i);
            return false;
        });
        const tall=new Set();
        for(const [col,levels] of columns)
            if(levels.size>=8 && Math.max(...levels.keys())>=10)tall.add(col);
        const cells=[],errors=[];
        for(const [col,levels] of columns){
            if(!tall.has(col) || !(tall.has(col-1)||tall.has(col+1)))continue;
            for(const [level,points] of levels){
                if(points.length<2)continue;
                cells.push([col,level]);
                for(const i of points){kind[i/3]=2;errors.push(residual(i))}
            }
        }
        if(!cells.length)continue;
        // A noisy tangent can leave speckles on a fitted wall. Only suppress
        // residual surfels inside an already supported cell, never add cells.
        const support=new Set(cells.map(([u,z])=>u*100+z));
        for(let i=0;i<map.length;i+=3){
            if(kind[i/3]!==1 || residual(i)>48 || Math.abs(normal[i+2])>80)continue;
            const u=Math.floor((ny*map[i]-nx*map[i+1])/120);
            if(support.has(u*100+Math.floor(map[i+2]/150)))kind[i/3]=2;
        }
        const angle=Math.atan2(-nx,ny);
        rectangles(cells,(u,v,w,h)=>boxes.push([nx*r+ny*u*120,ny*r-nx*u*120,
            v*150,w*120,12,h*150,2,angle]));
        errors.sort((a,b)=>a-b);
        planes.push({angle,offset:r,samples:errors.length,p95mm:errors[Math.floor(errors.length*.95)]});
    }
    return planes;
}
module.exports={rectangles,fitWalls};
