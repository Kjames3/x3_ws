// Display-only scan registration. Runs in a dedicated worker.
(function(root){
    const key=(x,y,z)=>(x*2048+y)*2048+z;
    function sample(scan){
        const cells=new Map();
        for(let i=0;i<scan.length;i+=3){
            const x=scan[i],y=scan[i+1],z=scan[i+2];
            if(!(z>.18&&z<2&&x*x+y*y<100))continue;
            cells.set(key(Math.round(x*8),Math.round(y*8),Math.round(z*8)),[x,y,z]);
        }
        const points=[...cells.values()];
        return points.filter((_,i)=>i%Math.ceil(points.length/400)===0);
    }
    function index(map,search=true){
        const fine=new Set(),coarse=new Set(),seeds=new Map(),detail=new Set();
        for(let i=0;i<map.length;i+=3){
            const x=map[i]/1000,y=map[i+1]/1000,z=map[i+2]/1000;
            if(z<.09||z>2.15)continue;
            fine.add(key(Math.round(x*10),Math.round(y*10),Math.round(z*10)));
            detail.add(key(Math.round(x*20),Math.round(y*20),Math.round(z*20)));
            if(!search)continue;
            coarse.add(key(Math.round(x*4),Math.round(y*4),Math.round(z*4)));
            const a=Math.round(x*4),b=Math.round(y*4);
            // Sample possible sensor positions around observed surfaces.
            for(const u of [-4,0,4])for(const v of [-4,0,4])
                seeds.set((a+u)*2048+b+v,[a+u,b+v]);
        }
        const offsets=[0,1,-1,2048,-2048,4194304,-4194304];
        function score(rows,x,y,yaw){
            const c=Math.cos(yaw),s=Math.sin(yaw);
            let hits=0;
            for(const [a,b,h] of rows){
                const k=key(Math.round((x+a*c-b*s)*10),Math.round((y+a*s+b*c)*10),Math.round(h*10));
                for(const d of offsets)if(fine.has(k+d)){hits++;break}
            }
            return hits/rows.length;
        }
        function locate(scan){
            const rows=sample(scan);
            if(rows.length<80||seeds.size>18000)return null;
            const best=[];
            for(let i=0;i<72;i++){
                const yaw=i*Math.PI/36,c=4*Math.cos(yaw),s=4*Math.sin(yaw);
                const deltas=rows.filter((_,j)=>j%4===0).map(([a,b,h])=>key(Math.round(a*c-b*s),Math.round(a*s+b*c),Math.round(h*4)));
                const top=[];
                for(const [u,v] of seeds.values()){
                    let hits=0;
                    const k=key(u,v,0);
                    for(const d of deltas)if(coarse.has(k+d))hits++;
                    if(top.length<3||hits>top[2].hits){
                        top.push({x:u/4,y:v/4,yaw,hits});
                        top.sort((a,b)=>b.hits-a.hits);top.length=Math.min(3,top.length);
                    }
                }
                best.push(...top);
            }
            const refined=best.sort((a,b)=>b.hits-a.hits).slice(0,16).map(seed=>{
                let p={...seed,score:0};
                for(const step of [.10,.05,.025]){
                    const base=p;
                    for(const i of [-1,0,1])for(const j of [-1,0,1])for(const k of [-1,0,1]){
                        const x=base.x+i*step,y=base.y+j*step,yaw=base.yaw+k*step*.4;
                        const value=score(rows,x,y,yaw);
                        if(value>p.score)p={x,y,yaw,score:value};
                    }
                }
                return p;
            }).sort((a,b)=>b.score-a.score);
            const p=refined[0];
            if(!p||p.score<.65)return null;
            const rival=refined.find(q=>Math.hypot(q.x-p.x,q.y-p.y)>.4||Math.cos(q.yaw-p.yaw)<.98);
            if(rival&&p.score-rival.score<.1)return null;
            // Broad overlap saturates in dense rooms. Prefer exact 5 cm
            // matches locally, keeping the original overlap for validation.
            return refine(rows,p,[.06,.03,.015,.0075]);
        }
        function refine(rows,p,steps){
            let fit=p,bestDetail=-1,initial;
            for(const step of steps){
                const base=fit;
                for(const i of [0,-1,1])for(const j of [0,-1,1])for(const k of [0,-1,1]){
                    const x=base.x+i*step,y=base.y+j*step,yaw=base.yaw+k*step*.35;
                    const c=Math.cos(yaw),s=Math.sin(yaw);
                    let hits=0;
                    for(const [a,b,h] of rows){
                        const id=key(Math.round((x+a*c-b*s)*20),Math.round((y+a*s+b*c)*20),Math.round(h*20));
                        if(detail.has(id))hits+=2;
                        else for(const d of offsets)if(d&&detail.has(id+d)){hits++;break}
                    }
                    initial??=hits;
                    if(hits>bestDetail){bestDetail=hits;fit={x,y,yaw}}
                }
            }
            if(bestDetail-initial<rows.length*.035)return p;
            fit.score=score(rows,fit.x,fit.y,fit.yaw);
            return fit.score>=Math.max(.65,p.score-.02)?fit:p;
        }
        function track(rows,x,y,yaw){
            const p={x,y,yaw,score:rows.length>=80?score(rows,x,y,yaw):0};
            if(p.score<.55)return p;
            return refine(rows,p,[.03,.015]);
        }
        return {locate,score,track};
    }
    root.X3Match={index,sample};
    if(typeof WorkerGlobalScope!=='undefined'&&root instanceof WorkerGlobalScope){
        root.onmessage=({data})=>root.postMessage(index(data.map).locate(data.scan));
    }
})(globalThis);
