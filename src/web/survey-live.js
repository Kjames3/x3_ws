// Optional local survey. Never write into the live sensor or navigation state.
(function(root){
    function decode(text){
        const data=JSON.parse(text);
        if(data.format!=='x3-survey-1'||!Array.isArray(data.objects))throw Error('Invalid survey');
        function points(s){
            const bytes=atob(s);
            if(!bytes.length||bytes.length%6||bytes.length>6000000)throw Error('Invalid points');
            return new Int16Array(Uint8Array.from(bytes,c=>c.charCodeAt(0)).buffer);
        }
        for(const g of data.objects)if(![g.origin,g.size].every(a=>Array.isArray(a)&&a.length===3&&a.every(Number.isFinite))||
            !Number.isFinite(g.yaw)||typeof g.id!=='string'||typeof g.shape!=='string')throw Error('Invalid group');
        function surfaces(source,map){
            if(!source)return null; // Earlier point-only exports remain usable.
            const {boxes,kind}=source;
            if(!map||!Array.isArray(boxes)||boxes.length>50000||
                !boxes.every(b=>Array.isArray(b)&&b.length===8&&b.every(Number.isFinite)&&
                    b.slice(0,3).every(v=>Math.abs(v)<=35000)&&
                    b.slice(3,6).every(v=>v>0&&v<=65536)&&[2,3].includes(b[6])))
                throw Error('Invalid survey boxes');
            const roles=Uint8Array.from(atob(kind),c=>c.charCodeAt(0));
            if(roles.length!==map.length/3||roles.some(v=>v>3))throw Error('Invalid survey roles');
            return boxes.length?{boxes,roles}:null;
        }
        const map=points(data.reference),updated=data.updated?points(data.updated):null;
        return {map,updated,objects:data.objects,fitted:surfaces(data.fitted,map),
            updatedFitted:surfaces(data.updatedFitted,updated)};
    }
    function follow(anchor,pose){
        const yaw=anchor.fit.yaw-anchor.odom.yaw,c=Math.cos(yaw),s=Math.sin(yaw);
        const dx=pose.x-anchor.odom.x,dy=pose.y-anchor.odom.y;
        return [anchor.fit.x+c*dx-s*dy,anchor.fit.y+s*dx+c*dy,yaw+pose.yaw];
    }
    function furniture(map){
        const cells=[];
        for(let i=0;i<map.length;i+=3)if(map[i+2]>=90&&map[i+2]<=1450)
            cells.push({x:map[i]/1000,y:map[i+1]/1000,z:map[i+2]/1000});
        return root.RealityStructure.furnitureSurfaces(cells,[]).map((m,i)=>({...m,id:'survey-'+i}));
    }
    // Associate one live track per survey fit without changing stored landmarks.
    function projectFurniture(models,pose,objects){
        const c=Math.cos(pose.yaw),s=Math.sin(pose.yaw);
        const result=objects.filter(o=>o.kind!=='table'&&o.kind!=='chair');
        const used=new Set(),candidates=[];
        for(const m of models){
            const dx=m.x-pose.x,dy=m.y-pose.y;
            const x=c*dx+s*dy,y=c*dy-s*dx;
            for(const o of objects){
                if(o.kind!==m.kind||Math.abs((o.seat??o.H)-(m.seat??m.H))>.16)continue;
                const distance=Math.hypot(o.x-x,o.y-y);
                if(distance>(m.kind==='chair' ? .32 : .52))continue;
                candidates.push({m,o,distance,x,y});
            }
        }
        for(const {m,o,x,y} of candidates.sort((a,b)=>a.distance-b.distance)){
            if(used.has(m)||used.has(o))continue;
            used.add(m);used.add(o);
            result.push({...m,x,y,yaw:m.yaw-pose.yaw});
        }
        return result;
    }
    function attach(T,scene,fade){
        const el=id=>document.getElementById('survey-'+id);
        if(!el('file'))return;
        const status=message=>{if(el('status').textContent!==message)el('status').textContent=message};
        let data,worker,anchor,last,matcher,generation=0,waiting=false,lastSync=-Infinity;
        const group=new T.Group();
        scene.add(group);
        const dots=new T.Points(new T.BufferGeometry(),new T.PointsMaterial({
            color:0x459fc4,size:.044,transparent:true,depthWrite:false
        }));
        const marker=new T.LineSegments(new T.EdgesGeometry(new T.BoxGeometry()),new T.LineBasicMaterial({color:0xf49439}));
        group.add(dots,marker);
        let panels,remaining=0,models,placement;
        function clearPanels(){
            if(!panels)return;
            group.remove(panels);
            panels.dispose?.();panels.geometry.dispose();panels.material.dispose();
            panels=null;
        }
        function buildPanels(boxes){
            const mat=new T.MeshLambertMaterial({transparent:true,depthWrite:false});
            fade?.(mat);
            panels=new T.InstancedMesh(new T.BoxGeometry(),mat,boxes.length);
            panels.frustumCulled=false;
            panels.renderOrder=-3;
            const matrix=new T.Matrix4(),scale=new T.Vector3();
            const wall=new T.Color(0x65b3db),furniture=new T.Color(0xf4b469);
            boxes.forEach(([x,y,z,w,d,h,role,yaw],i)=>{
                matrix.makeRotationY(yaw).scale(scale.set(d/1000,h/1000,w/1000))
                    .setPosition(-y/1000,z/1000,-x/1000);
                panels.setMatrixAt(i,matrix);
                panels.setColorAt(i,role===2?wall:furniture);
            });
            panels.visible=false;
            group.add(panels);
        }
        function reset(msg){
            worker?.terminate();worker=null;anchor=last=null;waiting=false;
            group.visible=false;placement=null;status(msg);
        }
        function unload(){
            clearPanels();
            generation++;reset('Open a local .survey.json file. Display only.');
            data=matcher=models=null;el('tools').hidden=true;el('focus').replaceChildren();
            dots.geometry.dispose();dots.geometry=new T.BufferGeometry();
        }
        function draw(){
            const edited=el('edits').checked&&data.updated;
            const a=edited||data.map,xyz=new Float32Array(a.length);
            const fit=edited?data.updatedFitted:data.fitted;
            clearPanels();
            el('fitted').disabled=!fit;
            if(fit)buildPanels(fit.boxes);
            models=fit&&root.RealityStructure?furniture(a):null;
            placement=null;
            // Keep unmatched details first so toggling surfaces needs no GPU upload.
            let front=0,back=a.length;
            for(let i=0;i<a.length;i+=3){
                const covered=fit&&fit.roles[i/3]>=2;
                const j=covered?(back-=3):front;
                if(!covered)front+=3;
                xyz[j]=-a[i+1]/1000;xyz[j+1]=a[i+2]/1000;xyz[j+2]=-a[i]/1000;
            }
            remaining=front/3;
            dots.geometry.dispose();dots.geometry=new T.BufferGeometry();
            dots.geometry.setAttribute('position',new T.BufferAttribute(xyz,3));
        }
        el('file').onchange=async e=>{
            const file=e.target.files[0];if(!file)return;
            unload();const id=generation;e.target.value='';
            try{
                if(file.size>20000000)throw Error('Too large');
                const text=await file.text();if(id!==generation)return;
                data=decode(text);
                matcher=X3Match.index(data.updated||data.map,false);
                el('edits').disabled=!data.updated;el('edits').checked=!!data.updated;
                el('focus').add(new Option('None',''));
                for(const g of data.objects)el('focus').add(new Option(g.id+' · '+g.shape,g.id));
                el('tools').hidden=false;el('show').checked=true;draw();
                status('Loaded locally. Align while stationary.');
            }catch{unload();status('Cannot open survey. Choose a .survey.json file under 20 MB.')}
        };
        el('edits').onchange=draw;
        el('clear').onclick=unload;
        el('align').onclick=()=>{reset('Waiting for synchronized LiDAR');waiting=true;el('show').checked=true};
        function update(d,now,realityOn=false){
            if(!data)return;
            const scan=d.surroundingsCloud;
            const pose=d.surroundingsPoses?.find(p=>Math.abs(p.stamp-scan?.stamp)<.00001);
            if(!pose||!(now-d.surroundingsCloudAt<600&&now-pose.receivedAt<600)||
                ![pose.x,pose.y,pose.yaw].every(Number.isFinite)){
                if(anchor||worker){
                    if(now-lastSync>600)reset('Tracking lost. Align again.');
                    else if(now-lastSync>250){group.visible=false;placement=null;status('Waiting for synchronized LiDAR')}
                }
                return;
            }
            lastSync=now;
            if(waiting){
                waiting=false;status('Matching LiDAR to survey…');
                try{
                    const w=worker=new Worker('survey-match.js?v=3');
                    w.onerror=()=>{if(w===worker)reset('Alignment unavailable. Check worker access.')};
                    w.onmessage=e=>{
                        if(worker!==w)return;
                        w.terminate();worker=null;
                        if(!e.data)return reset('No unique match. Try another viewpoint.');
                        anchor={fit:e.data,odom:pose};last=pose;
                    };
                    w.postMessage({map:data.updated||data.map,scan});
                }catch{reset('Alignment unavailable. Use the served GUI.')}
            }
            if(!anchor)return;
            const dt=pose.stamp-last.stamp;
            if(dt<0||dt>2||Math.hypot(pose.x-last.x,pose.y-last.y)>.5+.8*dt||
                Math.acos(Math.cos(pose.yaw-last.yaw))>.4+2*dt)return reset('Pose changed abruptly. Align again.');
            let [x,y,yaw]=follow(anchor,pose);
            if(last!==pose||anchor.score===undefined){
                const rows=X3Match.sample(scan);
                const fit=matcher.track(rows,x,y,yaw);
                anchor={odom:pose,fit,score:fit.score};
                ({x,y,yaw}=fit);
                if(anchor.score<.55)return reset('Low scan overlap. Align again.');
                last=pose;
            }
            if(!el('show').checked){group.visible=false;placement=null;return status('Saved survey hidden')}
            const c=Math.cos(yaw),s=Math.sin(yaw);
            group.position.set(c*y-s*x,0,c*x+s*y);group.rotation.y=-yaw;
            dots.material.opacity=Number(el('alpha').value);
            const fitted=!!(panels&&realityOn&&el('fitted').checked);
            placement=fitted&&models&&el('stable').checked?{x,y,yaw}:null;
            if(panels){
                panels.visible=fitted;
                panels.material.opacity=dots.material.opacity;
            }
            dots.geometry.setDrawRange(0,fitted?remaining:dots.geometry.attributes.position.count);
            const g=data.objects.find(o=>o.id===el('focus').value);
            marker.visible=!!g;
            if(g){
                marker.position.set(-g.origin[1],g.origin[2],-g.origin[0]);
                marker.scale.set(g.size[1]+.08,g.size[2]+.08,g.size[0]+.08);marker.rotation.y=g.yaw;
            }
            group.visible=true;
            status('Saved '+(fitted?'surfaces':'points')+' · '+Math.round(anchor.score*100)+'% scan overlap · display only');
        }
        return {update,get stable(){return !!placement},
            project:objects=>placement?projectFurniture(models,placement,objects):objects};
    }
    root.X3LiveSurvey={decode,follow,attach,projectFurniture,furniture};
})(globalThis);
