// Optional local survey. Never write into the live sensor or navigation state.
(function(root){
    // Optional measured parts in the landmark frame, from landmark_geometry.cjs.
    function decodeParts(parts){
        if(parts===undefined)return {};
        const num=v=>Number.isFinite(v)&&Math.abs(v)<=7;
        const list=(v,max,ok)=>v===undefined||Array.isArray(v)&&v.length<=max&&v.every(ok);
        const pair=a=>Array.isArray(a)&&a.length===2&&a.every(num);
        const {legs,panels,back,base}=parts||{};
        if(!parts||typeof parts!=='object'||!list(legs,8,pair)||
            !list(panels,4,p=>p&&['-u','+u','-v','+v'].includes(p.side)&&
                [p.at,p.from,p.to,p.bottom].every(num)&&p.from<p.to&&p.bottom>=0)||
            back!==undefined&&!(back&&[back.from,back.to,back.bottom,back.top,back.lower,back.upper].every(num)&&
                back.from<back.to&&back.bottom>=0&&back.bottom<back.top)||
            base!==undefined&&!(base&&num(base.u)&&num(base.v)&&Array.isArray(base.arms)&&
                list(base.arms,12,a=>pair(a)&&a[1]>0)))
            throw Error('Invalid furniture parts');
        return {parts};
    }
    function decodeLandmarks(bundle){
        if(bundle===undefined)return null;
        if(!/^[a-f0-9]{64}$/.test(bundle.survey)||!Array.isArray(bundle.items)||bundle.items.length>1000)
            throw Error('Invalid landmark registry');
        const ids=new Set();
        return bundle.items.map(m=>{
            if(typeof m.id!=='string'||!m.id.startsWith('lm-'+bundle.survey.slice(0,12)+'-')||
                !/^lm-[a-f0-9]{12}-[a-f0-9]{12}$/.test(m.id)||ids.has(m.id)||
                !/^[TC]\d+$/.test(m.source)||!['table','chair'].includes(m.kind)||
                ![m.x,m.y,m.yaw,m.L,m.D,m.H,m.seat].every(Number.isFinite)||
                Math.max(Math.abs(m.x),Math.abs(m.y))>33||Math.min(m.L,m.D,m.seat)<=0||
                Math.max(m.L,m.D,m.H)>5||m.H<m.seat||
                !(m.matches===null||Number.isSafeInteger(m.matches)&&m.matches>=0))
                throw Error('Invalid furniture landmark');
            ids.add(m.id);
            const {id,source,kind,x,y,yaw,L,D,H,seat,matches}=m;
            return {id,source,kind,x,y,yaw,L,D,H,seat,matches,...decodeParts(m.parts)};
        });
    }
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
        const landmarks=decodeLandmarks(data.landmarks);
        const markers=(landmarks||[]).map(m=>({id:m.id,shape:m.source+' · '+m.kind+
            (m.matches?' · drive matched':' · survey only'),origin:[m.x,m.y,m.H/2],size:[m.L,m.D,m.H],yaw:m.yaw}));
        let fitted=surfaces(data.fitted,map);
        // Surfaces of furniture removed in a reviewed version stay in the file but are not drawn.
        const hide=data.revision?.hideBoxes;
        if(hide!==undefined){
            if(!Array.isArray(hide)||!hide.every(i=>Number.isSafeInteger(i)&&i>=0&&i<(data.fitted?.boxes.length||0)))
                throw Error('Invalid hidden surfaces');
            if(fitted&&hide.length){
                const gone=new Set(hide);
                fitted={...fitted,boxes:fitted.boxes.filter((_,i)=>!gone.has(i))};
            }
        }
        return {map,updated,landmarks,objects:data.objects.concat(markers),fitted,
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
    // Require a spread of returns across the measured top. For a chair,
    // also require upright returns behind the seat at distinct heights.
    function surfaceEvidence(m,scan){
        if(!scan)return null;
        const c=Math.cos(m.yaw),s=Math.sin(m.yaw);
        let cells=0,rows=0,cols=0,back=0,hits=0;
        for(let i=0;i<scan.length;i+=3){
            const z=scan[i+2]-m.seat;
            if(z<-.055||z>(m.kind==='chair'?m.H-m.seat+.04:.055))continue;
            const x=scan[i]-m.x,y=scan[i+1]-m.y;
            const u=(c*x+s*y)/m.L+.5,v=(c*y-s*x)/m.D+.5;
            if(!(u>=0&&u<1))continue;
            if(m.kind==='chair'&&z>.12&&v>.74&&v<1.32)back|=1<<Math.floor(z/.08);
            if(!(v>=0&&v<1&&Math.abs(z)<=.055))continue;
            const a=Math.floor(4*u),b=Math.floor(4*v),bit=1<<(4*a+b);
            if(!(cells&bit))hits++;
            cells|=bit;cols|=1<<a;rows|=1<<b;
        }
        const spans=mask=>(mask&1&&mask&12)||(mask&2&&mask&8);
        const upright=!!(back&(back-1));
        return {full:!!(hits>=5&&spans(rows)&&spans(cols)&&(m.kind==='table'||upright)),
                partial:hits>=2||upright};
    }
    // Approximate the sight line from the X3 LiDAR to the middle of
    // the saved surface. Require foreground returns across its width.
    function blocked(m,scan){
        const range=Math.hypot(m.x,m.y);
        if(!scan||range<1||range>=5)return false;
        const radius=Math.hypot(m.L,m.D)/2,width=Math.min(m.L,m.D);
        let mask=0,bins=0;
        for(let i=0;i<scan.length;i+=3){
            const along=(scan[i]*m.x+scan[i+1]*m.y)/range;
            if(along<.3||along>=range-radius)continue;
            const z=.345+(m.seat-.345)*along/range;
            if(Math.abs(scan[i+2]-z)>.09)continue;
            const u=(scan[i+1]*m.x-scan[i]*m.y)/(along*width)+.5;
            if(!(u>=0&&u<1))continue;
            const bit=1<<Math.floor(5*u);
            if(!(mask&bit)&&++bins>=3)return true;
            mask|=bit;
        }
        return false;
    }
    function duplicate(a,b){
        if(a.kind!==b.kind||Math.abs(a.seat-b.seat)>.12)return false;
        for(const axis of [a.yaw,b.yaw]){
            const c=Math.cos(axis),s=Math.sin(axis),x=a.x-b.x,y=a.y-b.y;
            if(Math.abs(x*c+y*s)>.4*Math.min(a.L,b.L)||
               Math.abs(y*c-x*s)>.4*Math.min(a.D,b.D))return false;
        }
        return true;
    }
    function association(){
        const history=new Map();
        let last=-Infinity;
        function clear(){history.clear();last=-Infinity}
        function update(models,pose,objects,scan,stamp){
            if(stamp<last||stamp-last>1)clear();
            const fresh=stamp!==last;
            last=stamp;
            const c=Math.cos(pose.yaw),s=Math.sin(pose.yaw);
            const edges=[],fits=[],seen=new Set();
            for(const m of models){
                if(seen.has(m.id))continue;
                seen.add(m.id);
                const dx=m.x-pose.x,dy=m.y-pose.y;
                const fit={...m,x:c*dx+s*dy,y:c*dy-s*dx,yaw:m.yaw-pose.yaw};
                const h=history.get(m.id)||{hits:0,confirmed:-Infinity,until:-Infinity,shown:false};
                history.set(m.id,h);
                if(fresh){
                    const evidence=Math.hypot(dx,dy)<5&&surfaceEvidence(fit,scan);
                    h.partial=!!evidence?.partial;
                    const hit=evidence?.full;
                    h.hits=hit?Math.min(4,h.hits+1):Math.max(0,h.hits-1);
                    if(hit&&(h.hits>=3||h.shown))h.confirmed=stamp;
                }
                fits.push({fit,h});
                for(const o of objects){
                    if(m.kind!==o.kind||o.age>1.5)continue;
                    const height=Number.isFinite(o.seat)?o.seat:o.H;
                    const dh=Math.abs(height-m.seat);
                    if(!(dh<=.16))continue;
                    const distance=Math.hypot(o.x-fit.x,o.y-fit.y);
                    const prior=o.id!==undefined&&o.id===h.track&&stamp-h.at<.8;
                    const radius=(m.kind==='chair' ? .32 : .52)+(prior ? .06 : 0);
                    if(!(distance<=radius))continue;
                    const turn=Number.isFinite(o.yaw)?Math.abs(Math.sin(o.yaw-fit.yaw)):0;
                    const cost=distance/radius+dh*1.5+turn*.08-(prior ? .20 : 0);
                    edges.push({fit,h,o,cost});
                }
            }
            const assigned=new Set(),used=new Set();
            for(const {fit,h,o} of edges.sort((a,b)=>a.cost-b.cost)){
                const key=o.id??o;
                if(assigned.has(fit.id)||used.has(key))continue;
                assigned.add(fit.id);used.add(key);h.track=o.id;h.at=stamp;
            }
            const result=objects.filter(o=>o.kind!=='table'&&o.kind!=='chair');
            // A model supported by both sources is emitted once. Prefer
            // established identities when overlapping fits compete.
            const visible=[];
            for(const {fit,h} of fits){
                const direct=h.confirmed===stamp,tracked=assigned.has(fit.id);
                // Build confidence in sensor seconds. Weak evidence can slow
                // disappearance but never refresh the last positive observation.
                if(direct||tracked){
                    if(h.support!==stamp){
                        const dt=stamp-h.support;
                        h.confidence=dt<=1?Math.min(1,h.confidence+dt/1.5):0;
                        h.support=stamp;
                    }
                    h.until=stamp+1.25;
                }else if(h.shown&&h.confidence>0&&(h.partial||blocked(fit,scan))){
                    h.until=Math.max(h.until,Math.min(stamp+.5,h.support+1.25+3*h.confidence));
                }
                if(stamp>h.until)continue;
                visible.push({fit,h,priority:Number(direct)+Number(tracked)+Number(h.shown)});
            }
            for(const {h} of fits)h.shown=false;
            for(const {fit,h} of visible.sort((a,b)=>b.priority-a.priority||a.fit.id.localeCompare(b.fit.id))){
                if(result.some(o=>duplicate(o,fit)))continue;
                h.shown=true;
                result.push({...fit,evidence:assigned.has(fit.id)?'track':h.confirmed===stamp?'scan':'held'});
            }
            return result;
        }
        return {clear,update};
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
        let panels,remaining=0,models,placement,outlines;
        const links=association();
        function buildOutlines(items){
            const xyz=[],colors=[];
            for(const m of items){
                const c=Math.cos(m.yaw),s=Math.sin(m.yaw),w=m.L/2,d=m.D/2;
                const color=new T.Color(m.matches?0x5eead4:0xe8b669);
                function point(u,v,z){
                    xyz.push(-m.y-s*u-c*v,z,-m.x-c*u+s*v);
                    colors.push(color.r,color.g,color.b);
                }
                const corners=[[-w,-d],[w,-d],[w,d],[-w,d]];
                for(let i=0;i<4;i++){
                    point(...corners[i],m.seat);point(...corners[(i+1)%4],m.seat);
                }
                if(m.kind==='chair'){
                    for(const x of [-w,w]){point(x,d,m.seat);point(x,d,m.H)}
                    point(-w,d,m.H);point(w,d,m.H);
                }
            }
            const geo=new T.BufferGeometry();
            geo.setAttribute('position',new T.BufferAttribute(new Float32Array(xyz),3));
            geo.setAttribute('color',new T.BufferAttribute(new Float32Array(colors),3));
            const lines=new T.LineSegments(geo,new T.LineBasicMaterial({vertexColors:true,transparent:true,depthWrite:false}));
            lines.visible=false;
            group.add(lines);
            return lines;
        }
        function clearPanels(){
            if(outlines){
                group.remove(outlines);outlines.geometry.dispose();outlines.material.dispose();outlines=null;
            }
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
            links.clear();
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
            links.clear();
            const edited=el('edits').checked&&data.updated;
            const a=edited||data.map,xyz=new Float32Array(a.length);
            const fit=edited?data.updatedFitted:data.fitted;
            clearPanels();
            el('fitted').disabled=!fit;
            if(fit)buildPanels(fit.boxes);
            const stored=edited?null:data.landmarks;
            models=stored??(fit&&root.RealityStructure?furniture(a):null);
            el('landmarks').disabled=!stored?.length;
            if(stored?.length)outlines=buildOutlines(stored);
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
                status((data.landmarks?data.landmarks.length+' landmarks loaded. ':'Loaded locally. ')+'Align while stationary.');
            }catch{unload();status('Cannot open survey. Choose a .survey.json file under 20 MB.')}
        };
        el('edits').onchange=draw;
        el('clear').onclick=unload;
        el('align').onclick=()=>{reset('Waiting for synchronized LiDAR');waiting=true;el('show').checked=true};
        // fixed: in offline replay, the recorded survey pose for this scan (null if
        // it had none). Leave undefined to align live.
        function update(d,now,realityOn=false,fixed){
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
            let x,y,yaw;
            if(fixed!==undefined){
                if(!(fixed?.score>=.55)){group.visible=false;placement=null;return status('No survey alignment for this scan')}
                ({x,y,yaw}=fixed);anchor={score:fixed.score};
            }else{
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
            [x,y,yaw]=follow(anchor,pose);
            if(last!==pose||anchor.score===undefined){
                const rows=X3Match.sample(scan);
                const fit=matcher.track(rows,x,y,yaw);
                anchor={odom:pose,fit,score:fit.score};
                ({x,y,yaw}=fit);
                if(anchor.score<.55)return reset('Low scan overlap. Align again.');
                last=pose;
            }
            }
            if(!el('show').checked){group.visible=false;placement=null;return status('Saved survey hidden')}
            const c=Math.cos(yaw),s=Math.sin(yaw);
            group.position.set(c*y-s*x,0,c*x+s*y);group.rotation.y=-yaw;
            dots.material.opacity=Number(el('alpha').value);
            const fitted=!!(panels&&realityOn&&el('fitted').checked);
            if(outlines)outlines.visible=!!(realityOn&&el('landmarks').checked);
            placement=fitted&&models&&el('stable').checked?{x,y,yaw,scan,stamp:pose.stamp}:null;
            if(!placement)links.clear();
            if(panels){
                panels.visible=fitted;
                panels.material.opacity=dots.material.opacity;
            }
            dots.geometry.setDrawRange(0,fitted?remaining:dots.geometry.attributes.position.count);
            const g=data.objects.find(o=>o.id===el('focus').value&&(!o.id.startsWith('lm-')||outlines));
            marker.visible=!!g;
            if(g){
                marker.position.set(-g.origin[1],g.origin[2],-g.origin[0]);
                marker.scale.set(g.size[1]+.08,g.size[2]+.08,g.size[0]+.08);marker.rotation.y=g.yaw;
            }
            group.visible=true;
            status('Saved '+(fitted?'surfaces':'points')+' · '+Math.round(anchor.score*100)+'% scan overlap · display only');
        }
        return {update,get stable(){return !!placement},
            load(text){unload();data=decode(text);el('edits').checked=false;el('show').checked=true;draw()},
            reset(){links.clear();anchor=last=placement=null;group.visible=false},
            showPoints(on){dots.visible=on},
            project:objects=>!placement?objects:data.landmarks?
                links.update(models,placement,objects,placement.scan,placement.stamp):
                projectFurniture(models,placement,objects)};
    }
    root.X3LiveSurvey={decode,follow,attach,projectFurniture,furniture,association,surfaceEvidence};
})(globalThis);
