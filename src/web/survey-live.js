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
        return {map:points(data.reference),updated:data.updated?points(data.updated):null,objects:data.objects};
    }
    function follow(anchor,pose){
        const yaw=anchor.fit.yaw-anchor.odom.yaw,c=Math.cos(yaw),s=Math.sin(yaw);
        const dx=pose.x-anchor.odom.x,dy=pose.y-anchor.odom.y;
        return [anchor.fit.x+c*dx-s*dy,anchor.fit.y+s*dx+c*dy,yaw+pose.yaw];
    }
    function attach(T,scene){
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
        function reset(msg){
            worker?.terminate();worker=null;anchor=last=null;waiting=false;
            group.visible=false;status(msg);
        }
        function unload(){
            generation++;reset('Open a local .survey.json file. Display only.');
            data=matcher=null;el('tools').hidden=true;el('focus').replaceChildren();
            dots.geometry.dispose();dots.geometry=new T.BufferGeometry();
        }
        function draw(){
            const a=el('edits').checked&&data.updated||data.map,xyz=new Float32Array(a.length);
            for(let i=0;i<a.length;i+=3){
                xyz[i]=-a[i+1]/1000;xyz[i+1]=a[i+2]/1000;xyz[i+2]=-a[i]/1000;
            }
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
        function update(d,now){
            if(!data)return;
            group.visible=false;
            const scan=d.surroundingsCloud;
            const pose=d.surroundingsPoses?.find(p=>Math.abs(p.stamp-scan?.stamp)<.00001);
            if(!pose||!(now-d.surroundingsCloudAt<600&&now-pose.receivedAt<600)||
                ![pose.x,pose.y,pose.yaw].every(Number.isFinite)){
                if(anchor||worker){
                    if(now-lastSync>600)reset('Tracking lost. Align again.');
                    else status('Waiting for synchronized LiDAR');
                }
                return;
            }
            lastSync=now;
            if(waiting){
                waiting=false;status('Matching LiDAR to survey…');
                try{
                    const w=worker=new Worker('survey-match.js?v=1');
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
            const [x,y,yaw]=follow(anchor,pose);
            if(last!==pose||anchor.score===undefined){
                const rows=X3Match.sample(scan);
                anchor.score=rows.length>=80?matcher.score(rows,x,y,yaw):0;
                if(anchor.score<.55)return reset('Low scan overlap. Align again.');
                last=pose;
            }
            if(!el('show').checked)return status('Saved points hidden');
            const c=Math.cos(yaw),s=Math.sin(yaw);
            group.position.set(c*y-s*x,0,c*x+s*y);group.rotation.y=-yaw;
            dots.material.opacity=Number(el('alpha').value);
            const g=data.objects.find(o=>o.id===el('focus').value);
            marker.visible=!!g;
            if(g){
                marker.position.set(-g.origin[1],g.origin[2],-g.origin[0]);
                marker.scale.set(g.size[1]+.08,g.size[2]+.08,g.size[0]+.08);marker.rotation.y=g.yaw;
            }
            group.visible=true;
            status('Saved survey · '+Math.round(anchor.score*100)+'% scan overlap · display only');
        }
        return {update};
    }
    root.X3LiveSurvey={decode,follow,attach};
})(globalThis);
