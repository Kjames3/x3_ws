// Offline map styles share the same pose, camera and recorded scan.
(function(root){
    const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
    function build(T,scene,map,surface,controls,scan){
        const group=new T.Group();
        scene.add(group);
        const kinds=bytes(surface.kind), normals=new Int8Array(bytes(surface.normal).buffer);
        const uniforms={mode:{value:0},alpha:{value:.85},cut:{value:true},high:{value:2.18}};
        const common=`
            uniform float alpha, high;
            uniform bool cut;
            varying vec3 world;
            varying vec3 tone;
            float visibility(){
                vec3 target=vec3(0.,.2,0.);
                vec3 axis=cameraPosition-target;
                float t=dot(world-target,axis)/max(dot(axis,axis),.001);
                float d=length(world-target-t*axis);
                float fade=smoothstep(.24,.85,d);
                if(!cut)return 1.;
                if(world.y>high)discard;
                return (t>.04 && t<1. ? fade : 1.)*smoothstep(.3,1.25,length(world-cameraPosition));
            }`;
        function material(vertex,fragment,extra=''){
            return new T.ShaderMaterial({uniforms,transparent:true,side:T.DoubleSide,
                vertexShader:extra+'varying vec3 world,tone; uniform int mode;\n'+vertex,
                fragmentShader:extra+common+'\nvoid main(){'+fragment+`
                    float a=alpha*visibility();
                    if(a<.035)discard;
                    gl_FragColor=vec4(tone,a);
                }`});
        }
        const positions=[],directions=[],types=[];
        for(let i=0;i<map.length;i+=3){
            if(!kinds[i/3])continue;
            positions.push(-map[i+1]/1000,map[i+2]/1000,-map[i]/1000);
            directions.push(-normals[i+1]/127,normals[i+2]/127,-normals[i]/127);
            types.push(kinds[i/3]);
        }
        const quad=new T.PlaneGeometry(2,2);
        const geo=new T.InstancedBufferGeometry();
        geo.index=quad.index;
        geo.setAttribute('position',quad.attributes.position);
        for(const [name,a,size] of [['center',positions,3],['direction',directions,3],['kind',types,1]])
            geo.setAttribute(name,new T.InstancedBufferAttribute(new Float32Array(a),size));
        geo.instanceCount=types.length;
        const splats=new T.Mesh(geo,material(`
            attribute vec3 center,direction;
            attribute float kind;
            void main(){
                if((mode>=2 && kind==2.) || (mode==3 && kind==3.)){
                    gl_Position=vec4(2.,2.,2.,1.);return;
                }
                disk=position.xy;
                vec3 n=normalize(direction);
                vec3 u=normalize(cross(n,abs(n.y)>.9?vec3(1,0,0):vec3(0,1,0)));
                vec3 v=cross(n,u);
                vec3 pt=center;
                if(mode!=0)pt+=.045*(u*disk.x+v*disk.y);
                world=(modelMatrix*vec4(pt,1.)).xyz;
                vec4 p=viewMatrix*vec4(world,1.);
                if(mode==0)p.xy+=disk*clamp(-p.z*.004,.015,.032);
                float light=.64+.29*abs(dot(n,normalize(vec3(.3,.85,.44))));
                tone=mix(vec3(.23,.35,.45),vec3(.62,.75,.82),min(1.,center.y*.67))*light;
                if(mode==3)tone=mix(tone,vec3(.32,.52,.57),.38);
                gl_Position=projectionMatrix*p;
            }`,'if(dot(disk,disk)>1.)discard;', 'varying vec2 disk;\n'));
        const boxes=new T.InstancedMesh(new T.BoxGeometry(),material(`
            void main(){
                if(mode==2 && instanceColor.r==3.){
                    gl_Position=vec4(2.,2.,2.,1.);return;
                }
                world=(modelMatrix*instanceMatrix*vec4(position,1.)).xyz;
                vec3 base=instanceColor.r==4.?vec3(.84,.89,.92):
                    (instanceColor.r==3.?vec3(.82,.57,.31):vec3(.49,.61,.71));
                tone=base*(.76+.24*abs(dot(normal,normalize(vec3(.32,.9,.28)))));
                gl_Position=projectionMatrix*viewMatrix*vec4(world,1.);
            }`,''),surface.boxes.length);
        const matrix=new T.Matrix4();
        const scale=new T.Vector3();
        surface.boxes.forEach(([x,y,z,w,d,h,k,angle=0],i)=>{
            matrix.makeRotationY(angle).scale(scale.set(d/1000,h/1000,w/1000)).setPosition(-y/1000,z/1000,-x/1000);
            boxes.setMatrixAt(i,matrix);
            boxes.setColorAt(i,new T.Color(k,0,0));
        });
        for(const o of [splats,boxes]){o.frustumCulled=false;group.add(o)}
        boxes.renderOrder=-3;splats.renderOrder=-2;
        scan.material.onBeforeCompile=((base)=>shader=>{
            base(shader);
            // Offset by 6 cm toward the eye to avoid burying returns in their fitted surface.
            shader.vertexShader=shader.vertexShader.replace('#include <project_vertex>',
                '#include <project_vertex>\ngl_Position = projectionMatrix * vec4(mvPosition.xyz - normalize(mvPosition.xyz)*.06,1.);');
            shader.fragmentShader=shader.fragmentShader.replace('void main() {',
                'void main() { if(distance(gl_PointCoord,vec2(.5))>.5) discard;');
        })(scan.material.onBeforeCompile);
        let last=0,frames=0,previousMode='';
        const totals=[0,0,0,0];
        function render(renderer,camera){
            const now=performance.now(), compare=controls.mode.value==='all';
            if(previousMode!==controls.mode.value || now-last>3000){
                previousMode=controls.mode.value;last=now;frames=0;totals.fill(0);
                controls.fps.textContent='';
                controls.labels.forEach(label=>label.textContent='');
            }
            const size=renderer.getSize(new T.Vector2());
            const w=size.x/(compare?2:1),h=size.y/(compare?2:1);
            uniforms.alpha.value=+controls.opacity.value;
            uniforms.cut.value=controls.cut.checked;
            uniforms.high.value=camera.position.y/camera.position.length()>.95?1.18:2.18;
            renderer.setScissorTest(compare);
            for(let i=0;i<(compare?4:1);i++){
                const mode=compare?i:+controls.mode.value;
                uniforms.mode.value=mode;
                boxes.visible=mode>=2;
                const x=(i%2)*w,y=compare && i<2?h:0;
                renderer.setViewport(x,y,w,h);
                renderer.setScissor(x,y,w,h);
                const start=performance.now();
                renderer.render(scene,camera);
                totals[mode]+=performance.now()-start;
            }
            renderer.setScissorTest(false);
            renderer.setViewport(0,0,size.x,size.y);
            frames++;
            if(!last)last=now;
            if(now-last>1200 && frames>=5){
                controls.fps.textContent=Math.round(frames*1000/(now-last))+' fps';
                controls.labels.forEach((label,i)=>label.textContent=(totals[i]/frames).toFixed(1)+' ms CPU');
                frames=0;totals.fill(0);last=now;
            }
        }
        return {group,render};
    }
    root.X3SurveyStyles={build};
})(globalThis);
