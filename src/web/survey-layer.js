// Display coordinates only. Input poses are in metres and radians in the
// survey's own map frame, never wheel odometry or a different SLAM session.
(function (root) {
    function transform(x, y, yaw) {
        const c = Math.cos(yaw), s = Math.sin(yaw);
        return [c*y - s*x, 0, c*x + s*y, -yaw];
    }

    function attach(T, scene, fade, map, sample, controls) {
        function layer(size, opacity, order) {
            const material = new T.PointsMaterial({size, opacity, vertexColors:true});
            fade(material);
            const obj = new T.Points(new T.BufferGeometry(), material);
            obj.renderOrder = order;
            obj.frustumCulled = false;
            scene.add(obj);
            return obj;
        }
        const saved = controls.surface ? null : layer(.052, .58, -2);
        const scan = layer(.036, 1, -1);
        const styles = controls.surface && root.X3SurveyStyles.build(T,scene,map,controls.surface,controls,scan);
        let replacement;
        const environment = styles?.group || saved;
        const marker=controls.objects?.length ? new T.LineSegments(
            new T.EdgesGeometry(new T.BoxGeometry()),
            new T.LineBasicMaterial({transparent:true,depthTest:false,depthWrite:false})) : null;
        if(marker){marker.renderOrder=12;scene.add(marker);marker.visible=false}
        const tint = new T.Color();
        function attributes(obj, values, isMap) {
            const xyz = new Float32Array(values.length), colors = new Float32Array(values.length);
            for (let i=0; i<values.length; i+=3) {
                const z = values[i+2]/1000;
                xyz[i] = -values[i+1]/1000;
                xyz[i+1] = z;
                xyz[i+2] = -values[i]/1000;
                if (isMap) tint.setHSL(.58,.18,.32+.16*Math.min(z,2));
                else tint.setHSL(.55-.21*Math.min(2,z),.95,.39);
                tint.toArray(colors,i);
            }
            obj.geometry.setAttribute('position', new T.BufferAttribute(xyz,3));
            obj.geometry.setAttribute('color', new T.BufferAttribute(colors,3));
        }
        if (saved) attributes(saved,map,true);
        let previous = null, highlighted;
        return {render:styles && ((renderer,camera)=>
            (replacement?.group.visible?replacement:styles).render(renderer,camera)),update(now) {
            const frame = sample(now);
            const replace=controls.updated && controls.applyMove.checked;
            if(replace && !replacement)replacement=root.X3SurveyStyles.build(
                T,scene,controls.updated.map,controls.updated.surface,controls,null);
            const visible=!!frame && controls.saved.checked;
            environment.visible = visible && !replace;
            if(replacement)replacement.group.visible=!!(visible && replace);
            if(marker)marker.visible=false;
            scan.visible = !!frame && controls.scan.checked;
            if (!frame) return;
            const [x,y,z,angle] = transform(...frame.pose);
            environment.position.set(x,y,z);
            environment.rotation.y = angle;
            if(replacement){
                replacement.group.position.copy(environment.position);
                replacement.group.rotation.copy(environment.rotation);
            }
            const selected=controls.objects?.find(o=>o.id===controls.selection.value);
            if(marker && selected){
                const [a,b,h]=selected.origin,[w,d,height]=selected.size;
                marker.visible=true;
                marker.material.color.setHex(selected.id[0]==='A'?0xe47719:0x006e98);
                marker.position.set(-b,h,-a).applyQuaternion(environment.quaternion).add(environment.position);
                marker.rotation.y=angle+selected.yaw;
                marker.scale.set(d+.08,height+.08,w+.08);
            }
            if (saved) saved.material.opacity = Number(controls.opacity.value);
            if (frame === previous && highlighted===controls.changes?.checked) return;
            highlighted=controls.changes?.checked;
            previous = frame;
            // Reuse GPU buffers for the fixed-size scan samples.
            if (!scan.geometry.attributes.position) attributes(scan,frame.points,false);
            else {
                const pos = scan.geometry.attributes.position, col = scan.geometry.attributes.color;
                for (let i=0; i<frame.points.length; i+=3) {
                    const h = frame.points[i+2]/1000;
                    pos.setXYZ(i/3,-frame.points[i+1]/1000,h,-frame.points[i]/1000);
                    tint.setHSL(.55-.21*Math.min(2,h),.95,.39).toArray(col.array,i);
                }
                pos.needsUpdate = col.needsUpdate = true;
            }
            if(highlighted)for(const index of frame.changes)scan.geometry.attributes.color.setXYZ(index,1,.02,.28);
        }};
    }
    root.X3SurveyLayer = {transform,attach};
})(globalThis);
