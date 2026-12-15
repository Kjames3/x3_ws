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
        const environment = styles?.group || saved;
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
        return {render:styles?.render,update(now) {
            const frame = sample(now);
            environment.visible = !!frame && controls.saved.checked;
            scan.visible = !!frame && controls.scan.checked;
            if (!frame) return;
            if (saved) saved.material.opacity = Number(controls.opacity.value);
            if (frame === previous && highlighted===controls.changes?.checked) return;
            highlighted=controls.changes?.checked;
            previous = frame;
            const [x,y,z,angle] = transform(...frame.pose);
            environment.position.set(x,y,z);
            environment.rotation.y = angle;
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
