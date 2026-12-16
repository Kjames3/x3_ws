// =================================================================
// Surroundings view (Drive tab): a Tesla-style chase-cam scene built only from
// scan/person streams plus a bounded display-only Livox cloud.
//   cloud  : /surroundings/points via Foxglove; XYZ in base_footprint,
//            height-colored, hidden after 1 s without an update.
//   people : c3_tracks when the C3 tracker runs (robot frame: fwd, left;
//            capture-time corrected, 0.5 s prediction), else
//            readout.velocity_estimates (camera frame: x=right, z=forward).
//            v3 still supplies non-person movers (amber boxes).
//   c3     : c3_tracks, the diagnostic C3 Kalman tracker (robot frame:
//            fwd, left). Cyan floor rings: now, and PREDICT_S ahead at 2 sigma.
//   walls  : /scan via the Foxglove bridge. foxgloveScanToXY leaves points in
//            laser_link as (x, -y); laser_link is yawed 180 deg and 0.044 m
//            ahead of base_link (tf2_echo on the robot, 2026-09-14).
// Scene frame: robot at origin, forward = -Z, right = +X, up = +Y.
// Velocities use the same convention the CBF uses (vx=forward, vy=left).
// =================================================================
(() => {
    // Avoid invalidating layout when a telemetry label has not changed.
    function setText(element, value) {
        if (element.textContent !== value) element.textContent = value;
    }
    const MAX_WALL_PTS = 1500;
    const WALL_H = 0.45;
    // How far the view draws (Layers & metrics -> View range). 6 m is the old,
    // apartment-sized look; larger values also push back fog and the Top view.
    const MAX_RANGE_M = 18;
    let rangeM = 12;
    let rangeRings = [];
    const GHOST_S = 1.0;          // prediction horizon for the faded ghost
    const LASER_X = -0.0025;      // base_link -> laser_link x (m); = server LIDAR_X_M, x3_v2 URDF (old X3: 0.044)
    const SCAN_STALE_MS = 1000;   // hide walls when /scan stops (e.g. 3D sweep gate)
    // ?curvedIntent=1: draw the server's predicted person paths (X3_PERSON_PATH) as
    // curves in the Reality view; otherwise the straight constant-velocity trail.
    const CURVED_INTENT = (() => {
        try { return new URLSearchParams(location.search).get('curvedIntent') === '1'; }
        catch (e) { return false; }
    })();

    // ?smoothPeople=1: predict avatars between tracker samples and pace the walk
    // cycle by the distance drawn (person-motion.js). Display only.
    const SMOOTH_PEOPLE = (() => {
        try { return new URLSearchParams(location.search).get('smoothPeople') === '1' && !!window.X3PersonMotion; }
        catch (e) { return false; }
    })();

    let lastPts = null, lastPtsAt = 0;
    let reality = null, realityOn = false;           // reality-mode.js (dark FSD-style theme + path/CBF overlays)
    let renderer, scene, camera, container, hint, _m, _dir, _org;
    let controls = null, interacting = false, viewTween = null;
    const people = new Map();     // track id -> {group, arrow, ghost}
    const c3 = new Map();         // C3 track id -> {now, pred, line}
    let c3RingGeom = null, c3Mat = null, c3PredMat = null;
    // Server lidar person tracker (lidar_person_tracker.py): id held by the Livox,
    // seeded by C3. Diagnostic unless the server runs with X3_LIDAR_PERSONS_CBF=1.
    const lidarPersons = new Map();   // 'L<n>' -> {ring, line, mat}
    const LIDAR_PERSON_COLORS = { 'camera + lidar': 0x16a34a, 'lidar held': 0xf59e0b,
                                  'coasting': 0x9ca3af, 'tentative': 0x9ca3af };

    // Person/cloud association is an independent diagnostic overlay. Existing
    // avatars, C3 uncertainty rings and all control inputs retain their sources.
    const personCloudTracker = new PersonCloudTracker.Tracker();
    let associatedPoints, associationGeometry, associatedCloud = null, associatedCamera = null, associationPose = null;
    let associationResults = [], associationWasEnabled = false;
    const associationMarkers = new Map();
    const associationPositions = new Float32Array(6000 * 3), associationColors = new Float32Array(6000 * 3);
    function personColor(id) {
        let hash = 0; for (const ch of String(id)) hash = (hash * 31 + ch.charCodeAt(0)) >>> 0;
        return new THREE.Color().setHSL((hash * .61803398875) % 1, .8, .45);
    }
    function initPersonCloud() {
        associationGeometry = new THREE.BufferGeometry();
        associationGeometry.setAttribute('position', new THREE.BufferAttribute(associationPositions, 3));
        associationGeometry.setAttribute('color', new THREE.BufferAttribute(associationColors, 3));
        associationGeometry.setDrawRange(0, 0);
        associatedPoints = new THREE.Points(associationGeometry, new THREE.PointsMaterial({size:.055,vertexColors:true,transparent:true,opacity:.95}));
        associatedPoints.frustumCulled = false;
        scene.add(associatedPoints);
    }
    function updatePersonCloud(d, now) {
        const enabled = document.getElementById('person-cloud-toggle').checked;
        const xyz = d.surroundingsCloud;
        const pose = (d.surroundingsPoses || []).find(p => Math.abs(p.stamp - xyz?.stamp) < .00001);
        const fresh = enabled && !oakOnlyEnvironment() && document.getElementById('surroundings-cloud-toggle').checked && xyz && now - d.surroundingsCloudAt < 600;
        const status = document.getElementById('person-cloud-status');
        const packetAge = (d.c3Stats?.packet_age_s ?? Infinity) + Math.max(0, (now - (d.c3TracksAt ?? -Infinity)) / 1000);
        associatedPoints.visible = !!fresh && !!pose;
        if (!fresh || !pose) {
            personCloudTracker.clear(); associatedCloud = null; associatedCamera = null; associationPose = null;
            associationResults = []; associationGeometry.setDrawRange(0, 0);
            for (const marker of associationMarkers.values()) marker.group.visible = false;
            setText(status, !enabled ? 'Person/cloud association off' : !fresh ? 'Person/cloud: waiting for fresh 3D points' : 'Person/cloud: waiting for synchronized pose');
            associationWasEnabled = enabled; return;
        }
        if (!associationWasEnabled) { personCloudTracker.clear(); associatedCloud = null; }
        associationWasEnabled = enabled;
        if (associatedCloud !== xyz || associationPose !== pose || associatedCamera !== d.c3Stats?.updates) {
            // One update per cloud, not per telemetry packet. A delayed pose or
            // camera packet can be used on the next cloud without counting twice.
            if (associatedCloud !== xyz || associationPose !== pose) {
                associationResults = personCloudTracker.update(xyz, pose, d.c3Tracks || [], packetAge);
                associatedCloud = xyz; associationPose = pose;
            }
            associatedCamera = d.c3Stats?.updates;
            let n = 0;
            for (const [idx, id] of personCloudTracker.labels) {
                const offset = idx * 3;
                associationPositions.set([-xyz[offset+1], xyz[offset+2], -xyz[offset]], n * 3);
                const color = personColor(id); associationColors.set([color.r,color.g,color.b], n * 3); n++;
            }
            associationGeometry.setDrawRange(0, n);
            associationGeometry.attributes.position.needsUpdate = true;
            associationGeometry.attributes.color.needsUpdate = true;
            const seen = new Set();
            for (const result of associationResults) {
                seen.add(result.id);
                let marker = associationMarkers.get(result.id);
                if (!marker) {
                    const group = new THREE.Group();
                    const ring = new THREE.Mesh(new THREE.RingGeometry(.97,1,64), new THREE.MeshBasicMaterial({color:personColor(result.id),transparent:true,opacity:.8,depthWrite:false,side:THREE.DoubleSide}));
                    ring.rotation.x = -Math.PI/2;
                    const box = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(1,1,1)), new THREE.LineBasicMaterial({color:personColor(result.id),transparent:true,opacity:.75}));
                    group.add(ring,box);scene.add(group);marker={group,ring,box};associationMarkers.set(result.id,marker);
                }
                marker.group.visible = true;
                marker.ring.position.set(-result.y,.015,-result.x);
                const radius = Math.max(.15,Math.min(1,result.sigma * 2));marker.ring.scale.set(radius,radius,1);
                marker.ring.material.opacity = result.mode === 'camera only' ? .2 : result.mode === 'uncertain' ? .35 : .85;
                marker.box.visible = !!result.bounds;
                if (result.bounds) {
                    const {lo,hi} = result.bounds;
                    marker.box.position.set(-(lo[1]+hi[1])/2,(lo[2]+hi[2])/2,-(lo[0]+hi[0])/2);
                    marker.box.scale.set(Math.max(.05,hi[1]-lo[1]),Math.max(.05,hi[2]-lo[2]),Math.max(.05,hi[0]-lo[0]));
                }
            }
            for (const [id,marker] of associationMarkers) if (!seen.has(id)) {
                scene.remove(marker.group);
                for (const obj of [marker.ring,marker.box]) { obj.geometry.dispose(); obj.material.dispose(); }
                associationMarkers.delete(id);
            }
        }
        status.textContent = associationResults.length
            ? associationResults.map(r => `Person ${r.id}: ${r.mode} · ${r.points} pts · uncertainty radius ~${Math.round(r.sigma*200)} cm`).join(' | ')
            : packetAge >= .5 ? 'Person/cloud: camera tracker unavailable or stale; no new person seeds' : 'Person/cloud: no camera-confirmed people; ambiguous/sparse clouds stay unassigned';
    }

    let cloud, cloudGeometry, voxels, envelope, travelEnvelope, gapLine, floorTiles, floorBase;
    const surroundingsMemory = new SurroundingsMemory.Memory();
    let memoryCloud = null, memoryPose = null;
    let memoryReset = false;
    const fadeUniforms = { camera: {value: new THREE.Vector3()}, target: {value: new THREE.Vector3(0, .2, 0)} };
    // Only the offline survey player supplies this adapter. Saved surfaces
    // never enter the sensor, memory, clearance or person-tracking pipelines.
    let surveyLayer,liveSurvey;

    // Fade only geometry crossing the camera-to-robot sight corridor.
    function fadeOccluders(material, memoryAlpha = false) {
        material.transparent = true;
        material.depthWrite = false;
        material.customProgramCacheKey = () => `sight-fade-${memoryAlpha ? 'memory' : 'live'}`;
        material.onBeforeCompile = shader => {
            shader.uniforms.sightCamera = fadeUniforms.camera;
            shader.uniforms.sightTarget = fadeUniforms.target;
            shader.vertexShader = 'varying vec3 sightWorld;\n' + (memoryAlpha ? 'attribute float memoryOpacity; varying float memoryFade;\n' : '') + shader.vertexShader;
            shader.vertexShader = shader.vertexShader.replace('#include <project_vertex>', `
                vec4 sightPosition = vec4(transformed, 1.0);
                #ifdef USE_INSTANCING
                    sightPosition = instanceMatrix * sightPosition;
                #endif
                sightWorld = (modelMatrix * sightPosition).xyz;
                ${memoryAlpha ? 'memoryFade = memoryOpacity;' : ''}
                #include <project_vertex>`);
            shader.fragmentShader = 'varying vec3 sightWorld; uniform vec3 sightCamera; uniform vec3 sightTarget;\n' + (memoryAlpha ? 'varying float memoryFade;\n' : '') + shader.fragmentShader;
            shader.fragmentShader = shader.fragmentShader.replace('#include <dithering_fragment>', `
                vec3 sightAxis = sightCamera - sightTarget;
                float sightT = dot(sightWorld - sightTarget, sightAxis) / max(dot(sightAxis, sightAxis), 0.01);
                float sightDistance = length(sightWorld - (sightTarget + sightT * sightAxis));
                float blocking = (1.0 - smoothstep(0.28, 0.52, sightDistance)) * step(0.08, sightT) * step(sightT, 0.98);
                gl_FragColor.a *= mix(1.0, 0.10, blocking) ${memoryAlpha ? '* memoryFade' : ''};
                #include <dithering_fragment>`);
        };
    }
    let lastCloud = null, lastCeiling = null, lastOptions = null, clearance = null;
    // Sized for livox_scan_node's display_cap (12000 low / 24000 in the high
    // stream profile) with headroom; voxel
    // instances hold near memory (<= SurroundingsMemory.LIMIT) plus live far cells.
    const CLOUD_CAP = 26000, VOXEL_CAP = 28000, FLOOR_CAP = 12000;
    const cloudPositions = new Float32Array(CLOUD_CAP * 3);
    const cloudColors = new Float32Array(CLOUD_CAP * 3);

    let oakPoints, oakGeometry, oakDotMaterial, oakSplatMaterial, lastSplatCloud = null, lastOakCloud = null, lastOakPose = null;
    function oakOnlyEnvironment() {
        return document.getElementById('surroundings-oak-toggle').checked &&
            document.getElementById('surroundings-oak-view').value === 'oak';
    }
    document.getElementById('surroundings-oak-view').addEventListener('change', event => {
        if (event.target.value === 'oak') document.getElementById('surroundings-oak-toggle').checked = true;
    });
    const oakPositions = new Float32Array(12000*3), oakColors = new Float32Array(12000*3);
    function freshOakPose(d, now) {
        const xyz = d.oakCloud;
        const poses = [d.oakPose, ...(d.surroundingsPoses || [])].filter(p => p && now-p.receivedAt < 500);
        poses.sort((a,b) => b.stamp-a.stamp);
        const pose = poses[0];
        const age = xyz && pose ? pose.stamp-xyz.stamp : Infinity;
        return xyz && pose && now-d.oakCloudAt < 750 && age >= -.1 && age < .75 ? pose : null;
    }
    function updateOakCloud(d, now) {
        const enabled = document.getElementById('surroundings-oak-toggle').checked;
        const status = document.getElementById('surroundings-oak-status');
        const xyz = d.oakCloud;
        const pose = enabled && freshOakPose(d, now);
        const fresh = !!pose;
        oakPoints.visible = !!fresh;
        if (!fresh) {
            setText(status, enabled ? 'Waiting for fresh OAK color and pose' : 'Off · gray points mean uncertain color, not gray material.');
            return;
        }
        const splats = document.getElementById('surroundings-oak-render').value === 'splats';
        oakPoints.material = splats ? oakSplatMaterial : oakDotMaterial;
        oakDotMaterial.size = Number(document.getElementById('surroundings-oak-size').value);
        document.getElementById('surroundings-oak-size').disabled = splats;
        const newCloud = xyz !== lastOakCloud;
        const moved = !lastOakPose || pose.x !== lastOakPose.x || pose.y !== lastOakPose.y || pose.yaw !== lastOakPose.yaw;
        setText(status, `OAK color · ${xyz.length/3} ${splats ? 'splats' : 'points'} · gray = uncertain color · display only`);
        if (splats && xyz !== lastSplatCloud) {
            oakGeometry.attributes.splatDiameter.array.set(OakSplats.diameters(xyz,xyz.colors));
            oakGeometry.attributes.splatDiameter.needsUpdate = true;
            lastSplatCloud = xyz;
        }
        if (!newCloud && !moved) return;
        if (moved) {
            const c = Math.cos(pose.yaw), s = Math.sin(pose.yaw);
            // odom -> current robot-relative scene: right, up, -forward.
            // Upload the cloud once; pose updates change only this matrix.
            oakPoints.matrix.set(
                s, -c, 0, -s*pose.x+c*pose.y,
                0,  0, 1, 0,
               -c, -s, 0,  c*pose.x+s*pose.y,
                0,  0, 0, 1);
            oakPoints.matrixWorldNeedsUpdate = true;
        }
        if (newCloud) {
            oakPositions.set(xyz);
            oakColors.set(xyz.colors);
            oakGeometry.setDrawRange(0,xyz.length/3);
            oakGeometry.attributes.position.needsUpdate = true;
            oakGeometry.attributes.color.needsUpdate = true;
        }
        lastOakCloud = xyz; lastOakPose = {x:pose.x,y:pose.y,yaw:pose.yaw};
    }

    function initCloud() {
        oakGeometry = new THREE.BufferGeometry();
        oakGeometry.setAttribute('position', new THREE.BufferAttribute(oakPositions,3));
        oakGeometry.setAttribute('color', new THREE.BufferAttribute(oakColors,3));
        oakGeometry.setAttribute('splatDiameter', new THREE.BufferAttribute(new Float32Array(12000),1));
        oakGeometry.setDrawRange(0,0);
        oakDotMaterial = new THREE.PointsMaterial({size:.025,vertexColors:true});
        oakSplatMaterial = OakSplats.material(THREE);
        oakPoints = new THREE.Points(oakGeometry,oakDotMaterial);
        oakPoints.matrixAutoUpdate=false;
        oakPoints.frustumCulled=false; oakPoints.visible=false; scene.add(oakPoints);
        cloudGeometry = new THREE.BufferGeometry();
        cloudGeometry.setAttribute('position', new THREE.BufferAttribute(cloudPositions, 3));
        cloudGeometry.setAttribute('color', new THREE.BufferAttribute(cloudColors, 3));
        cloudGeometry.setDrawRange(0, 0);
        cloud = new THREE.Points(cloudGeometry, new THREE.PointsMaterial({
            size: 0.035, vertexColors: true, transparent: true, opacity: 0.85
        }));
        cloud.frustumCulled = false;
        fadeOccluders(cloud.material);
        scene.add(cloud);
        const cell = SurroundingsGeometry.CELL;
        voxels = new THREE.InstancedMesh(new THREE.BoxGeometry(cell * .94, cell * .94, cell * .94),
            new THREE.MeshLambertMaterial({ color: 0xffffff }), VOXEL_CAP);
        voxels.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
        // three r128 sizes instanceColor from the CURRENT count on the first
        // setColorAt: called after count = 0 it allocates a zero-length buffer,
        // every colour write is dropped and the voxels render black/white.
        voxels.setColorAt(0, new THREE.Color(0xffffff));
        voxels.frustumCulled = false; voxels.count = 0;
        voxels.geometry.setAttribute('memoryOpacity', new THREE.InstancedBufferAttribute(new Float32Array(VOXEL_CAP).fill(1), 1));
        fadeOccluders(voxels.material, true);
        scene.add(voxels);
        floorTiles = new THREE.InstancedMesh(new THREE.PlaneGeometry(.245, .245),
            new THREE.MeshBasicMaterial({color: 0xffffff, transparent: true, opacity: .5, depthWrite: false}), FLOOR_CAP);
        floorTiles.setColorAt(0, new THREE.Color(0xffffff));   // allocate at full size (see voxels)
        floorTiles.frustumCulled = false; floorTiles.count = 0;
        scene.add(floorTiles);
        const edges = new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1));
        envelope = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: 0x2563eb, transparent: true, opacity: .8 }));
        travelEnvelope = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: 0x64748b, transparent: true, opacity: .4 }));
        gapLine = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xa855f7 }));
        scene.add(envelope, travelEnvelope, gapLine);
    }

    const REALITY_OLD = new THREE.Color();
    const REALITY_CLASS = { wall: 1.2, furniture: 0.25 };   // column-top thresholds (m)
    function realityVoxelColor(color, z, top) {
        if (top >= REALITY_CLASS.wall) {
            // Structure: dark slate body, cyan within 12 cm of the column top.
            color.setHex(top - z < .12 ? 0x67d4f5 : 0x2a3e54);
            color.offsetHSL(0, 0, Math.min(.12, z * .04));
        } else if (top >= REALITY_CLASS.furniture) {
            color.setHex(top - z < .08 ? 0xd7e3f0 : 0x7f93aa);       // furniture, lit top
        } else color.setHex(0xf59e0b);                              // low: trip hazard
    }
    function updateCloud(d, now) {
        const enabled = document.getElementById('surroundings-cloud-toggle').checked && !oakOnlyEnvironment();
        const hideCeiling = document.getElementById('surroundings-ceiling-toggle').checked;
        const fresh = enabled && d.surroundingsCloud && now - d.surroundingsCloudAt < 1000;
        const mode = document.getElementById('surroundings-mode').value;
        const overlay = document.getElementById('surroundings-clearance-toggle').checked;
        const inputHeight = Number(document.getElementById('surroundings-height').value);
        const height = Number.isFinite(inputHeight) ? Math.min(1, Math.max(.2, inputHeight)) : .4;
        const memoryEnabled = document.getElementById('surroundings-memory-toggle').checked;
        const coverage = document.getElementById('surroundings-coverage-toggle').checked;
        // .025 = "2.5 cm near": 2.5 cm cells within NEAR_RADIUS, 5 cm beyond.
        const voxelSize = {'0.025': .025, '0.05': .05}[document.getElementById('surroundings-voxel-size').value] ?? .10;
        const mixed = voxelSize === SurroundingsMemory.NEAR;
        if (surroundingsMemory.setSize(voxelSize)) memoryCloud = null;
        const pose = (d.surroundingsPoses || []).find(p => Math.abs(p.stamp - d.surroundingsCloud?.stamp) < .00001);
        if (memoryReset) { surroundingsMemory.clear(); memoryCloud = null; memoryReset = false; }
        if (fresh && memoryEnabled && pose && memoryCloud !== d.surroundingsCloud) {
            const movers = avatarEntries(d).filter(e => e.category === 'person' || e.category === 'dynamic' || Math.hypot(e.vx || 0, e.vy || 0) > .1)
                .map(e => ({x: e.fwdBase ?? e.z + OAK_MOUNT_X, y: -e.x}));
            for (const r of associationResults) if (r.mode !== "camera only") movers.push({x:r.x,y:r.y});
            surroundingsMemory.ingest(d.surroundingsCloud, pose, movers);
            memoryCloud = d.surroundingsCloud; memoryPose = pose;
        }
        const useMemory = memoryEnabled && pose && memoryCloud === d.surroundingsCloud;
        const structureOn = realityOn && document.getElementById('surroundings-reality-structure')?.checked;
        const yawPoseReady = structureOn && reality?.furnitureYawV2 && !!pose;
        const options = `${rangeM}/${mode}/${voxelSize}/${overlay}/${height}/${useMemory}/${coverage}/${surroundingsMemory.revision}/${realityOn}/${structureOn}/${yawPoseReady}/${liveSurvey?.stable}`;
        floorTiles.visible = !!fresh && coverage && !!useMemory;
        if (!realityOn) floorBase.material.color.setHex(coverage ? 0xd6d9de : 0xf8f9fa);
        cloud.visible = !!fresh && mode === 'raw';
        voxels.visible = !!fresh && mode === 'clean';
        envelope.visible = travelEnvelope.visible = !!fresh && overlay;
        gapLine.visible = false;
        const status = document.getElementById('surroundings-clearance-status');
        const chip = document.getElementById('surroundings-metrics-chip');
        if (!fresh || !overlay) chip.hidden = true;
        if (!fresh) {
            setText(status, oakOnlyEnvironment() ? 'Livox surfaces and clearance hidden for OAK comparison' : 'Clearance unknown — no fresh 3D observations');
            document.getElementById('surroundings-memory-status').textContent = 'Memory hidden — waiting for fresh cloud';
            return false;
        }
        if (lastCloud !== d.surroundingsCloud || lastCeiling !== hideCeiling || lastOptions !== options) {
            clearance = SurroundingsGeometry.analyze(d.surroundingsCloud, height);
            const xyz = d.surroundingsCloud, color = new THREE.Color();
            const riskCells = new Map(clearance.cells.map(c => [`${Math.floor(c.x / .1)},${Math.floor(c.y / .1)},${Math.floor(c.z / .1)}`, c.risk]));
            let n = 0;
            for (let i = 0; i < xyz.length && n < CLOUD_CAP; i += 3) {
                const x = xyz[i], y = xyz[i + 1], z = xyz[i + 2];
                if (![x, y, z].every(Number.isFinite) || z < -0.15 || (hideCeiling && z > 2) || Math.hypot(x, y) > rangeM) continue;
                // base_footprint (forward,left,up) -> scene (right,up,back).
                const k = n * 3;
                cloudPositions[k] = -y; cloudPositions[k + 1] = z; cloudPositions[k + 2] = -x;
                color.setHSL((0.60 - Math.min(3, Math.max(0, z)) * 0.25 + 1) % 1, 0.8, 0.45);
                const risk = riskCells.get(`${Math.floor(x / .1)},${Math.floor(y / .1)},${Math.floor(z / .1)}`);
                if (overlay && risk) color.setHex(risk === 2 ? 0xef4444 : 0xf59e0b);
                cloudColors[k] = color.r; cloudColors[k + 1] = color.g; cloudColors[k + 2] = color.b;
                n++;
            }
            cloudGeometry.setDrawRange(0, n);
            cloudGeometry.attributes.position.needsUpdate = true;
            cloudGeometry.attributes.color.needsUpdate = true;
            const snapshot = useMemory ? surroundingsMemory.snapshot(memoryPose) : null;
            // 2.5 cm mode: memory holds the near field only (see surroundings-memory.js),
            // so cells beyond NEAR_RADIUS come live from this frame at 5 cm.
            const displayCells = mixed
                ? (snapshot ? snapshot.cells.concat(SurroundingsMemory.voxelizeMixed(xyz, {near: false}))
                    : SurroundingsMemory.voxelizeMixed(xyz))
                : (snapshot ? snapshot.cells : SurroundingsMemory.voxelize(xyz, voxelSize));
            const matrix = new THREE.Matrix4();
            let count = 0;
            // Reality view classes each voxel by its column's top (20 cm floor cells):
            // tall = structure (walls, doors, shelves), mid = furniture, low = trip hazard.
            const structToggle = document.getElementById('surroundings-reality-structure');
            const st = realityOn && reality && (!structToggle || structToggle.checked)
                ? reality.analyzeStructure(displayCells,
                    d.oakDetectionsAt && now - d.oakDetectionsAt < 1000 ? d.oakDetections : [], d, state.nav.roomMap, xyz, now, pose,
                    freshOakPose(d, now), avatarEntries(d).filter(e => e.category === 'person')
                        .map(e => ({x:e.fwdBase ?? e.z+OAK_MOUNT_X, y:-e.x})),liveSurvey)
                : null;
            const columnTop = new Map();
            const colKey = c => `${Math.floor(c.x / .2)},${Math.floor(c.y / .2)}`;
            if (realityOn) for (const c of displayCells) {
                if (hideCeiling && c.z > 2) continue;
                const k = colKey(c), top = columnTop.get(k);
                if (top === undefined || c.z > top) columnTop.set(k, c.z);
            }
            for (const c of displayCells) {
                if (count >= VOXEL_CAP) break;
                const size = c.s || voxelSize;
                if (hideCeiling && c.z - size / 2 > 2) continue;
                if (Math.hypot(c.x, c.y) > rangeM) continue;
                if (st && st.hidden(c)) continue;
                matrix.makeScale(size / SurroundingsGeometry.CELL, size / SurroundingsGeometry.CELL, size / SurroundingsGeometry.CELL);
                matrix.setPosition(-c.y, c.z, -c.x);
                voxels.setMatrixAt(count, matrix);
                const risk = !useMemory || c.age < .4 ? riskCells.get(`${Math.floor(c.x / .1)},${Math.floor(c.y / .1)},${Math.floor(c.z / .1)}`) : 0;
                if (overlay && risk) color.setHex(risk === 2 ? 0xef4444 : 0xf59e0b);
                else if (realityOn) realityVoxelColor(color, c.z, columnTop.get(colKey(c)) ?? c.z);
                else color.setHSL((.60 - Math.min(3, Math.max(0, c.z)) * .25 + 1) % 1, .45, .62);
                if (useMemory && (c.age > .5 || !c.confidence)) color.lerp(REALITY_OLD.set(realityOn ? 0x1b2530 : 0xcbd0d7), c.confidence ? Math.min(.85, .35 + c.age / 10) : .8);
                voxels.geometry.attributes.memoryOpacity.array[count] = useMemory
                    ? (c.confidence ? .95 * Math.min(1, Math.max(0, (8 - c.age) / 3)) : .18) : 1;
                voxels.setColorAt(count++, color);
            }
            voxels.count = count; voxels.instanceMatrix.needsUpdate = true;
            voxels.geometry.attributes.memoryOpacity.needsUpdate = true;
            if (voxels.instanceColor) voxels.instanceColor.needsUpdate = true;
            if (snapshot) {
                let n = 0;
                const floorRotation = new THREE.Matrix4().makeRotationY(-memoryPose.yaw)
                    .multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
                for (const tile of snapshot.floor.slice(0, FLOOR_CAP)) {
                    matrix.copy(floorRotation);
                    matrix.setPosition(-tile.y, .008, -tile.x);
                    floorTiles.setMatrixAt(n, matrix);
                    color.setHex(realityOn ? (tile.age < .6 ? 0x173650 : 0x161d26) : tile.age < .6 ? 0x93c5fd : 0xb6bcc7);
                    floorTiles.setColorAt(n++, color);
                }
                floorTiles.count = n; floorTiles.instanceMatrix.needsUpdate = true;
                if (floorTiles.instanceColor) floorTiles.instanceColor.needsUpdate = true;
            } else floorTiles.count = 0;
            document.getElementById('surroundings-memory-status').textContent = useMemory
                ? 'Memory: up to 8 s · solid after 3 observations · muted = older or tentative · blue floor = observed · gray floor = unknown'
                : memoryEnabled ? 'Memory waiting for acquisition-time odometry · live geometry only' : 'Memory off · live geometry only';
            const f = SurroundingsGeometry.FOOTPRINT;
            envelope.scale.set(f.halfWidth * 2, height, f.front + f.rear);
            envelope.position.set(0, height / 2, -(f.front - f.rear) / 2);
            envelope.material.color.setHex(clearance.overlap ? 0xef4444 : 0x2563eb);
            travelEnvelope.scale.set(f.halfWidth * 2, height, f.front + f.rear + 1.5);
            travelEnvelope.position.set(0, height / 2, -(f.front + 1.5 - f.rear) / 2);
            const fmt = v => Number.isFinite(v) ? `${Math.round(v * 100)} cm` : 'unobserved';
            const parts = [`Observed front: ${fmt(clearance.front)}`, `left: ${fmt(clearance.left)}`, `right: ${fmt(clearance.right)}`, `overhead spare: ${fmt(clearance.overhead)}`];
            if (clearance.overlap) parts.unshift('Observed envelope overlap');
            if (clearance.gap) parts.push(`Sampled gap: ${fmt(clearance.gap.width)} (${Math.round(clearance.gap.spare * 100)} cm beyond robot width)`);
            setText(status, overlay ? parts.join(' · ') : 'Clearance overlay off');
            const cm = v => Number.isFinite(v) ? `${Math.round(v * 100)}` : '?';
            chip.textContent = `${clearance.overlap ? 'OVERLAP · ' : ''}F ${cm(clearance.front)} · L ${cm(clearance.left)} · R ${cm(clearance.right)} · up ${cm(clearance.overhead)} cm`
                + (clearance.gap ? ` · gap ${cm(clearance.gap.width)}` : '');
            chip.classList.toggle('overlap', !!clearance.overlap);
            chip.hidden = !overlay;
            if (clearance.gap) {
                const g = clearance.gap;
                gapLine.geometry.setFromPoints([new THREE.Vector3(-g.left, .06, -g.x), new THREE.Vector3(g.right, .06, -g.x)]);
            }
            lastCloud = xyz; lastCeiling = hideCeiling; lastOptions = options;
        }
        if (overlay && clearance.gap) {
            gapLine.visible = true;
        }
        return true;
    }

    function init() {
        container = document.getElementById('scene-view');
        hint = document.getElementById('scene-view-hint');
        if (!container) return;
        if (typeof THREE === 'undefined') return fail('Three.js did not load (CDN blocked?)');
        try {
            renderer = new THREE.WebGLRenderer({ antialias: true });
        } catch (e) {
            return fail('WebGL unavailable: ' + e.message);
        }
        _m = new THREE.Matrix4(); _dir = new THREE.Vector3(); _org = new THREE.Vector3();
        // 1.5x is visually the same as 2x on HiDPI here and draws ~44% fewer pixels.
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
        // A cleared canvas (resize, a skipped or failed frame) shows the clear
        // colour: make it the scene background, not black, so it cannot flash.
        renderer.setClearColor(0xe9ecef, 1);
        renderer.domElement.addEventListener('webglcontextlost', (e) => {
            e.preventDefault();   // lets the browser restore the context
            if (hint) hint.textContent = 'Graphics context lost · restoring';
        });
        // No shadow map: the soft shadows under the robot and wall panels cost a
        // second render pass of the scene every frame. The castShadow flags left
        // on meshes below are inert without it.
        container.appendChild(renderer.domElement);

        scene = new THREE.Scene();
        scene.background = new THREE.Color(0xe9ecef);
        scene.fog = new THREE.Fog(0xe9ecef, 4, 9);

        camera = new THREE.PerspectiveCamera(50, 1, 0.05, 100);
        camera.position.fromArray(VIEWS.chase.pos);
        camera.lookAt(...VIEWS.chase.target);
        initControls();

        scene.add(new THREE.HemisphereLight(0xffffff, 0x9aa3ad, 0.9));
        const sun = new THREE.DirectionalLight(0xffffff, 0.5);
        sun.position.set(2, 6, 3);
        scene.add(sun);

        const floor = new THREE.Mesh(new THREE.PlaneGeometry(44, 44),
            new THREE.MeshLambertMaterial({ color: 0xf8f9fa }));
        floor.rotation.x = -Math.PI / 2;
        floor.receiveShadow = true;
        scene.add(floor);
        floorBase = floor;

        // 1 m range rings
        const ringMats = [];
        for (let r = 1; r <= MAX_RANGE_M; r++) {
            const ringMat = new THREE.MeshBasicMaterial({ color: 0xc5ccd3 });
            ringMats.push(ringMat);
            const ring = new THREE.Mesh(new THREE.RingGeometry(r - 0.008, r + 0.008, 96), ringMat);
            ring.rotation.x = -Math.PI / 2;
            ring.position.y = 0.002;
            ring.visible = r <= rangeM;
            rangeRings.push(ring);
            scene.add(ring);
        }

        // Robot: URDF model baked by src/tools/calibration/build_web_robot_model.py, with a
        // box + blue nose standing in until (or if) it loads.
        const robot = new THREE.Group();
        const body = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.12, 0.30),
            new THREE.MeshLambertMaterial({ color: 0x2b2f36 }));
        body.position.y = 0.08;
        body.castShadow = true;
        const nose = new THREE.Mesh(new THREE.BoxGeometry(0.20, 0.02, 0.05),
            new THREE.MeshLambertMaterial({ color: 0x3b82f6 }));
        nose.position.set(0, 0.15, -0.12);
        robot.add(body, nose);
        scene.add(robot);
        loadRobotModel(robot);

        initWalls();
        initCloud();
        initPersonCloud();
        surveyLayer = window.X3SurveyReplay?.attach(THREE, scene, fadeOccluders);
        if(!surveyLayer)liveSurvey=window.X3LiveSurvey?.attach(THREE,scene,fadeOccluders);
        fadeOccluders(panels.material); fadeOccluders(posts.material);
        if (window.RealityMode) reality = RealityMode.create(THREE, scene, renderer,
            { floor, rings: ringMats, tinted: [panels.material, posts.material] });
        restoreOptions();
        const rangeSelect = document.getElementById('surroundings-range');
        const applyRange = () => {
            rangeM = Number(rangeSelect?.value) || 12;
            rangeRings.forEach((ring, i) => { ring.visible = i + 1 <= rangeM; });
            surroundingsMemory.setRange(rangeM);
            clearBins();
            if (currentView === 'top') setView('top', true);
        };
        rangeSelect?.addEventListener('change', applyRange);
        applyRange();
        document.getElementById('surroundings-memory-reset').addEventListener('click', () => { memoryReset = true; personCloudTracker.clear(); associatedCloud = null; });

        new ResizeObserver(resize).observe(container);
        resize();
        requestAnimationFrame(loop);
        window.X3ReplayHost?.ready({ step: replayStep, reset: replayReset, camera, controls,
            liveSurvey, reality, renderer, scene, voxels, cloud, voxelCount: () => voxels.count });
    }

    // Offline replay (scripts/reality_replay.cjs) feeds recorded frames through
    // the same update path as live data. step() does not render.
    function replayStep(now) {
        const toggle = document.getElementById('surroundings-reality-toggle');
        realityOn = !!(reality && toggle && toggle.checked);
        const d = state.latestData;
        liveSurvey?.update(d, now, realityOn, window.X3ReplayHost.fit);
        return updateCloud(d, now);
    }
    function replayReset() {
        surroundingsMemory.clear(); memoryCloud = memoryPose = null; memoryReset = false;
        lastCloud = lastOptions = null;
        personCloudTracker.clear(); associatedCloud = null;
        liveSurvey?.reset();
        reality?.reset();
    }

    // ---- View: orbit/zoom/pan + Chase and Top presets ---------------------
    // Drag = orbit, wheel/pinch = zoom, right-drag = pan along the floor.
    // Double-click returns to the last preset. Arrow keys are NOT bound
    // (no listenToKeyEvents): the keyboard drives the robot.
    // Positions are in the robot frame (x right, y up, z back), so "forward"
    // stays up the screen in Top view whatever the robot's heading.
    const VIEWS = {
        chase: { pos: [0, 2.4, 2.2], target: [0, 0, -1.6] },
        top:   { pos: [0, 11, -0.49], target: [0, 0, -0.5] },
    };
    const VIEW_KEY = 'x3.surroundingsView';
    let currentView = 'chase';

    function initControls() {
        if (typeof THREE.OrbitControls !== 'function') return;   // static view fallback
        controls = new THREE.OrbitControls(camera, renderer.domElement);
        controls.target.fromArray(VIEWS.chase.target);
        controls.enableDamping = true;
        controls.dampingFactor = 0.12;
        controls.screenSpacePanning = false;          // pan across the floor, not the screen
        controls.minDistance = 0.6;
        controls.maxDistance = 40;
        controls.maxPolarAngle = Math.PI / 2 - 0.05;  // never below the floor
        controls.addEventListener('start', () => { interacting = true; viewTween = null; });
        controls.addEventListener('end', () => { interacting = false; });
        renderer.domElement.addEventListener('dblclick', () => setView(currentView));
        controls.update();
        for (const btn of document.querySelectorAll('[data-scene-view]')) {
            btn.addEventListener('click', () => setView(btn.dataset.sceneView));
        }
        let saved = null;
        try { saved = localStorage.getItem(VIEW_KEY); } catch (e) { /* default view */ }
        if (saved && VIEWS[saved]) setView(saved, true);
        else markView();
    }

    function markView() {
        for (const btn of document.querySelectorAll('[data-scene-view]')) {
            btn.classList.toggle('active', btn.dataset.sceneView === currentView);
        }
    }

    function setView(name, instant = false) {
        let v = VIEWS[name];
        if (!v || !controls) return;
        // Top view climbs in proportion to the view range (11 m up shows about 5 m each way).
        if (name === 'top') v = { pos: [0, 11 * rangeM / 6, -0.49], target: v.target };
        currentView = name;
        try { localStorage.setItem(VIEW_KEY, name); } catch (e) { /* not remembered */ }
        markView();
        const to = { pos: new THREE.Vector3(...v.pos), target: new THREE.Vector3(...v.target) };
        if (instant) {
            camera.position.copy(to.pos); controls.target.copy(to.target); controls.update();
            return;
        }
        viewTween = { from: { pos: camera.position.clone(), target: controls.target.clone() }, to, t0: performance.now() };
    }

    const VIEW_TWEEN_MS = 450;
    function updateView(now) {
        if (!controls) return;
        if (viewTween) {
            const k = Math.min(1, (now - viewTween.t0) / VIEW_TWEEN_MS);
            const e = k * k * (3 - 2 * k);   // smoothstep
            camera.position.lerpVectors(viewTween.from.pos, viewTween.to.pos, e);
            controls.target.lerpVectors(viewTween.from.target, viewTween.to.target, e);
            if (k >= 1) viewTween = null;
        }
        controls.update();
        // Fog follows the zoom: it starts just short of what the camera looks at
        // (4-9 m in the default Chase view), so zooming out or Top view doesn't
        // grey everything out.
        const dist = camera.position.distanceTo(controls.target);
        const wide = rangeM > 6;
        scene.fog.near = wide ? dist + rangeM * .35 : dist - 0.5;
        scene.fog.far = wide ? dist + rangeM + 3 : dist + 4.5;
    }

    // Remember the Layers & metrics panel (open state + inputs) across reloads.
    // Nothing else listens to these inputs; this file reads them every frame.
    const OPTIONS_KEY = 'x3.surroundingsOptions';
    function restoreOptions() {
        const panel = document.getElementById('scene-options');
        if (!panel) return;
        let saved = {};
        try { saved = JSON.parse(localStorage.getItem(OPTIONS_KEY)) || {}; } catch (e) { /* fresh defaults */ }
        const inputs = panel.querySelectorAll('input[id], select[id]');
        for (const el of inputs) {
            if (!(el.id in saved)) continue;
            if (el.type === 'checkbox') el.checked = !!saved[el.id];
            else el.value = saved[el.id];
        }
        if ('open' in saved) panel.open = !!saved.open;
        const save = () => {
            const out = { open: panel.open };
            for (const el of inputs) out[el.id] = el.type === 'checkbox' ? el.checked : el.value;
            try { localStorage.setItem(OPTIONS_KEY, JSON.stringify(out)); } catch (e) { /* storage full/blocked */ }
        };
        panel.addEventListener('change', save);
        panel.addEventListener('toggle', save);
    }

    // URDF frame (x fwd, y left, z up) -> scene (x right, y up, z back)
    const BASE_Z = 0.0815;        // base_joint: base_link above base_footprint
    let tiltNode = null, tiltRest = null, _tq = null;

    function loadRobotModel(placeholder) {
        if (!THREE.GLTFLoader) return;
        const legacy = new URLSearchParams(window.location.search).get('robot') === 'x3';
        const modelUrl = window.X3SurveyReplay?.modelUrl ||
            (legacy ? 'models/x3_robot.glb?v=2' : 'models/x3_v2_robot.glb?v=2');
        new THREE.GLTFLoader().load(modelUrl, (gltf) => {
            const wrap = new THREE.Group();
            wrap.matrixAutoUpdate = false;
            wrap.matrix.set(0, -1, 0, 0,
                            0, 0, 1, 0,
                            -1, 0, 0, 0,
                            0, 0, 0, 1);
            const model = gltf.scene;
            model.position.z = BASE_Z;
            model.traverse((o) => {
                if (o.isMesh) {
                    o.castShadow = true;
                    // trimesh exports a metallic PBR material, which renders
                    // near-black without an environment map
                    o.material.metalness = 0;
                    o.material.roughness = 0.8;
                    o.material.side = THREE.DoubleSide;
                }
                if (o.name === 'tilt') tiltNode = o;
            });
            if (tiltNode) {
                tiltRest = tiltNode.quaternion.clone();
                _tq = new THREE.Quaternion();
            }
            wrap.add(model);
            scene.remove(placeholder);
            scene.add(wrap);
        }, undefined, (e) => console.warn('[scene-view] robot model failed, keeping box:', e));
    }

    // lidar_tilt_joint = radians(readout.tilt.deg), about the joint's +Y
    const _yAxis = { x: 0, y: 1, z: 0 };
    function updateTilt(readout) {
        if (!tiltNode || !readout || !readout.tilt || !isFinite(readout.tilt.deg)) return;
        _tq.setFromAxisAngle(_yAxis, readout.tilt.deg * Math.PI / 180);
        tiltNode.quaternion.copy(tiltRest).multiply(_tq);
    }

    function fail(msg) {
        console.error('[scene-view]', msg);
        container.innerHTML = '<div style="padding:1rem;color:var(--accent-red)">' + msg + '</div>';
    }

    function resize() {
        const w = container.clientWidth, h = container.clientHeight;
        if (!w || !h) return;
        if (renderer.domElement.width === Math.floor(w * renderer.getPixelRatio()) &&
            renderer.domElement.height === Math.floor(h * renderer.getPixelRatio())) return;
        renderer.setSize(w, h, false);   // clears the canvas
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        // Redraw now rather than at the next throttled frame (up to 33 ms of blank).
        try {
            if (surveyLayer?.render) surveyLayer.render(renderer, camera);
            else renderer.render(scene, camera);
        } catch (e) { /* the loop reports errors */ }
    }

    // ---- Wall post-processing (all browser-side) ---------------------------
    // 1. Per-beam smoothing: scan points are binned by laser angle and each bin's
    //    range is low-passed, except on jumps > SMOOTH_JUMP_M so movers stay live.
    //    A bin missed by a scan survives BIN_HOLD_SCANS scans before it drops.
    // 2. Line fitting: angular runs of nearby bins are split (end-point fit) into
    //    straight pieces; long, well-supported pieces become wall panels and the
    //    rest stay as posts (chair legs, clutter).
    const BIN_DEG = 0.5;
    const N_BINS = 360 / BIN_DEG;
    const SMOOTH_ALPHA = 0.35;     // weight of the newest range
    const SMOOTH_JUMP_M = 0.15;
    const BIN_HOLD_SCANS = 2;
    const SPLIT_TOL_M = 0.04;      // max point-to-line deviation inside a panel
    const PANEL_MIN_PTS = 8;
    const PANEL_MIN_LEN_M = 0.35;
    const MAX_PANELS = 400;
    const PANEL_T = 0.04;

    const binRange = new Float32Array(N_BINS);    // 0 = empty
    const binMiss = new Uint8Array(N_BINS);
    const binHit = new Uint8Array(N_BINS);
    let panels, posts, NEAR_COLOR, FAR_COLOR, _c, _q, _s, _p, _up;

    function initWalls() {
        NEAR_COLOR = new THREE.Color(0x8b95a1);
        FAR_COLOR = new THREE.Color(0xd9dee3);
        _c = new THREE.Color(); _q = new THREE.Quaternion(); _s = new THREE.Vector3();
        _p = new THREE.Vector3(); _up = new THREE.Vector3(0, 1, 0);
        const mat = () => new THREE.MeshLambertMaterial({ color: 0xffffff });
        panels = new THREE.InstancedMesh(new THREE.BoxGeometry(1, WALL_H, PANEL_T), mat(), MAX_PANELS);
        posts = new THREE.InstancedMesh(new THREE.BoxGeometry(0.05, WALL_H, 0.05), mat(), MAX_WALL_PTS);
        for (const m of [panels, posts]) {
            m.castShadow = true;
            m.setColorAt(0, NEAR_COLOR);   // allocates instanceColor
            m.count = 0;
            scene.add(m);
        }
    }

    function ingestScan(pts) {
        binHit.fill(0);
        for (let i = 0; i + 1 < pts.length; i += 2) {
            const lx = pts[i], ly = -pts[i + 1];
            if (!isFinite(lx) || !isFinite(ly)) continue;
            const r = Math.hypot(lx, ly);
            if (r > rangeM) continue;
            let a = Math.atan2(ly, lx) * 180 / Math.PI;
            if (a < 0) a += 360;
            const b = Math.min(N_BINS - 1, Math.floor(a / BIN_DEG));
            if (binHit[b]) { binRange[b] = Math.min(binRange[b], r); continue; }
            const old = binRange[b];
            binRange[b] = (old === 0 || Math.abs(r - old) > SMOOTH_JUMP_M)
                ? r : old + SMOOTH_ALPHA * (r - old);
            binHit[b] = 1;
        }
        for (let b = 0; b < N_BINS; b++) {
            if (binHit[b]) binMiss[b] = 0;
            else if (binRange[b] && ++binMiss[b] > BIN_HOLD_SCANS) binRange[b] = 0;
        }
    }

    function clearBins() { binRange.fill(0); binMiss.fill(0); }

    function fadeColor(dist) {
        return _c.copy(NEAR_COLOR).lerp(FAR_COLOR, Math.min(1, dist / rangeM));
    }

    // Scene-frame (x=right, z=-forward) point list from the smoothed bins.
    function binsToPoints() {
        const xs = [], zs = [];
        for (let b = 0; b < N_BINS; b++) {
            const r = binRange[b];
            if (!r) { xs.push(NaN); zs.push(NaN); continue; }
            const a = (b + 0.5) * BIN_DEG * Math.PI / 180;
            const lx = r * Math.cos(a), ly = r * Math.sin(a);
            // laser_link yawed 180 deg: fwd = LASER_X - lx, right = ly
            xs.push(ly); zs.push(-(LASER_X - lx));
        }
        return { xs, zs };
    }

    function rebuildWalls() {
        const { xs, zs } = binsToPoints();
        // Angular runs of spatially-close points
        const runs = [];
        let cur = [];
        for (let i = 0; i < N_BINS; i++) {
            if (isNaN(xs[i])) { if (cur.length) runs.push(cur); cur = []; continue; }
            if (cur.length) {
                const j = cur[cur.length - 1];
                const gap = Math.hypot(xs[i] - xs[j], zs[i] - zs[j]);
                const range = Math.hypot(xs[i], zs[i]);
                if (gap > 0.08 + 0.03 * range) { runs.push(cur); cur = []; }
            }
            cur.push(i);
        }
        if (cur.length) runs.push(cur);

        const pieces = [];
        const split = (idx) => {
            if (idx.length < 3) { pieces.push(idx); return; }
            const a = idx[0], b = idx[idx.length - 1];
            const dx = xs[b] - xs[a], dz = zs[b] - zs[a];
            const len = Math.hypot(dx, dz) || 1e-6;
            let worst = 0, wi = -1;
            for (let k = 1; k < idx.length - 1; k++) {
                const i = idx[k];
                const d = Math.abs((xs[i] - xs[a]) * dz - (zs[i] - zs[a]) * dx) / len;
                if (d > worst) { worst = d; wi = k; }
            }
            if (worst > SPLIT_TOL_M) { split(idx.slice(0, wi + 1)); split(idx.slice(wi)); }
            else pieces.push(idx);
        };
        runs.forEach(split);

        let np = 0, nq = 0;
        for (const idx of pieces) {
            const fit = idx.length >= PANEL_MIN_PTS && fitLine(idx, xs, zs);
            if (fit && fit.len >= PANEL_MIN_LEN_M && np < MAX_PANELS) {
                _p.set(fit.cx, WALL_H / 2, fit.cz);
                _q.setFromAxisAngle(_up, -Math.atan2(fit.dz, fit.dx));
                _s.set(fit.len, 1, 1);
                _m.compose(_p, _q, _s);
                panels.setMatrixAt(np, _m);
                panels.setColorAt(np, fadeColor(Math.hypot(fit.cx, fit.cz)));
                np++;
            } else {
                for (const i of idx) {
                    if (nq >= MAX_WALL_PTS) break;
                    _m.makeTranslation(xs[i], WALL_H / 2, zs[i]);
                    posts.setMatrixAt(nq, _m);
                    posts.setColorAt(nq, fadeColor(Math.hypot(xs[i], zs[i])));
                    nq++;
                }
            }
        }
        panels.count = np; posts.count = nq;
        for (const m of [panels, posts]) {
            m.instanceMatrix.needsUpdate = true;
            if (m.instanceColor) m.instanceColor.needsUpdate = true;
        }
    }

    // Least-squares (PCA) line through the points; the panel spans the
    // projections of the extreme points onto it.
    function fitLine(idx, xs, zs) {
        let mx = 0, mz = 0;
        for (const i of idx) { mx += xs[i]; mz += zs[i]; }
        mx /= idx.length; mz /= idx.length;
        let sxx = 0, szz = 0, sxz = 0;
        for (const i of idx) {
            const x = xs[i] - mx, z = zs[i] - mz;
            sxx += x * x; szz += z * z; sxz += x * z;
        }
        const th = 0.5 * Math.atan2(2 * sxz, sxx - szz);
        const dx = Math.cos(th), dz = Math.sin(th);
        let tmin = Infinity, tmax = -Infinity;
        for (const i of idx) {
            const t = (xs[i] - mx) * dx + (zs[i] - mz) * dz;
            if (t < tmin) tmin = t;
            if (t > tmax) tmax = t;
        }
        const mid = (tmin + tmax) / 2;
        return { cx: mx + dx * mid, cz: mz + dz * mid, dx, dz, len: tmax - tmin };
    }

    function makePerson() {
        const avatar = X3Humanoid.create();
        const prediction = X3Humanoid.create({ ghost: true });
        const group = avatar.group, ghost = prediction.group;
        const arrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, -1), new THREE.Vector3(),
            1, 0xdc2626, 0.15, 0.1);
        scene.add(group, ghost, arrow);
        return { group, ghost, arrow, avatar, prediction, joints: avatar.joints, predictionJoints: prediction.joints };
    }

    function removeTrack(p) {
        scene.remove(p.group, p.ghost, p.arrow);
        // Avatar/mover meshes share geometry/materials; only the per-track
        // ArrowHelper materials are owned here (its geometry is shared too).
        p.arrow.line.material.dispose();
        p.arrow.cone.material.dispose();
    }

    let moverGeom = null, moverMat = null, moverGhostMat = null;
    function makeMover() {
        if (!moverGeom) {
            moverGeom = new THREE.BoxGeometry(0.34, 0.12, 0.34);
            moverGeom.translate(0, 0.06, 0);
            moverMat = new THREE.MeshStandardMaterial({ color: 0xf59e0b, roughness: 0.6 });
            moverGhostMat = new THREE.MeshStandardMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.3 });
        }
        const group = new THREE.Mesh(moverGeom, moverMat);
        const ghost = new THREE.Mesh(moverGeom, moverGhostMat);
        const arrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, -1), new THREE.Vector3(),
            1, 0xdc2626, 0.15, 0.1);
        scene.add(group, ghost, arrow);
        const still = { animate() {} };
        return { group, ghost, arrow, avatar: still, prediction: still };
    }

    // COCO-17 limb endpoints, with confidence checked at both joints.
    const BODY_KPTS = {
        left_upper_arm: [5, 7], left_lower_arm: [7, 9],
        right_upper_arm: [6, 8], right_lower_arm: [8, 10],
        left_thigh: [11, 13], left_shin: [13, 15],
        right_thigh: [12, 14], right_shin: [14, 16],
    };
    const POSE_MATCH_M = 0.8;     // max est <-> OAK person distance (x/z, camera frame)
    const POSE_STALE_MS = 500;

    // Limb directions for one tracked person from the nearest unused OAK pose
    // detection. keypoints_xyz is CAM_A optical (x right, y down, z fwd) ->
    // scene (x, -y, -z). Only directions are used, so the camera height and
    // the shared torso-plane depth drop out.
    function poseDirs(est, dets, used) {
        if (!dets) return null;
        let best = -1, bestD = POSE_MATCH_M;
        dets.forEach((d, i) => {
            if (used.has(i) || d.label !== 'person' || !d.keypoints_xyz || !d.xyz_m) return;
            const dist = Math.hypot(d.xyz_m.x - est.x, d.xyz_m.z - est.z);
            if (dist < bestD) { bestD = dist; best = i; }
        });
        if (best < 0) return null;
        used.add(best);
        const k = dets[best].keypoints_xyz, confidence = dets[best].keypoints, dirs = {};
        function score(i) {
            const c = confidence && confidence[i] && confidence[i][2];
            return k[i] && k[i].every(Number.isFinite) && Number.isFinite(c) ? c : 0;
        }
        for (const [bone, [a, b]] of Object.entries(BODY_KPTS)) {
            const c = Math.min(score(a), score(b));
            if (c < 0.5) continue;
            const v = new THREE.Vector3(k[b][0] - k[a][0], -(k[b][1] - k[a][1]), -(k[b][2] - k[a][2]));
            if (v.lengthSq() > 1e-4) dirs[bone] = { direction: v.normalize(), confidence: c };
        }
        // Torso points down from shoulder midpoint to hip midpoint. The current
        // observations share one depth plane: do not invent forward knee bends.
        const c = Math.min(...[5, 6, 11, 12].map(score));
        if (c >= 0.5) {
            const v = new THREE.Vector3(
                (k[11][0] + k[12][0] - k[5][0] - k[6][0]) / 2,
                -(k[11][1] + k[12][1] - k[5][1] - k[6][1]) / 2,
                -(k[11][2] + k[12][2] - k[5][2] - k[6][2]) / 2);
            if (v.lengthSq() > 0.01) dirs.torso = { direction: v.normalize(), confidence: c };
        }
        if (window.X3PoseRefinement) dirs.facing = window.X3PoseRefinement.facingCue(k, confidence || []);
        return dirs;
    }

    // Avatars follow C3 when it runs: it is corrected for camera latency and
    // uses the fixed preview geometry, one track per person. v3 (the MLP)
    // stays the CBF's input and here only contributes non-person movers.
    // Entries are normalised to v3's shape: x=right, z=forward in the CAMERA
    // frame (poseDirs matches keypoints on that), vx=forward, vy=left.
    const OAK_MOUNT_X = 0.107815;   // oakd_driver.OAK_MOUNT_X, camera ahead of base
    function motionSample(t, key, age) {
        return key !== undefined && key !== null && [t.odom_x, t.odom_y, t.odom_vx, t.odom_vy].every(Number.isFinite)
            ? { key, x: t.odom_x, y: t.odom_y, vx: t.odom_vx, vy: t.odom_vy, age } : null;
    }
    function avatarEntries(d) {
        const out = [];
        if (!d.c3Stats) out.push(...(d.velocityEstimates || []));   // C3 off: v3 as before
        else {
            // Seconds since capture of the current C3 sample, from relative ages
            // only (robot and laptop clocks need not agree).
            const age = (d.c3Stats.diag?.latency_ms_avg ?? 400) / 1000 + (d.c3Stats.packet_age_s || 0) +
                Math.max(0, performance.now() - (d.c3TracksAt || 0)) / 1000;
            for (const t of d.c3Tracks || []) {
                out.push({ motion: motionSample(t, t.state_stamp_s, age), id: 'c3-' + t.id, x: -t.left, z: t.fwd - OAK_MOUNT_X, fwdBase: t.fwd,
                           vx: t.vx, vy: t.vy, category: 'person',
                           horizon: t.predict_s, measured: t.measured,
                           path_rel: t.path_rel, path_sigma: t.path_sigma, path_alts: t.path_alts });
            }
            for (const e of d.velocityEstimates || []) {
                if (e.category === 'dynamic') out.push(Object.assign({}, e, { id: 'v3-' + e.id }));
            }
        }
        // People the front camera does not see (rear/left/right cameras, or lidar-held):
        // confirmed lidar person tracks get an avatar too, unless a front avatar already
        // stands within 0.7 m.  Same (fwd, left) robot frame as C3.
        const lidarFresh = d.lidarPersonsAt && performance.now() - d.lidarPersonsAt < 1000;
        for (const t of lidarFresh ? (d.lidarPersons || []) : []) {
            if (!t.confirmed || !isFinite(t.fwd) || !isFinite(t.left)) continue;
            if (out.some(e => e.category === 'person' &&
                    Math.hypot((e.fwdBase ?? e.z + OAK_MOUNT_X) - t.fwd, -e.x - t.left) < 0.7)) continue;
            out.push({ motion: motionSample(t, t.stamp, 0.15), id: 'lp-' + t.id, x: -t.left, z: t.fwd - OAK_MOUNT_X, fwdBase: t.fwd,
                       vx: t.vx || 0, vy: t.vy || 0, category: 'person', measured: true,
                       camera: t.camera_id,
                       path_rel: t.path_rel, path_sigma: t.path_sigma, path_alts: t.path_alts });
        }
        return out;
    }

    // Travel is only a heading cue after sustained displacement. Instantaneous
    // tracker velocity can spike when someone raises a knee or changes posture.
    function updateHeading(p, right, fwd, speed, dt, facing = null) {
        const step = Number.isFinite(dt) ? Math.max(0, Math.min(dt, 0.1)) : 0;
        if (!p.heading) p.heading = { x: right, z: fwd, age: 0, target: p.group.rotation.y };
        const h = p.heading;
        h.bodyHold = Math.max(0, (h.bodyHold || 0) - step);
        if (facing && Number.isFinite(facing.yaw) && facing.confidence >= 0.75) {
            h.bodyAge = h.bodyCandidate === facing.yaw ? (h.bodyAge || 0) + step : 0;
            h.bodyCandidate = facing.yaw;
            if (h.bodyAge >= 0.6) {
                h.target = facing.yaw; h.bodyHold = 0.8;
            }
        } else { h.bodyAge = 0; h.bodyCandidate = null; }
        if (speed < 0.25) {
            h.x = right; h.z = fwd; h.age = 0;
        } else {
            h.age += step;
            const dx = right - h.x, dz = fwd - h.z;
            if (h.age >= 0.35 && Math.hypot(dx, dz) >= 0.18) {
                if (!h.bodyHold) h.target = Math.atan2(-dx, dz);
                h.x = right; h.z = fwd; h.age = 0;
            }
        }
        const delta = Math.atan2(Math.sin(h.target - p.group.rotation.y),
            Math.cos(h.target - p.group.rotation.y));
        p.group.rotation.y += delta * (1 - Math.exp(-step / 0.25));
    }

    let contactRobotPose = null, robotContactHold = 0.3;
    function updatePeople(estimates, dt) {
        const seen = new Set();
        const d = state.latestData;
        const dets = d.oakDetectionsAt && performance.now() - d.oakDetectionsAt < POSE_STALE_MS
            ? d.oakDetections : null;
        const used = new Set();
        const rp = d.robotPose;
        const validRobotPose = rp && [rp.x, rp.y, rp.theta].every(Number.isFinite);
        robotContactHold = Math.max(0, robotContactHold - Math.max(0, Math.min(dt || 0, 0.1)));
        if (validRobotPose) {
            // robotPose x/y arrive in cm. Do not pin feet in the moving robot frame.
            if (!contactRobotPose || Math.hypot(rp.x-contactRobotPose.x, rp.y-contactRobotPose.y) > 0.1 ||
                Math.abs(Math.atan2(Math.sin(rp.theta-contactRobotPose.theta), Math.cos(rp.theta-contactRobotPose.theta))) > 0.002) {
                robotContactHold = 0.3;
                contactRobotPose = { x: rp.x, y: rp.y, theta: rp.theta };
            }
        } else { robotContactHold = 0.3; contactRobotPose = null; }
        const facingToggle = document.getElementById('body-facing-toggle');
        const bodyFacing = facingToggle && facingToggle.checked;
        for (const est of estimates || []) {
            // Scene origin is the robot base; C3 gives base-frame forward directly.
            let fwd = est.fwdBase !== undefined ? est.fwdBase : est.z, right = est.x;
            if (!isFinite(fwd) || !isFinite(right)) continue;
            // Static depth blobs (furniture, door frames) are already drawn by
            // the /scan walls. People get an avatar, confirmed non-person
            // movers ("dynamic", e.g. the Roomba) an amber box. A null
            // category means no live detector, so draw as a person as before.
            if (est.category === 'static') continue;
            const kind = est.category === 'dynamic' ? 'dynamic' : 'person';
            seen.add(est.id);
            let p = people.get(est.id);
            if (p && p.kind !== kind) { removeTrack(p); p = null; }
            if (!p) {
                p = kind === 'dynamic' ? makeMover() : makePerson();
                p.kind = kind;
                people.set(est.id, p);
            }
            p.missingFor = 0;
            p.group.visible = true;
            // Smoothed placement. est itself stays raw: pose matching uses it.
            let drawnSpeed = null;
            if (SMOOTH_PEOPLE && kind === 'person' && est.motion && validRobotPose) {
                p.follower = p.follower || new X3PersonMotion.Follower();
                const drawn = p.follower.step(est.motion, dt);
                const rel = X3PersonMotion.toRobot({ x: rp.x / 100, y: rp.y / 100, theta: rp.theta }, drawn.x, drawn.y);
                fwd = rel.fwd; right = -rel.left; drawnSpeed = drawn.speed;
            } else p.follower = null;
            p.group.position.set(right, 0, -fwd);

            // vx=forward, vy=left (CBF convention) -> scene (x=-vy, z=-vx)
            const sx = -(est.vy || 0), sz = -(est.vx || 0);
            const speed = Math.hypot(sx, sz);
            const moving = speed > 0.15;
            const bodyPose = kind === 'person' ? poseDirs(est, dets, used) : null;
            // Set heading before world-space pose fitting, including on turns.
            if (!bodyFacing && p.heading) p.heading.bodyHold = 0;
            updateHeading(p, right, fwd, speed, dt, bodyFacing && bodyPose ? bodyPose.facing : null);
            p.avatar.animate(drawnSpeed ?? speed, dt);
            if (p.avatar.pose) p.avatar.pose(bodyPose, dt, { contacts: robotContactHold === 0 && est.measured !== false });
            p.ghost.rotation.y = p.group.rotation.y;
            const horizon = est.horizon || GHOST_S;
            p.ghost.position.set(right + sx * horizon, 0, -fwd + sz * horizon);
            p.prediction.animate(drawnSpeed ?? speed, dt);
            if (p.prediction.pose) p.prediction.pose(bodyPose, dt);
            p.vel = { sx, sz };
            // Server-predicted path (X3_PERSON_PATH): offsets [dfwd, dleft] from this person.
            p.pathRel = Array.isArray(est.path_rel) ? est.path_rel : null;
            p.pathSigma = est.path_sigma || null;
            p.pathAlts = est.path_alts || null;
            // Reality view draws its own intent trail in place of the arrow/ghost.
            p.ghost.visible = moving && !realityOn;
            p.arrow.visible = moving && !realityOn;
            if (moving) {
                // Arrow follows velocity; body retains its filtered travel heading.
                _org.set(right, kind === 'dynamic' ? 0.3 : 1.3, -fwd);
                _dir.set(sx, 0, sz).normalize();
                p.arrow.position.copy(_org);
                p.arrow.setDirection(_dir);
                p.arrow.setLength(Math.max(0.3, speed * horizon), 0.15, 0.1);
            }
        }
        for (const [id, p] of people) {
            if (seen.has(id)) continue;
            // Brief same-ID dropouts must not erase facing/pose history.
            p.missingFor = (p.missingFor || 0) + Math.max(0, Math.min(dt || 0, 0.1));
            p.group.visible = p.ghost.visible = p.arrow.visible = false;
            if (p.missingFor < 0.75) continue;
            removeTrack(p);
            people.delete(id);
        }
    }

    const footMarkers = new Map();
    let footGeom, footMat, footArrow;
    function updateFootDiagnostic() {
        const d = state.latestData;
        const toggle = document.getElementById('foot-diagnostic-toggle');
        const status = document.getElementById('foot-diagnostic-status');
        const reportedAge = d.footDiagnostic ? (d.footDiagnostic.capture_age_s || 0) + (d.footDiagnostic.update_age_s || 0) : 0;
        const fresh = d.footDiagnosticAt && performance.now()-d.footDiagnosticAt + reportedAge*1000 < 650;
        const diag = fresh ? d.footDiagnostic : null;
        const show = toggle && toggle.checked;
        const seen = new Set();
        if (!footGeom) {
            footGeom = new THREE.RingGeometry(0.85, 1, 32);
            footGeom.rotateX(-Math.PI/2);
            footMat = new THREE.MeshBasicMaterial({color:0xd946ef,transparent:true,opacity:0.8,side:THREE.DoubleSide});
            footArrow = new THREE.ArrowHelper(new THREE.Vector3(0,0,-1),new THREE.Vector3(0,.42,0),1,0xd946ef,.12,.08);
            scene.add(footArrow);
        }
        for (const f of show && diag ? diag.feet || [] : []) {
            if (![f.fwd,f.left,f.radius_m,f.sigma_m].every(Number.isFinite)) continue;
            seen.add(f.id);
            let marker = footMarkers.get(f.id);
            if (!marker) { marker = new THREE.Mesh(footGeom,footMat); scene.add(marker); footMarkers.set(f.id,marker); }
            // Foot extent + uncertainty, excluding robot radius. Camera/base -> scene.
            marker.position.set(-f.left,.018,-f.fwd);
            marker.scale.setScalar(f.radius_m+2*f.sigma_m);
        }
        for (const [id,m] of footMarkers) if (!seen.has(id)) { scene.remove(m); footMarkers.delete(id); }
        const shadow = diag && diag.shadow;
        const v = shadow && shadow.velocity;
        const speed = v && Math.hypot(v.fwd,v.left);
        footArrow.visible = !!(show && Number.isFinite(speed) && speed > .005);
        if (footArrow.visible) {
            footArrow.setDirection(new THREE.Vector3(-v.left,0,-v.fwd).normalize());
            // Two seconds of suggested travel, with a small visible minimum.
            footArrow.setLength(Math.max(.35,2*speed),.10,.06);
        }
        if (status) {
            status.style.display = show ? '' : 'none';
            if (!diag) status.textContent = 'Foot diagnostic: waiting/stale · motors unchanged';
            else if (diag.status !== 'ok') status.textContent = `Foot diagnostic: ${diag.status} · motors unchanged`;
            else {
                const n = (diag.feet || []).length;
                const reason = Object.entries(diag.rejected || {}).map(([k,v]) => `${k}: ${v}`).join(', ');
                const suggestion = v ? `would move ${speed.toFixed(2)} m/s` : (shadow ? shadow.status : 'unavailable');
                const visibility = (diag.rejected || {}).ankle_not_visible;
                status.textContent = n
                    ? `${n} MAGENTA foot regions · ${suggestion} · feet only, motors unchanged`
                    : (visibility ? 'No foot markers: ankle confidence too low or ankles missing'
                                  : 'No foot markers: no usable foot depth');
                if (!n && reason) status.textContent += ` · ${reason}`;
                if (!n) status.textContent += ' · cyan rings belong to person tracking';
            }
        }
    }

    function makeC3() {
        if (!c3RingGeom) {
            c3RingGeom = new THREE.RingGeometry(0.9, 1.0, 40);
            c3RingGeom.rotateX(-Math.PI / 2);
            c3Mat = new THREE.MeshBasicMaterial({ color: 0x0891b2, side: THREE.DoubleSide });
            c3PredMat = new THREE.MeshBasicMaterial({ color: 0x0891b2, transparent: true,
                opacity: 0.45, side: THREE.DoubleSide });
        }
        const now = new THREE.Mesh(c3RingGeom, c3Mat);
        const pred = new THREE.Mesh(c3RingGeom, c3PredMat);
        const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(
            [new THREE.Vector3(), new THREE.Vector3()]), new THREE.LineBasicMaterial({ color: 0x0891b2 }));
        scene.add(now, pred, line);
        return { now, pred, line };
    }

    function updateC3(tracks) {
        const seen = new Set();
        for (const t of tracks || []) {
            if (!isFinite(t.fwd) || !isFinite(t.left)) continue;
            seen.add(t.id);
            let c = c3.get(t.id);
            if (!c) { c = makeC3(); c3.set(t.id, c); }
            // Robot frame (fwd, left) -> scene (x = -left, z = -fwd); 1 cm up to avoid z-fighting.
            const x = -t.left, z = -t.fwd;
            const px = x - t.vy * t.predict_s, pz = z - t.vx * t.predict_s;
            c.now.position.set(x, 0.01, z);
            c.now.scale.setScalar(Math.max(0.15, 2 * t.pos_sigma_m));
            c.now.material = t.measured ? c3Mat : c3PredMat;   // coasting = faded
            c.pred.position.set(px, 0.01, pz);
            c.pred.scale.setScalar(Math.max(0.15, 2 * t.pred_sigma_m));
            const pos = c.line.geometry.attributes.position;
            pos.setXYZ(0, x, 0.02, z); pos.setXYZ(1, px, 0.02, pz);
            pos.needsUpdate = true;
        }
        for (const [id, c] of c3) {
            if (seen.has(id)) continue;
            scene.remove(c.now, c.pred, c.line);
            c.line.geometry.dispose(); c.line.material.dispose();
            c3.delete(id);
        }
    }

    function updateLidarPersons(tracks, stats) {
        const toggle = document.getElementById('lidar-person-toggle');
        const status = document.getElementById('lidar-person-status');
        const show = !toggle || toggle.checked;
        const seen = new Set();
        for (const t of show ? (tracks || []) : []) {
            if (!isFinite(t.fwd) || !isFinite(t.left)) continue;
            seen.add(t.id);
            let m = lidarPersons.get(t.id);
            if (!m) {
                const mat = new THREE.MeshBasicMaterial({ color: 0x16a34a, transparent: true, side: THREE.DoubleSide, depthWrite: false });
                const ring = new THREE.Mesh(new THREE.RingGeometry(0.93, 1.0, 48), mat);
                ring.rotation.x = -Math.PI / 2;
                const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(
                    [new THREE.Vector3(), new THREE.Vector3()]), new THREE.LineBasicMaterial({ color: 0x16a34a }));
                scene.add(ring, line);
                m = { ring, line, mat };
                lidarPersons.set(t.id, m);
            }
            const color = LIDAR_PERSON_COLORS[t.mode] ?? 0x9ca3af;
            m.mat.color.setHex(color); m.line.material.color.setHex(color);
            m.mat.opacity = t.confirmed ? 0.3 + 0.6 * t.confidence : 0.25;
            // Robot frame (fwd, left) -> scene (x = -left, z = -fwd), 2 cm up (C3 rings sit at 1 cm).
            const x = -t.left, z = -t.fwd;
            m.ring.position.set(x, 0.02, z);
            m.ring.scale.setScalar(Math.max(0.2, Math.min(0.8, 2 * t.pos_sigma_m)) + 0.05);
            const pos = m.line.geometry.attributes.position;   // 0.5 s of velocity
            pos.setXYZ(0, x, 0.03, z); pos.setXYZ(1, x - t.vy * 0.5, 0.03, z - t.vx * 0.5);
            pos.needsUpdate = true;
        }
        for (const [id, m] of lidarPersons) {
            if (seen.has(id)) continue;
            scene.remove(m.ring, m.line);
            m.ring.geometry.dispose(); m.mat.dispose(); m.line.geometry.dispose(); m.line.material.dispose();
            lidarPersons.delete(id);
        }
        if (status) {
            if (!show) status.textContent = 'Lidar-held people off';
            else if (!stats) status.textContent = 'Lidar-held people: server tracker not running';
            else {
                const list = (tracks || []).filter(t => t.confirmed).map(t =>
                    `${t.id} (cam ${t.camera_id}${t.camera_ids > 1 ? ', ' + t.camera_ids + ' ids' : ''}): ${t.mode} · ${t.fwd.toFixed(1)} m · conf ${t.confidence.toFixed(2)}`);
                status.textContent = (list.length ? list.join(' | ') : 'Lidar-held people: none confirmed') +
                    ` · births ${stats.births}, re-linked ${stats.relinked}, held ${stats.lidar_held_s.toFixed(1)} s`;
            }
        }
    }

    // Keep /scan subscribed while this view is on screen, independent of the
    // Sweep tab's Lidar toggle; release it again when hidden unless that toggle wants it.
    function syncScanSubscription(visible) {
        if (typeof foxgloveResubscribe !== 'function') return;
        for (const topic of ['/surroundings/points', '/surroundings/pose']) {
            if (visible && !oakOnlyEnvironment() && document.getElementById('surroundings-cloud-toggle').checked) foxgloveResubscribe(topic);
            else foxgloveUnsubscribe(topic);
        }
        const oakEnabled = visible && (document.getElementById('surroundings-oak-toggle').checked ||
            (realityOn && document.getElementById('surroundings-reality-structure').checked &&
             document.getElementById('surroundings-cloud-toggle').checked));
        for (const topic of ['/surroundings/oak/points', '/surroundings/oak/pose']) {
            if (oakEnabled) foxgloveResubscribe(topic); else foxgloveUnsubscribe(topic);
        }
        if (!oakEnabled) { state.latestData.oakCloud=null; state.latestData.oakPose=null; }
        if (visible) foxgloveResubscribe('/scan');
        else if (!state.lidarEnabled) foxgloveUnsubscribe('/scan');
    }

    document.addEventListener('visibilitychange', () => {
        if (document.hidden) syncScanSubscription(false);
    });
    window.addEventListener('pagehide', () => syncScanSubscription(false));

    // The camera is fixed and the data arrives at <= 10 Hz (cloud) / 15 Hz (people),
    // so drawing at the monitor's 60-144 Hz only burns GPU and main-thread time that
    // the camera feed decode and the WebSocket handlers need.
    const RENDER_FPS = 30;
    let wasVisible = null;
    let previousFrameAt = performance.now();
    function loop() {
        requestAnimationFrame(loop);
        if (window.X3ReplayHost?.paused) return;   // frame-time measurements own the renderer
        const now = performance.now();
        // Full frame rate while the user is dragging or a view change is
        // animating, so orbiting doesn't feel stepped.
        const animating = interacting || viewTween;
        if (!animating && now - previousFrameAt < 1000 / RENDER_FPS - 2) return;
        const dt = (now - previousFrameAt) / 1000;
        previousFrameAt = now;
        // Data ages on the recording's clock in replay, on the wall clock live.
        const clock = window.X3ReplayHost ? window.X3ReplayHost.now : now;
        const visible = !document.hidden && !!container.offsetParent;
        if (visible !== wasVisible || visible) syncScanSubscription(visible);
        wasVisible = visible;
        if (!visible) return;   // Drive tab hidden: skip rendering
        const d = state.latestData;
        try {
        surveyLayer?.update(clock, rangeM);
        if (d.lidarPoints !== lastPts) {
            lastPts = d.lidarPoints; lastPtsAt = clock;
            if (lastPts) { ingestScan(lastPts); rebuildWalls(); }
        }
        const realityToggle = document.getElementById('surroundings-reality-toggle');
        realityOn = !!(reality && realityToggle && realityToggle.checked);
        liveSurvey?.update(d,clock,realityOn,window.X3ReplayHost?.fit);
        updatePersonCloud(d, clock);
        const cloudFresh = updateCloud(d, clock);
        updateOakCloud(d, clock);
        panels.visible = posts.visible = !cloudFresh && !oakOnlyEnvironment();
        const scanFresh = lastPts && clock - lastPtsAt < SCAN_STALE_MS;
        if (!scanFresh && (panels.count || posts.count)) {
            clearBins(); panels.count = 0; posts.count = 0;
        }
        const avatars = avatarEntries(d);
        updatePeople(avatars, dt);
        const uncertaintyToggle = document.getElementById('person-uncertainty-toggle');
        updateC3(!uncertaintyToggle || uncertaintyToggle.checked ? d.c3Tracks : []);
        const lidarFresh = d.lidarPersonsAt && clock - d.lidarPersonsAt < 1000;
        updateLidarPersons(lidarFresh ? d.lidarPersons : [], d.lidarPersonStats);
        updateFootDiagnostic();
        updateTilt(d.readout);
        if (reality) {
            const persons = [];
            for (const p of people.values()) {
                if (p.kind !== 'person' || !p.group.visible) continue;
                const entry = { x: p.group.position.x, z: p.group.position.z,
                                sx: p.vel ? p.vel.sx : 0, sz: p.vel ? p.vel.sz : 0 };
                if (CURVED_INTENT && p.pathRel && p.pathRel.length >= 3) {
                    // base offsets (fwd, left) -> scene (x = -left, z = -fwd), anchored at the avatar
                    const toScene = rel => RealityMode.relToScene(entry.x, entry.z, rel);
                    entry.path = toScene(p.pathRel);
                    entry.curved = true;
                    entry.sigma = p.pathSigma;
                    entry.alts = (p.pathAlts || []).map(toScene);
                }
                persons.push(entry);
            }
            const structToggle = document.getElementById('surroundings-reality-structure');
            reality.update(realityOn, d, state.nav, clock, persons,
                !structToggle || structToggle.checked);
        }
        if (hint) {
            const msgs = [];
            if (oakOnlyEnvironment()) msgs.push('OAK-only environment · lidar surfaces hidden');
            else if (cloudFresh) msgs.push(`Live 3D · ${document.getElementById("surroundings-mode").value === "clean" ? voxels.count + " voxels" : cloudGeometry.drawRange.count + " points"}`);
            else if (document.getElementById('surroundings-cloud-toggle').checked) msgs.push('3D unavailable/stale · 2D fallback');
            if (!scanFresh && !cloudFresh) msgs.push('No lidar scan');
            if (!avatars.length) msgs.push('No people tracked');
            const persons = [...people.values()].filter(p => p.kind === 'person' && p.group.visible);
            const partial = persons.filter(p => !(p.group.userData.poseConfidence >= 0.75)).length;
            if (persons.length) msgs.push(partial
                ? `Pose uncertain: ${partial}/${persons.length} · hidden joints use animation`
                : 'Leg pose observed · depth approximated');
            if (document.getElementById('body-facing-toggle') && document.getElementById('body-facing-toggle').checked) msgs.push('Facing estimate enabled');
            if (SMOOTH_PEOPLE) msgs.push('Smoothed motion');
            if (d.c3Stats) msgs.push(`C3 ${d.c3Tracks.length} trk · ${d.c3Stats.hz} Hz · ${d.c3Stats.update_ms_avg} ms`);
            setText(hint, msgs.join(' · '));
        }
        updateView(now);
        fadeUniforms.camera.value.copy(camera.position);
        if (surveyLayer?.render) surveyLayer.render(renderer, camera);
        else renderer.render(scene, camera);
        } catch (e) {
            if (hint) hint.textContent = 'Render error: ' + e.message;
        }
    }

    function safeInit() {
        try { init(); } catch (e) { fail('Init failed: ' + e.message); }
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', safeInit);
    else safeInit();
})();
