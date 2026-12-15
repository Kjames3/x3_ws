// Node 24. Read closed ROS2 SQLite segments and build a self-contained replay.
const fs = require('node:fs'), path = require('node:path');
const {DatabaseSync} = require('node:sqlite');
const web = path.resolve(__dirname,'../src/web');
const read = file => fs.readFileSync(path.join(web,file),'utf8');
const T = require(path.join(web,'vendor/three/three.min.js'));
const bag = path.resolve(process.argv[2] || 'artifacts/master_lab/manual01');
const dir = bag+'_map';
const reference=process.argv[3] ? path.resolve(process.argv[3]) : dir;
const cross=reference!==dir;
const fit=cross && process.argv[4]!=='--same-session' ?
    JSON.parse(fs.readFileSync(process.argv[4] || 'alignment.json','utf8')) : null;
if(fit && (fit.source!==path.basename(reference) || fit.target!==path.basename(dir) ||
    !Number.isFinite(fit.yaw_rad) || fit.xy_m?.length!==2 || !fit.xy_m.every(Number.isFinite)))
    throw Error('Expected alignment from reference map to recording map');
if(cross && !fit && process.argv[4]!=='--same-session')throw Error('Missing map alignment');
if (!fs.existsSync(path.join(bag,'metadata.yaml'))) throw Error('Close recording before replay');
const meta = JSON.parse(fs.readFileSync(path.join(dir,'summary.json')));
if (path.basename(meta.bag)!==path.basename(bag)) throw Error('Survey mismatch');

// CDR alignment is relative to the end of the four-byte encapsulation.
function sensorMount(b) {
    let k=8;
    function string(){
        k=(k+3)&~3;
        const n=b.readUInt32LE(k); k+=4+n;
        return b.toString('utf8',k-n,k-1);
    }
    const transforms=new Map();
    for(let i=0;i<b.readUInt32LE(4);i++){
        k=((k+3)&~3)+8;
        const parent=string(), child=string();
        k=4+Math.ceil((k-4)/8)*8;
        const a=Array.from({length:7},()=>{const v=b.readDoubleLE(k);k+=8;return v});
        const matrix=new T.Matrix4().makeRotationFromQuaternion(new T.Quaternion(...a.slice(3)));
        matrix.setPosition(...a.slice(0,3));
        transforms.set(child,{parent,matrix});
    }
    const mount=new T.Matrix4();
    let id='livox_frame';
    for(let depth=0;id!=='base_footprint';depth++){
        if(depth>10 || !transforms.has(id))throw Error('Invalid sensor TF');
        const t=transforms.get(id);
        mount.premultiply(t.matrix); id=t.parent;
    }
    return mount;
}

const count=3000, frames=[], chunks=[];
const poses=fs.readFileSync(path.join(dir,'poses.csv'),'utf8').trim().split(/\r?\n/).slice(1)
    .map(line=>line.split(',').map(Number));
const byTime=new Map(poses.map(row=>[Math.round(row[0]*1000),row]));
let mount, previous=-Infinity;
const v=new T.Vector3();
const files=fs.readdirSync(bag).filter(f=>f.endsWith('.db3')).sort((a,b)=>a.localeCompare(b,'en',{numeric:true}));
for(const file of files){
    const db=new DatabaseSync(path.join(bag,file),{readOnly:true});
    const query=db.prepare('SELECT data FROM messages WHERE topic_id=(SELECT id FROM topics WHERE name=?) ORDER BY id');
    if(!mount) mount=sensorMount(Buffer.from(query.get('/tf_static').data));
    for(const {data} of query.iterate('/livox/lidar')){
        const b=Buffer.from(data.buffer,data.byteOffset,data.byteLength);
        const mid=b.readInt32LE(4)+b.readUInt32LE(8)*1e-9+.05;
        const pose=byTime.get(Math.round(mid*1000));
        if(!pose || mid-previous<.24)continue;
        const n=b.readUInt32LE(44);
        if(b.toString('utf8',16,27)!=='livox_frame' || b.length!==47+n*20)
            throw Error('Unexpected Livox CustomMsg layout');
        const points=new Int16Array(count*3);
        let used=0;
        for(let i=0;i<n && used<count;i++){
            const offset=52+20*((i*7919)%n);
            v.set(b.readFloatLE(offset),b.readFloatLE(offset+4),b.readFloatLE(offset+8));
            if(!(v.lengthSq()>.32**2 && v.lengthSq()<144))continue;
            v.applyMatrix4(mount);
            if(v.z<.06 || v.z>2.15)continue;
            v.multiplyScalar(1000).round().toArray(points,3*used++);
        }
        if(!used)continue;
        for(let i=used;i<count;i++)points.copyWithin(i*3,(i%used)*3,(i%used)*3+3);
        frames.push([+(mid-poses[0][0]).toFixed(3),...pose.slice(1)]);
        chunks.push(Buffer.from(points.buffer)); previous=mid;
    }
    db.close();
}
if(!frames.length)throw Error('No matching survey poses');
const detector=require('./survey_objects.cjs');
const groups=cross ? detector.evidence(detector.compare(reference,dir,fit),frames,chunks,mount.elements.slice(12,15)) : null;
const annotations=path.join(dir,'object_labels.json');
if(groups && fs.existsSync(annotations)){
    const labels=JSON.parse(fs.readFileSync(annotations,'utf8'));
    if(labels.reference===path.basename(reference))detector.annotate(groups,labels.entries);
}
const ply=fs.readFileSync(path.join(reference,'display/lab.ply'));
const cos=Math.cos(fit?.yaw_rad??0),sin=Math.sin(fit?.yaw_rad??0);
const start=ply.indexOf('end_header\n')+11;
if(start<11 || (ply.length-start)%12)throw Error('Expected binary XYZ PLY');
const cells=new Set(), map=[], floor=new Map();
for(let i=start;i<ply.length;i+=12){
    const a=ply.readFloatLE(i),b=ply.readFloatLE(i+4),z=ply.readFloatLE(i+8);
    const x=cos*a-sin*b+(fit?.xy_m[0]??0),y=sin*a+cos*b+(fit?.xy_m[1]??0);
    if(Math.max(Math.abs(x),Math.abs(y))>32.76)throw Error('Map exceeds replay coordinate range');
    if(Math.abs(z)<.045){
        const tile=[Math.floor(x/.15),Math.floor(y/.15)].join(',');
        floor.set(tile,(floor.get(tile)||0)+1);
    }
    if(z<.06 || z>2.15)continue;
    const key=(Math.floor(x/.045)*2000+Math.floor(y/.045))*100+Math.floor(z/.045);
    if(cells.has(key))continue;
    cells.add(key);
    map.push(Math.round(x*1000),Math.round(y*1000),Math.round(z*1000));
}
const changes=require('./lab_surfaces.cjs').differences(map,frames,
    chunks.map(b=>new Int16Array(b.buffer,b.byteOffset,b.length/2)),cross?floor:null);
let updated=null;
if(groups){
    const {map:clean,...summary}=detector.displayCopy(groups,map);
    groups.display=summary;
    const report=JSON.stringify(groups,(k,v)=>['votes','points'].includes(k)?undefined:v,2);
    fs.writeFileSync(path.join(dir,'objects.json'),report);
    detector.inspector(dir,groups,map,summary);
    if(summary.links.length)updated={map:Buffer.from(new Int16Array(clean).buffer).toString('base64'),
        surfaces:require('./lab_surfaces.cjs').surfaces(clean,floor)};
}
const data={
    cross,updated,
    objects:groups?[...groups.before,...groups.after].map(({id,label,shape,origin,size,yaw,time})=>
        ({id,shape:label||shape,origin,size,yaw,time})):[],
    changes:changes.map(row=>Array.from(row.keys()).filter(i=>row[i])),
    surfaces:require('./lab_surfaces.cjs').surfaces(map,floor),
    frames,count,scans:Buffer.concat(chunks).toString('base64'),
    map:Buffer.from(new Int16Array(map).buffer).toString('base64'),
    modelUrl:'data:model/gltf-binary;base64,'+fs.readFileSync(path.join(web,'models/x3_v2_robot.glb')).toString('base64')
};
const gui=read('GUI.html');
const output=cross?'comparison':'surroundings';
function fitted({kind,boxes}){
    return {kind,boxes:boxes.filter(b=>b[6]===2||b[6]===3)};
}
fs.writeFileSync(path.join(dir,output+'.survey.json'),JSON.stringify({
    format:'x3-survey-1',reference:data.map,updated:updated?.map,objects:data.objects,
    landmarks:cross?undefined:require('./lab_landmarks.cjs').exportFor(dir),
    fitted:fitted(data.surfaces),updatedFitted:updated?fitted(updated.surfaces):undefined
}));
const options=gui.slice(gui.indexOf('<div id="surroundings-metrics-chip"'),gui.indexOf('</details>',gui.indexOf('<div id="surroundings-metrics-chip"'))+10);
const scripts=['vendor/three/three.min.js','vendor/three/OrbitControls.js','vendor/three/GLTFLoader.js',
    'surroundings-geometry.js','surroundings-memory.js','person-cloud-tracker.js','oak-splats.js','survey-layer.js','survey-styles.js'];
const js=name=>'<script>'+read(name).replace(/<\/script/gi,'<\\/script')+'</script>';
const html=fs.readFileSync(path.join(__dirname,'lab_surroundings.html'),'utf8')
    .replace('<!-- options -->',()=>options)
    .replace('<!-- modules -->',()=>scripts.map(js).join('\n')+'<script>const survey='+JSON.stringify(data)+'</script>')
    .replace('<!-- scene -->',()=>js('scene-view.js'));
fs.writeFileSync(path.join(dir,output+'.html'),html);
const {planes,furniture}=data.surfaces;
fs.writeFileSync(path.join(dir,output+'.json'),JSON.stringify({
    recording:path.basename(bag),reference:path.basename(reference),fit,planes,furniture,
    frames:frames.length,discrepancies:data.changes.flatMap((row,i)=>row.length?
        [{time:frames[i][0],count:row.length}]:[])
},null,2));
console.log({frames:frames.length,points:map.length/3,seconds:frames.at(-1)[0],flagged:data.changes.filter(a=>a.length).length,
    patches:data.surfaces.patches,tiles:[2,3,4].map(k=>data.surfaces.boxes.filter(b=>b[6]===k).length)});
