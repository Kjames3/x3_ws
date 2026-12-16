// Server side of the furniture review page: proposals from the recorded drives,
// and saving the approved ones as a new survey version.
const fs=require('node:fs'),path=require('node:path');
const {analyseDrive,report,readDrive}=require('./landmark_changes.cjs');
const {refine}=require('./landmark_refine.cjs');
const versions=require('./survey_versions.cjs');
const {decode}=globalThis.X3LiveSurvey;

const cache=new Map();
function propose(landmarks,map,files){
    const drives=files.map(f=>({name:path.basename(f,'.ndjson'),...readDrive(f)}));
    const changes=report(landmarks,drives.map(d=>({name:d.name,...analyseDrive(landmarks,d.rows,d.live)})),map);
    const statuses=new Map(changes.overall.map(e=>[e.id,e.status]));
    const fits=drives.length===2?refine(landmarks,statuses,drives.map(d=>d.rows)):[];
    const used=changes.drives.map(d=>({name:d.name,usable:d.usable,frames:d.frames}));
    const items=changes.overall.map(e=>{
        const m=landmarks.find(m=>m.id===e.id),fit=fits.find(f=>f.id===e.id);
        const seen=changes.drives.map(d=>{
            const {status,confidence,full,partial,through,destinations}=d.landmarks.find(x=>x.id===e.id);
            return {drive:d.name,status,confidence,full,partial,through,destinations};
        });
        const out={id:e.id,source:e.source,kind:e.kind,status:e.status,drives:seen,change:null};
        if(e.status==='likely absent')out.change={action:'remove',id:e.id};
        else if(e.status==='possibly moved'){
            const to=seen.find(d=>d.destinations?.length).destinations[0];
            out.change={action:'move',id:e.id,to:{x:to.x,y:to.y,yaw:m.yaw}};
        }else if(fit?.decision==='propose'){
            out.change={action:'move',id:e.id,to:fit.fit};
            out.fit={axes:fit.axes,yaw:fit.yaw};
        }
        return out;
    });
    return {items,drives:used};
}
function load(dir,name,analyse){
    const file=path.join(dir,name),text=fs.readFileSync(file,'utf8');
    const {landmarks,map}=decode(text);
    if(!landmarks)throw Error('This survey has no saved landmarks. Pick one that does.');
    const sha256=versions.hash(fs.readFileSync(file));
    const files=fs.readdirSync(dir)
        .filter(f=>/^drive-\d+\.ndjson$/.test(f))
        .sort().slice(-2).map(f=>path.join(dir,f));
    const key=[sha256,...files.map(f=>f+fs.statSync(f).mtimeMs)].join('|');
    if(analyse)return {file,sha256,landmarks,map,...analyse()}; // tests
    if(!cache.has(key))cache.set(key,files.length?propose(landmarks,map,files):{items:[],drives:[]});
    return {file,sha256,landmarks,map,...cache.get(key)};
}
function describe(dir,name){
    const {file,sha256,landmarks,map,items,drives}=load(dir,name);
    const points=[];
    for(let i=0;i<map.length;i+=12)if(map[i+2]>200&&map[i+2]<1400)points.push(map[i],map[i+1]);
    const data=JSON.parse(fs.readFileSync(file,'utf8'));
    return {name,sha256,landmarks,points,drives,
        items:items.map(e=>e.change?.action==='remove'?
            {...e,surfaces:versions.boxesOf(data,landmarks.find(m=>m.id===e.id),landmarks.filter(m=>m.id!==e.id)).length}:e),
        history:versions.history(file)};
}
// approve: the proposed changes exactly as the reviewer saw them. Each must still
// be what the analysis proposes, and its evidence is taken from here.
function save(dir,{name,sha256,approve=[],add=[]},analyse){
    const state=load(dir,name,analyse);
    if(state.sha256!==sha256)throw Error('The survey has changed since this page loaded. Reload and review it again.');
    const changes=approve.map(seen=>{
        const e=state.items.find(e=>e.id===seen?.id);
        if(!e?.change||JSON.stringify(e.change)!==JSON.stringify(seen))
            throw Error('The proposals have changed since this page loaded. Reload and review them again.');
        const {change,...evidence}=e;
        return {...change,evidence:{...evidence,recordings:state.drives.map(d=>d.name)}};
    });
    for(const landmark of add)changes.push({action:'add',landmark,evidence:{entered:'by hand in the review page'}});
    return versions.apply(state.file,sha256,changes);
}
function restore(dir,{name,target}){return versions.restore(path.join(dir,name),target)}
module.exports={describe,save,restore};
