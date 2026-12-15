// Survey-local identities. The map frame is the original master, never odometry.
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const hash=data=>crypto.createHash('sha256').update(data).digest('hex');
function reviewHash(dir){
    const file=path.join(dir,'furniture-review.json');
    return fs.existsSync(file)?hash(fs.readFileSync(file)):null;
}
function read(dir,survey){
    const file=path.join(dir,'furniture-landmarks.json');
    if(!fs.existsSync(file))return null;
    const saved=JSON.parse(fs.readFileSync(file));
    if(saved.format!=='x3-landmarks-1'||saved.survey!==survey)
        throw Error('Landmarks belong to another master. Archive the old registry before replacing the map.');
    return saved;
}
function build(models,survey,previous,eligible,measured){
    const accepted=models.filter(eligible),old=previous?.items||[];
    if(previous&&previous.survey!==survey)throw Error('Wrong survey');
    const ids=new Set();
    const items=accepted.map(m=>{
        // Small fit changes retain identity. Reject competing assignments.
        const close=old.filter(o=>o.kind===m.kind&&Math.hypot(o.x-m.x,o.y-m.y)<.12&&Math.abs(o.seat-m.seat)<.08);
        if(close.length>1)throw Error('Ambiguous landmark '+m.id);
        const key=hash(JSON.stringify([m.kind,...[m.x,m.y,m.seat].map(v=>Math.round(v*1000))])).slice(0,12);
        const id=close[0]?.id||'lm-'+survey.slice(0,12)+'-'+key;
        if(ids.has(id))throw Error('Duplicate landmark '+id);
        ids.add(id);
        const {kind,x,y,yaw,L,D,H,seat}=m;
        const shape={kind,x,y,yaw,L,D,H,seat};
        const unchanged=close[0]&&Object.keys(shape).every(k=>shape[k]===close[0][k]);
        return {id,source:m.id,...shape,
            matches:measured?(m.matches||0):(unchanged?close[0].matches:null)};
    });
    const deferred=models.filter(m=>!eligible(m)).map(m=>({source:m.id,kind:m.kind,
        status:m.review?.status||'uncertain',count:m.review?.count,reason:m.review?.note||m.issues.join(', ')}));
    for(const m of models)for(const n of m.nearby||[])
        deferred.push({source:m.id,key:n.key,kind:n.kind,status:'unlocated'});
    return {format:'x3-landmarks-1',survey,items,deferred};
}
function save(dir,models,survey,eligible,measured){
    const previous=read(dir,survey),review=reviewHash(dir);
    const registry=build(models,survey,previous,eligible,measured);
    registry.review=review;
    const file=path.join(dir,'furniture-landmarks.json');
    fs.writeFileSync(file+'.tmp',JSON.stringify(registry,null,2));
    fs.renameSync(file+'.tmp',file);
    return registry;
}
function exportFor(dir){
    if(!fs.existsSync(path.join(dir,'furniture-landmarks.json')))return;
    const survey=hash(fs.readFileSync(path.join(dir,'lab.ply')));
    const registry=read(dir,survey);
    if(registry.review!==reviewHash(dir))throw Error('Review changed. Rebuild furniture before exporting.');
    return {survey,items:registry.items};
}
module.exports={build,save,exportFor};
