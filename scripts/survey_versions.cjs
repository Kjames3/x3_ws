// Versioned landmark edits for a saved survey.
//
// A version is a new, ordinary x3-survey-1 file next to its parent:
//   room.survey.json -> room.v1.survey.json -> room.v2.survey.json
// Only landmarks.items changes, plus a `revision` block with the parent's hash,
// the approved changes and their evidence, and the saved-surface boxes to hide.
// The scan (reference), fitted surfaces and objects are copied unmodified, no
// existing file is ever written, and a rollback is itself a new version.
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
require('../src/web/survey-live.js');
const {decode}=globalThis.X3LiveSurvey;
const hash=data=>crypto.createHash('sha256').update(data).digest('hex');
const clone=v=>JSON.parse(JSON.stringify(v));

function family(file){
    const dir=path.dirname(path.resolve(file)),base=path.basename(file).replace(/(\.v\d+)?\.survey\.json$/,'');
    const versions=[];
    for(const name of fs.readdirSync(dir)){
        if(name===base+'.survey.json')versions.push({version:0,name});
        else if(name.startsWith(base+'.v')){
            const m=/^(\d+)\.survey\.json$/.exec(name.slice(base.length+2));
            if(m)versions.push({version:Number(m[1]),name});
        }
    }
    return {dir,base,versions:versions.sort((a,b)=>a.version-b.version)};
}
function open(file){
    const bytes=fs.readFileSync(file),text=bytes.toString('utf8');
    if(!decode(text).landmarks)throw Error('This survey has no saved landmarks');
    return {sha256:hash(bytes),data:JSON.parse(text)};
}
function history(file){
    const f=family(file);
    return f.versions.map(v=>{
        const {sha256,data}=open(path.join(f.dir,v.name)),r=data.revision;
        return {...v,sha256,created:r?.created||null,parent:r?.parent||null,
            changes:r?.changes||[],landmarks:data.landmarks.items.length};
    });
}

// Furniture-role surface boxes on this landmark. A box within 5 cm of another
// landmark stays, since it may be the edge of a touching table.
function boxesOf(data,m,others){
    const inside=(m,x,y,margin)=>{
        const c=Math.cos(m.yaw),s=Math.sin(m.yaw),dx=x-m.x,dy=y-m.y;
        return Math.abs(c*dx+s*dy)<=m.L/2+margin&&Math.abs(c*dy-s*dx)<=m.D/2+margin;
    };
    const out=[];
    (data.fitted?.boxes||[]).forEach(([x,y,z,,,,role],i)=>{
        x/=1000;y/=1000;z/=1000;
        if(role===3&&z<m.H+.1&&inside(m,x,y,.08)&&!others.some(o=>inside(o,x,y,.05)))out.push(i);
    });
    return out;
}

function edit(data,changes,used){
    const out=clone(data),items=out.landmarks.items,prefix='lm-'+out.landmarks.survey.slice(0,12)+'-';
    const hide=new Set(data.revision?.hideBoxes||[]),record=[],touched=new Set();
    const find=id=>{
        const i=items.findIndex(m=>m.id===id);
        if(i<0)throw Error('Unknown landmark '+id);
        if(touched.has(id))throw Error('More than one change for '+id);
        touched.add(id);
        return i;
    };
    for(const c of changes){
        const evidence=c.evidence??null;
        if(c.action==='move'){
            const m=items[find(c.id)],before=clone(m);
            const {x,y,yaw}=c.to||{};
            if(![x,y,yaw].every(Number.isFinite))throw Error('A move needs x, y and yaw');
            Object.assign(m,{x,y,yaw});
            record.push({action:'move',id:m.id,source:m.source,before,after:clone(m),evidence});
        }else if(c.action==='remove'){
            const [before]=items.splice(find(c.id),1);
            const boxes=boxesOf(out,before,items).filter(i=>!hide.has(i));
            boxes.forEach(i=>hide.add(i));
            record.push({action:'remove',id:before.id,source:before.source,before,hiddenBoxes:boxes,evidence});
        }else if(c.action==='add'){
            const {kind,x,y,yaw,L,D,H,seat}=c.landmark||{};
            if(!['table','chair'].includes(kind))throw Error('An addition must be a table or a chair');
            let id;
            do id=prefix+crypto.randomBytes(6).toString('hex');while(used.ids.has(id));
            const letter=kind==='table'?'T':'C';
            // After the highest label ever used; gaps may belong to pieces left out of the survey.
            const n=1+Math.max(0,...[...used.sources].filter(s=>s[0]===letter).map(s=>Number(s.slice(1))));
            const m={id,source:letter+n,kind,x,y,yaw,L,D,H,seat,matches:null};
            used.ids.add(id);used.sources.add(m.source);
            items.push(m);
            record.push({action:'add',id,source:m.source,after:clone(m),evidence});
        }else throw Error('Unknown action '+c.action);
    }
    return {out,record,hide:[...hide].sort((a,b)=>a-b)};
}

// Every ID and label any version has ever held, so neither is reused.
function usedIn(f){
    const used={ids:new Set(),sources:new Set()};
    for(const v of f.versions){
        const {data}=open(path.join(f.dir,v.name));
        for(const m of data.landmarks.items){used.ids.add(m.id);used.sources.add(m.source)}
        for(const c of data.revision?.changes||[])for(const m of [c.before,c.after])
            if(m){used.ids.add(m.id);used.sources.add(m.source)}
    }
    return used;
}
function write(f,parent,out,record,hide){
    const version=f.versions[f.versions.length-1].version+1,name=`${f.base}.v${version}.survey.json`;
    out.revision={format:'x3-survey-revision-1',version,created:new Date().toISOString(),
        parent,hideBoxes:hide,changes:record};
    const text=JSON.stringify(out);
    decode(text); // Nothing is saved that the GUI could not open.
    // wx: fail instead of replacing a file that already exists.
    fs.writeFileSync(path.join(f.dir,name),text,{flag:'wx'});
    return {name,version,changes:record};
}

// expected: sha256 of the parent as it was when the changes were reviewed.
function apply(file,expected,changes){
    if(!Array.isArray(changes)||!changes.length)throw Error('No approved changes to save');
    const {sha256,data}=open(file);
    if(sha256!==expected)throw Error('The survey has changed since these changes were reviewed. Review it again.');
    const f=family(file),{out,record,hide}=edit(data,changes,usedIn(f));
    return write(f,{file:path.basename(file),sha256},out,record,hide);
}
// Make a new version whose furniture equals that of an earlier one.
function restore(file,target){
    const f=family(file),entry=f.versions.find(v=>v.name===target);
    if(!entry)throw Error(target+' is not a version of this survey');
    const from=open(path.join(f.dir,target)),current=open(file);
    if(from.data.reference!==current.data.reference||from.data.landmarks.survey!==current.data.landmarks.survey)
        throw Error(target+' belongs to a different scan');
    const out=clone(from.data);
    return write(f,{file:path.basename(file),sha256:current.sha256},out,
        [{action:'restore',from:{file:target,sha256:from.sha256}}],from.data.revision?.hideBoxes||[]);
}
module.exports={family,history,apply,restore,boxesOf,hash};
