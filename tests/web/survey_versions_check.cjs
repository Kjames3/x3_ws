// Reviewed landmark edits: only approved items change, nothing is overwritten, rollback is exact.
const assert=require('node:assert/strict'),fs=require('node:fs'),os=require('node:os'),path=require('node:path');
const {apply,restore,history,hash}=require('../../scripts/survey_versions.cjs');
const {decode}=globalThis.X3LiveSurvey;
const dir=fs.mkdtempSync(path.join(os.tmpdir(),'x3-versions-'));
const file=name=>path.join(dir,name),read=name=>JSON.parse(fs.readFileSync(file(name))),sha=name=>hash(fs.readFileSync(file(name)));
const prefix='lm-abcdefabcdef-';
const item=(n,source,kind,x,extra={})=>({id:prefix+String(n).repeat(12),source,kind,x,y:0,yaw:0,
    L:kind==='table'?1.2:.5,D:kind==='table'?.7:.5,H:kind==='table'?.7:1,seat:kind==='table'?.7:.42,matches:5,...extra});
const table=item(1,'T1','table',-2,{parts:{legs:[[.5,.3]]}}),chair=item(2,'C1','chair',2);
const root={format:'x3-survey-1',reference:Buffer.from(new Int16Array([0,0,700,2000,0,420]).buffer).toString('base64'),
    objects:[],landmarks:{survey:'abcdefabcdef'.padEnd(64,'0'),items:[table,chair]},
    fitted:{kind:Buffer.from([3,3]).toString('base64'),boxes:[
        [2000,0,420,400,400,50,3,0],   // chair seat
        [-2000,0,700,1200,700,50,3,0], // table top
        [2000,0,420,400,400,50,2,0],   // a wall box in the same place
        [2000,0,2000,400,400,50,3,0],  // above the chair
    ]}};
try{
    fs.writeFileSync(file('room.survey.json'),JSON.stringify(root));
    const master=sha('room.survey.json');
    const move={action:'move',id:table.id,to:{x:-2.02,y:.01,yaw:.02},evidence:{drives:2}};

    const v1=apply(file('room.survey.json'),master,[move]);
    assert.equal(v1.name,'room.v1.survey.json');
    let d=read(v1.name);
    assert.deepEqual(d.landmarks.items,[{...table,x:-2.02,y:.01,yaw:.02},chair],'a move keeps the ID and measured parts');
    for(const key of ['reference','fitted','objects'])assert.deepEqual(d[key],root[key]);
    assert.equal(d.landmarks.survey,root.landmarks.survey);
    assert.deepEqual(d.revision.parent,{file:'room.survey.json',sha256:master});
    assert.deepEqual(d.revision.changes[0].before,table);
    assert.deepEqual(d.revision.changes[0].evidence,{drives:2});

    const v2=apply(file(v1.name),sha(v1.name),[{action:'remove',id:chair.id}]);
    d=read(v2.name);
    assert.deepEqual(d.landmarks.items.map(m=>m.id),[table.id]);
    assert.deepEqual(d.revision.hideBoxes,[0],'only the removed chair’s own furniture surface is hidden');
    assert.deepEqual(d.fitted,root.fitted,'hidden surfaces stay in the file');
    assert.equal(decode(fs.readFileSync(file(v2.name),'utf8')).fitted.boxes.length,3);
    assert.equal(decode(fs.readFileSync(file(v1.name),'utf8')).fitted.boxes.length,4);

    const added={kind:'chair',x:0,y:1,yaw:0,L:.5,D:.5,H:1,seat:.42};
    const v3=apply(file(v2.name),sha(v2.name),[{action:'add',landmark:added}]);
    d=read(v3.name);
    const fresh=d.landmarks.items[1];
    assert.match(fresh.id,/^lm-abcdefabcdef-[a-f0-9]{12}$/);
    assert.notEqual(fresh.id,chair.id);
    assert.equal(fresh.source,'C2','a retired label is not reused');
    assert.deepEqual(d.revision.hideBoxes,[0],'earlier removals stay hidden');

    const v4=restore(file(v3.name),'room.survey.json');
    d=read(v4.name);
    assert.deepEqual(d.landmarks,root.landmarks,'rollback reproduces the original furniture');
    assert.deepEqual(d.revision.hideBoxes,[]);
    assert.equal(d.revision.changes[0].from.sha256,master);
    assert.deepEqual(read(restore(file(v4.name),v2.name).name).revision.hideBoxes,[0]);
    assert.deepEqual(history(file('room.survey.json')).map(v=>v.version),[0,1,2,3,4,5]);

    const count=fs.readdirSync(dir).length;
    const refuse=(changes,message,parent='room.survey.json',expected=sha(parent))=>
        assert.throws(()=>apply(file(parent),expected,changes),message);
    refuse([move],/changed since/,'room.survey.json','0'.repeat(64));
    refuse([],/No approved/);
    refuse([{action:'remove',id:prefix+'9'.repeat(12)}],/Unknown landmark/);
    refuse([move,{action:'remove',id:table.id}],/More than one change/);
    refuse([{action:'move',id:table.id,to:{x:1}}],/needs x, y and yaw/);
    refuse([{action:'add',landmark:{...added,L:-1}}],/Invalid furniture landmark/);
    refuse([move,{action:'explode',id:chair.id}],/Unknown action/);
    assert.throws(()=>restore(file('room.survey.json'),'../room.survey.json'),/not a version/);
    assert.equal(fs.readdirSync(dir).length,count,'a refused save leaves no file behind');
    assert.equal(sha('room.survey.json'),master,'the original is never modified');
    assert.throws(()=>decode(JSON.stringify({...root,revision:{hideBoxes:[99]}})),/Invalid hidden surfaces/);

    // The review server saves only the proposal that was on screen.
    const review=require('../../scripts/survey_review.cjs');
    const analyse=()=>({drives:[],items:[{id:table.id,source:'T1',change:move.id&&{action:'move',id:table.id,to:move.to}}]});
    const ask=change=>review.save(dir,{name:'room.survey.json',sha256:master,approve:[change]},analyse);
    assert.throws(()=>ask({action:'move',id:table.id,to:{...move.to,x:9}}),/proposals have changed/);
    assert.throws(()=>ask({action:'remove',id:table.id}),/proposals have changed/);
    assert.throws(()=>ask({action:'remove',id:chair.id}),/proposals have changed/);
    assert.equal(fs.readdirSync(dir).length,count);
    assert.equal(ask(analyse().items[0].change).changes[0].action,'move');

    // A surface at the edge of a touching table is left alone.
    const {boxesOf}=require('../../scripts/survey_versions.cjs');
    const left={x:0,y:0,yaw:0,L:1,D:1,H:.7},right={...left,x:1.02};
    const touching={fitted:{boxes:[[300,0,700,100,100,30,3,0],[510,0,700,100,100,30,3,0]]}};
    assert.deepEqual(boxesOf(touching,left,[right]),[0]);
    console.log('survey version checks passed');
}finally{fs.rmSync(dir,{recursive:true,force:true})}
