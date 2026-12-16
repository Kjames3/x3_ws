// Replay server: recorded scans arrive unmodified, and only listed files are served.
const assert=require('node:assert/strict'),fs=require('node:fs'),os=require('node:os'),path=require('node:path');
const {spawn}=require('node:child_process');
const dir=fs.mkdtempSync(path.join(os.tmpdir(),'x3-replay-'));
const scans=[[1.25,-2.5,.7,3.1,0,.2],[.1,.2,.3]].map(a=>new Float32Array(a));
fs.writeFileSync(path.join(dir,'drive-1.ndjson'),scans.map((s,i)=>JSON.stringify({
    pose:{stamp:10+i,x:i,y:0,yaw:.5},received:11000+i,corrected:i?null:{x:1,y:2,yaw:3,score:.9},
    scan:Buffer.from(s.buffer).toString('base64')})).join('\n')+'\n{"cut off');
fs.writeFileSync(path.join(dir,'a.survey.json'),'{"ok":1}');
fs.writeFileSync(path.join(dir,'private.json'),'no');
const port=20000+Math.floor(Math.random()*20000);
const server=spawn(process.execPath,[path.resolve(__dirname,'../../scripts/reality_replay.cjs'),dir,'--port',String(port)],
    {stdio:['ignore','pipe','ignore']});
const get=p=>fetch(`http://127.0.0.1:${port}${p}`);
server.stdout.once('data',async()=>{
    try{
        assert.deepEqual(await (await get('/api/list')).json(),{drives:['drive-1.ndjson'],surveys:['a.survey.json']});
        const frames=await (await get('/api/frames?name=drive-1.ndjson')).json();
        assert.equal(frames.length,2,'a truncated last line is skipped');
        assert.deepEqual(frames.map(f=>[f.stamp,f.offset,f.length,f.received]),[[10,0,6,11000],[11,6,3,11001]]);
        assert.deepEqual(frames.map(f=>f.fit),[{x:1,y:2,yaw:3,score:.9},null]);
        const bytes=await (await get('/api/scans?name=drive-1.ndjson')).arrayBuffer();
        assert.deepEqual(new Float32Array(bytes),new Float32Array([...scans[0],...scans[1]]));
        assert.equal(await (await get('/api/survey?name=a.survey.json')).text(),'{"ok":1}');
        for(const p of ['/api/survey?name=private.json','/api/survey?name=../a.survey.json',
            '/api/scans?name=../drive-1.ndjson','/web/..%2f..%2fCLAUDE.md','/web/%2e%2e%5c%2e%2e%5cCLAUDE.md'])
            assert.equal((await get(p)).status,404,p);
        const view=await (await get('/view')).text();
        assert(view.includes('/web/scene-view.js')&&view.includes('id="scene-options"'));
        assert(!view.includes('/web/main.js'),'the replay must not load the robot connection');
        // Saving is same-origin only, and only for listed surveys.
        const post=(origin,body)=>fetch(`http://127.0.0.1:${port}/api/save`,{method:'POST',
            headers:{'Content-Type':'application/json',...(origin&&{Origin:origin})},body:JSON.stringify(body)});
        assert.equal((await post(null,{name:'a.survey.json'})).status,403);
        assert.equal((await post('http://example.com',{name:'a.survey.json'})).status,403);
        assert.equal((await post(`http://127.0.0.1:${port}`,{name:'../a.survey.json'})).status,400);
        assert.deepEqual(fs.readdirSync(dir).sort(),['a.survey.json','drive-1.ndjson','private.json']);
        console.log('reality replay checks passed');
    }catch(e){console.error(e);process.exitCode=1}
    finally{server.kill();fs.rmSync(dir,{recursive:true,force:true})}
});
