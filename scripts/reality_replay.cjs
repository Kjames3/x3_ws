#!/usr/bin/env node
// Offline Reality view for recorded drives. No robot connection.
//   node scripts/reality_replay.cjs [recordings-dir] [--port 8137]
// Open http://127.0.0.1:8137. Lists drive-*.ndjson in the directory (default
// artifacts/master_lab) and every *.survey.json under it.
// http://127.0.0.1:8137/review reviews furniture changes and saves them as new
// survey versions. That is the only thing here that writes files.
const fs=require('node:fs'),path=require('node:path'),http=require('node:http');
const args=process.argv.slice(2),at=args.indexOf('--port');
const port=at<0?8137:Number(args.splice(at,2)[1]);
const review=require('./survey_review.cjs');
const root=path.resolve(__dirname,'..'),web=path.join(root,'src/web');
const dir=path.resolve(args[0]||path.join(root,'artifacts/master_lab'));
if(!fs.existsSync(dir)){console.error('No recordings directory at '+dir);process.exit(2)}

function surveys(){
    return fs.readdirSync(dir,{recursive:true}).filter(f=>f.endsWith('.survey.json'))
        .map(f=>f.split(path.sep).join('/')).sort();
}
function drives(){
    return fs.readdirSync(dir).filter(f=>/^drive-\d+\.ndjson$/.test(f)).sort();
}
// Scans stay exactly as recorded (Float32), concatenated. Frames carry offsets.
let cached={name:null};
function load(name){
    if(cached.name===name)return cached;
    const file=fs.readFileSync(path.join(dir,name)),frames=[],scans=[];
    let start=0,offset=0;
    while(start<file.length){
        let end=file.indexOf(10,start);
        if(end<0)end=file.length;
        if(end>start){
            let r=null;
            try{r=JSON.parse(file.toString('utf8',start,end))}catch{console.warn(name+': skipped an unreadable line')}
            if(r?.pose&&r.scan){
                const scan=Buffer.from(r.scan,'base64');
                frames.push({...r.pose,received:r.received,fit:r.corrected||null,oak:r.oak||null,offset,length:scan.length/4});
                scans.push(scan);offset+=scan.length/4;
            }
        }
        start=end+1;
    }
    cached={name,frames,scans:Buffer.concat(scans)};
    return cached;
}
function viewPage(){
    const gui=fs.readFileSync(path.join(web,'GUI.html'),'utf8');
    const from=gui.indexOf('<div id="surroundings-metrics-chip"');
    const options=gui.slice(from,gui.indexOf('</details>',from)+10);
    const scripts=[...gui.matchAll(/<script src="([^"?]+)[^"]*"><\/script>/g)].map(m=>m[1])
        .filter(s=>!/^(main|dashboard|log-console|mobile|motion)\.js$/.test(s));
    return `<!doctype html><meta charset="utf-8"><base href="/web/"><title>Replay view</title>
<style>html,body{margin:0;height:100%;overflow:hidden;background:#0b0f14}
#scene-view{position:absolute;inset:0}#scene-view canvas{width:100%;height:100%;display:block}
.replay-hidden{display:none}</style>
<div id="scene-view"></div>
<div class="replay-hidden"><span id="scene-view-hint"></span><button data-scene-view="chase"></button><button data-scene-view="top"></button>${options}</div>
<script>
// Defaults only, so saved GUI preferences cannot change what a replay shows.
Storage.prototype.getItem=()=>null;Storage.prototype.setItem=()=>{};
window.state={latestData:{},nav:{}};
window.X3ReplayHost={now:0,fit:null,ready(api){window.sceneApi=api}};
</script>
${scripts.map(s=>`<script src="/web/${s}"></script>`).join('\n')}
<script src="/replay/view.js"></script>`;
}
const types={'.html':'text/html','.js':'text/javascript','.json':'application/json','.glb':'model/gltf-binary','.css':'text/css'};
function send(res,body,type){res.writeHead(200,{'Content-Type':type,'Cache-Control':'no-store'});res.end(body)}
function sendFile(res,file){send(res,fs.readFileSync(file),types[path.extname(file)]||'application/octet-stream')}
function post(req,res,action){
    let body='';
    req.on('data',chunk=>{body+=chunk;if(body.length>1e5)req.destroy()});
    req.on('end',()=>{
        try{
            const input=JSON.parse(body);
            if(!surveys().includes(input.name))throw Error('Unknown survey');
            send(res,JSON.stringify(action(dir,input)),'application/json');
        }catch(e){res.writeHead(400);res.end(String(e.message))}
    });
}
const server=http.createServer((req,res)=>{
    try{
        // Other web pages must not reach this server, by rebinding or by cross-site POST.
        const host=req.headers.host,local=['127.0.0.1:'+port,'localhost:'+port].includes(host);
        if(!local||req.method!=='GET'&&req.headers.origin!=='http://'+host){res.writeHead(403);return res.end('Forbidden')}
        const url=new URL(req.url,'http://localhost'),p=decodeURIComponent(url.pathname);
        const name=url.searchParams.get('name');
        if(p==='/')return sendFile(res,path.join(__dirname,'reality_replay.html'));
        if(p==='/review')return sendFile(res,path.join(__dirname,'survey_review.html'));
        if(req.method==='POST'&&p==='/api/save')return post(req,res,review.save);
        if(req.method==='POST'&&p==='/api/restore')return post(req,res,review.restore);
        if(p==='/api/review'&&surveys().includes(name)){
            try{return send(res,JSON.stringify(review.describe(dir,name)),'application/json')}
            catch(e){res.writeHead(400);return res.end(String(e.message))}
        }
        if(p==='/replay/view.js')return sendFile(res,path.join(__dirname,'reality_replay_view.js'));
        if(p==='/view')return send(res,viewPage(),'text/html');
        if(p==='/api/list')return send(res,JSON.stringify({drives:drives(),surveys:surveys()}),'application/json');
        if(p==='/api/frames'&&drives().includes(name))return send(res,JSON.stringify(load(name).frames),'application/json');
        if(p==='/api/scans'&&drives().includes(name))return send(res,load(name).scans,'application/octet-stream');
        if(p==='/api/survey'&&surveys().includes(name))return sendFile(res,path.join(dir,name));
        if(p.startsWith('/web/')){
            const file=path.join(web,p.slice(5));
            if(file.startsWith(web+path.sep)&&fs.existsSync(file)&&fs.statSync(file).isFile())return sendFile(res,file);
        }
        res.writeHead(404);res.end('Not found');
    }catch(e){console.error(e);res.writeHead(500);res.end(String(e.message))}
});
server.listen(port,'127.0.0.1',()=>console.log('Reality replay at http://127.0.0.1:'+port+'  ('+dir+')'));
