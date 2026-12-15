// Build a standalone offline viewer for build_lab_map.py's binary XYZ PLY.
const fs = require('node:fs');
const path = require('node:path');
const dir = process.argv[2];
const site = /(^|[\\/])apartment[_-]/i.test(dir) ? 'Apartment' : 'Lab';
const read = name => fs.readFileSync(path.join(dir, name));
const vendor = name => fs.readFileSync(path.join(__dirname, '../src/web/vendor/three', name), 'utf8');
const ply = read('lab.ply');
const start = ply.indexOf('end_header\n') + 11;
const meta = JSON.parse(read('summary.json'));
if (start < 11 || ply.length-start !== meta.points*12) throw Error('Unexpected PLY format');
const poses = read('poses.csv').toString().trim().split(/\r?\n/).slice(1)
  .map(line => line.split(',').map(Number));
const route = poses.flatMap(p => [p[1],p[2],.13]);
const times = poses.map(p => Math.round((p[0]-poses[0][0])*1000));
const bytes = new Int16Array(meta.points*3);
for(let i=0;i<bytes.length;i++){
  const mm = Math.round(ply.readFloatLE(start+4*i)*1000);
  if(Math.abs(mm)>32767) throw Error('Viewer expects positions within 32 m of origin');
  bytes[i]=mm;
}
const html = `<!doctype html><meta charset="utf-8"><title>${site} · LiDAR</title>
<style>body{margin:0;background:#091521;color:#e6f3fc;font:14px system-ui;overflow:hidden}
aside,footer{position:fixed;left:24px;padding:16px;background:#0e2032ed;border:1px solid #345066;border-radius:12px}
aside{top:20px}footer{bottom:20px;color:#a5bfd5}strong{font-size:19px}p{color:#a5bfd5}
button{font:inherit;background:#22445d;color:white;padding:6px 12px;border:0;border-radius:6px;cursor:pointer}
label{margin-left:10px}input{accent-color:#5edaca;vertical-align:middle}</style>
<aside><strong>${site} survey</strong> &nbsp; ${meta.points.toLocaleString('en-US')} points
<p>Height above floor &nbsp; <span style="color:#5080c4">0 m</span> · <span style="color:#55e0cc">1 m</span> · <span style="color:#ffc369">2 m+</span></p>
<button id="angle">Perspective</button> <button id="topview">Overhead</button>
<label><input id="route" type="checkbox" checked>Path</label>
<label><input id="floor" type="checkbox">Floor</label>
<br><br>Cut height <input id="cut" type="range" min=".1" max="4" step=".05" value="${site==='Apartment'?1.5:2.4}"> <output id="height"></output></aside>
<footer><button id="play">Play drive</button> <input id="time" type="range" min="0" max="${times.at(-1)}" value="0" step="50" style="width:30vw">
<output id="stamp"></output> · <button id="speed">1×</button>
<p style="margin-bottom:0">Drag to orbit · Right-drag to pan · Scroll to zoom · Grid spacing 1 m</p></footer>
<script>${vendor('three.min.js')}</script><script>${vendor('OrbitControls.js')}</script>
<script>
const el=id=>document.getElementById(id), T=THREE;
const raw=atob('${Buffer.from(bytes.buffer).toString('base64')}');
const a=new Int16Array(Uint8Array.from(raw,c=>c.charCodeAt(0)).buffer);
const scene=new T.Scene(), camera=new T.PerspectiveCamera(43,1,.025,200);
camera.up.set(0,0,1);
const renderer=new T.WebGLRenderer({antialias:true,alpha:true});
document.body.append(renderer.domElement);
const controls=new T.OrbitControls(camera,renderer.domElement);
const grid=new T.GridHelper(60,60,0x31516b,0x1b3144);
grid.rotation.x=Math.PI/2;grid.position.z=-.12;scene.add(grid);
const geo=new T.BufferGeometry();
geo.setAttribute('position',new T.BufferAttribute(Float32Array.from(a,x=>x*.001),3));
geo.computeBoundingSphere();
const mat=new T.ShaderMaterial({uniforms:{lo:{value:.07},hi:{value:2.4}},
vertexShader:'varying float z; void main(){z=position.z;vec4 p=modelViewMatrix*vec4(position,1.);gl_Position=projectionMatrix*p;gl_PointSize=clamp(23./(-p.z),1.4,6.);}',
fragmentShader:'uniform float lo,hi;varying float z;void main(){if(z<lo||z>hi)discard;vec3 c=mix(vec3(.28,.49,.77),vec3(.32,.88,.8),clamp(z,0.,1.));gl_FragColor=vec4(mix(c,vec3(1.,.76,.41),clamp(z-1.,0.,1.)),1.);}'});
scene.add(new T.Points(geo,mat));
const line=new T.Line(new T.BufferGeometry().setAttribute('position',new T.Float32BufferAttribute(${JSON.stringify(route)},3)),new T.LineBasicMaterial({color:0xff7758,depthTest:false}));
line.renderOrder=10;scene.add(line);
const times=${JSON.stringify(times)}, path=line.geometry.attributes.position;
const dot=new T.Mesh(new T.SphereGeometry(.12,24,16),new T.MeshBasicMaterial({color:0xffffff,depthTest:false}));
dot.renderOrder=11;scene.add(dot);
let playing=false,rate=1,last=0;
function seek(){
 const t=+el('time').value;
 let i=times.findIndex(x=>x>=t);
 if(i<0)i=times.length-1;
 dot.position.fromBufferAttribute(path,i);
 el('stamp').value=Math.floor(t/60000)+':'+String(Math.floor(t/1000)%60).padStart(2,'0');
 draw();
}
function tick(now){
 if(!playing)return;
 const t=+el('time').value+(now-last)*rate;
 if(t-Number(el('time').value)>=50){el('time').value=t;last=now;seek()}
 if(+el('time').value>=times[times.length-1]-25){playing=false;el('play').textContent='Replay';return}
 requestAnimationFrame(tick);
}
el('time').oninput=seek;
el('play').onclick=()=>{
 if(+el('time').value>=times[times.length-1]-25)el('time').value=0;
 playing=!playing;el('play').textContent=playing?'Pause':'Play drive';
 if(playing){last=performance.now();requestAnimationFrame(tick)}
};
el('speed').onclick=()=>{rate=rate===1?4:rate===4?10:1;el('speed').textContent=rate+'×'};
function draw(){renderer.render(scene,camera)}
function view(top){
 const center=geo.boundingSphere.center.clone();center.z=.5;
 controls.target.copy(center);
 camera.position.copy(center).addScaledVector(top?new T.Vector3(0,-.001,1):new T.Vector3(.38,-.72,.65).normalize(),geo.boundingSphere.radius*2.5);
 controls.update();draw();
}
function update(){
 line.visible=dot.visible=el('route').checked;mat.uniforms.lo.value=el('floor').checked?-.12:.07;
 mat.uniforms.hi.value=Number(el('cut').value);el('height').value=el('cut').value+' m';draw();
}
onresize=()=>{renderer.setSize(innerWidth,innerHeight);camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();draw()};
controls.addEventListener('change',draw);
for(const id of ['route','floor','cut']) el(id).oninput=update;
el('angle').onclick=()=>view(false);el('topview').onclick=()=>view(true);
onresize();view(false);update();seek();
</script>`;
fs.writeFileSync(path.join(dir,'viewer.html'),html);
