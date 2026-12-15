// Keep the full master intact. Crop a display copy to the known 2D map with a margin.
// node scripts/lab_crop.cjs MAP_DIRECTORY NAV_YAML
const fs = require('node:fs');
const path = require('node:path');
const [, , dir, yaml] = process.argv;
const config = fs.readFileSync(yaml, 'utf8');
const value = key => config.match(new RegExp('^'+key+':\\s*(.+)$','m'))[1].trim();
const [ox,oy,yaw] = JSON.parse(value('origin'));
const res = Number(value('resolution'));
if (yaw !== 0 || !Number.isFinite(res) || res<=0) throw Error('Expected an axis-aligned map');
const pgm = fs.readFileSync(path.resolve(path.dirname(yaml),value('image')));
const header = pgm.subarray(0,256).toString('ascii').match(/^P5\s+(\d+)\s+(\d+)\s+255\r?\n/);
if (!header) throw Error('Expected a binary 8-bit Nav2 PGM');
const [w,h] = header.slice(1).map(Number);
const pixels = pgm.subarray(header[0].length);
if (pixels.length!==w*h) throw Error('PGM size mismatch');
const margin = Math.ceil(.50/res);
const known = new Uint8Array(w*h);
for(let row=0;row<h;row++) for(let col=0;col<w;col++){
  if(pixels[row*w+col]===205) continue;
  for(let j=Math.max(0,row-margin);j<=Math.min(h-1,row+margin);j++)
    known.fill(1,j*w+Math.max(0,col-margin),j*w+Math.min(w,col+margin+1));
}
const ply = fs.readFileSync(path.join(dir,'lab.ply'));
const start = ply.indexOf('end_header\n')+11;
const meta = JSON.parse(fs.readFileSync(path.join(dir,'summary.json')));
if(start<11 || ply.length-start!==12*meta.points) throw Error('Expected binary XYZ');
const xyz = Buffer.allocUnsafe(ply.length);
let n=0;
const lo=[Infinity,Infinity,Infinity],hi=lo.map(x=>-x);
for(let i=start;i<ply.length;i+=12){
  const x=ply.readFloatLE(i),y=ply.readFloatLE(i+4),z=ply.readFloatLE(i+8);
  const col=Math.floor((x-ox)/res), row=h-1-Math.floor((y-oy)/res);
  if(col<0 || col>=w || row<0 || row>=h || !known[row*w+col]) continue;
  ply.copy(xyz,n*12,i,i+12);
  n++;
  for(const [k,v] of [x,y,z].entries()){
    lo[k]=Math.min(lo[k],v);
    hi[k]=Math.max(hi[k],v);
  }
}
if(!n) throw Error('No map overlap');
const out=path.join(dir,'display');
fs.mkdirSync(out,{recursive:true});
const head=ply.subarray(0,start).toString().replace(/element vertex \d+/,'element vertex '+n);
fs.writeFileSync(path.join(out,'lab.ply'),Buffer.concat([Buffer.from(head),xyz.subarray(0,n*12)]));
fs.copyFileSync(path.join(dir,'poses.csv'),path.join(out,'poses.csv'));
fs.writeFileSync(path.join(out,'summary.json'),JSON.stringify({
  points:n,frame:meta.frame,source_points:meta.points,min_xyz:lo,max_xyz:hi,
  nav_map:path.basename(yaml),margin_cells:margin
},null,2));
