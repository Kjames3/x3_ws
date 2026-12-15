// Node 24. Offline health report for a closed Humble SQLite survey.
const fs=require('node:fs'), path=require('node:path');
const {DatabaseSync}=require('node:sqlite');

function inspect(folder){
    const meta=fs.readFileSync(path.join(folder,'metadata.yaml'),'utf8');
    const files=[...meta.matchAll(/^\s*-\s+path:\s+([^\r\n]+\.db3)\s*$/gm)].map(m=>m[1]);
    if(!files.length)throw Error('No closed SQLite segments in metadata');
    const rates={'/livox/lidar':9,'/scan':9,'/livox/imu':170,'/odom':40,'/tf':1,'/map':.25,'/tf_static':0};
    const stats=new Map(Object.keys(rates).map(name=>[name,{count:0,maxGapMs:0}]));
    let start=Infinity,end=-Infinity;
    for(const file of files){
        if(path.basename(file)!==file)throw Error('Expected bag-local SQLite file');
        const db=new DatabaseSync(path.join(folder,file),{readOnly:true});
        try{
            if(db.prepare('PRAGMA quick_check').get().quick_check!=='ok')throw Error(file+' failed quick_check');
            const query='SELECT name, CAST(timestamp/1000000 AS INTEGER) AS ms FROM messages JOIN topics ON topic_id=topics.id ORDER BY timestamp';
            for(const {name,ms} of db.prepare(query).iterate()){
                const row=stats.get(name);
                if(!row)continue;
                start=Math.min(start,ms);end=Math.max(end,ms);
                row.maxGapMs=Math.max(row.maxGapMs,ms-(row.last??ms));
                row.first??=ms;row.last=ms;row.count++;
            }
        }finally{db.close()}
    }
    const seconds=(end-start)/1000;
    if(!(seconds>0))throw Error('No usable survey timespan');
    const streams={},warnings=[];
    for(const [name,row] of stats){
        const hz=row.count/seconds;
        const gap=row.count ? Math.max(row.maxGapMs,row.first-start,end-row.last) : null;
        streams[name]={count:row.count,hz:+hz.toFixed(2),maxGapMs:rates[name]?gap:null};
        if(!row.count || hz<rates[name] || (rates[name]>=9 && gap>500))warnings.push(name);
    }
    return {segments:files.length,seconds,streams,warnings};
}
if(require.main===module){
    const report=inspect(process.argv[2]);
    console.log(JSON.stringify(report,null,2));
    if(report.warnings.length)process.exitCode=1;
}
module.exports={inspect};
