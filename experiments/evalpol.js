// usage: node evalpol.js <polname|rule|rand> <greedy 0/1> <out.jsonl> [policyFile.json] [offer] [nPerSize] [extra json]
const fs=require('fs');const m=require('./sim.js');const P=m.MMPOL;
const [name,greedy,out,pfile,offerS,nps,extraS]=process.argv.slice(2);
const pols=Object.assign({},P.MM_WEIGHTS);
if(pfile&&pfile!=='-')pols[name]=JSON.parse(fs.readFileSync(pfile));
const offer=offerS?+offerS:4, K=nps?+nps:20, extra=extraS?JSON.parse(extraS):{};
const sizes=extra.sizes||[1,2,3,4,5,6];
const done=new Set();if(fs.existsSync(out))for(const l of fs.readFileSync(out,'utf8').split('\n'))if(l.trim()){try{const o=JSON.parse(l);done.add(o.N+'_'+o.k)}catch(e){}}
const f=fs.openSync(out,'a');
for(const N of sizes)for(let k=0;k<K;k++){if(done.has(N+'_'+k))continue;
  const side=k%2===0?'b':'r',opp=side==='b'?'r':'b';
  const ctrl={};ctrl[side]=name==='rule'?'rule':name==='rand'?'rand':'pi';ctrl[opp]=extra.oppName?'pi':'rule';
  const policy={};if(ctrl[side]==='pi')policy[side]=name;if(extra.oppName)policy[opp]=extra.oppName;
  const ep={seed:70000+100*N+k,n:N,ctrl,policy,offer};
  if(extra.house)ep.house=extra.house; if(extra.offerMode)ep.offerMode={[side]:extra.offerMode};
  const r=P.runEpisode(ep,pols,greedy==='1',false);
  const w=r.win==null?0.5:(r.win===side?1:0);
  const a=r.fin[side],b=r.fin[opp];
  fs.writeSync(f,JSON.stringify({N,k,side,win:w,margin:a.total-b.total,sent:a.sent,ret:a.ret,gold:a.gold,offered:a.offered,blocks:a.blocks,dblk:a.dblk,dist:a.dist,fails:a.fails,acts:a.acts,ratio:a.ratio})+'\n');
}
fs.closeSync(f);
