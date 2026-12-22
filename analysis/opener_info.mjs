import { readFileSync } from 'fs';
import { createRequire } from 'module';
const W='/home/max/projects/big2-ai-web33/web/';
const { MoveTable } = await import(W+'engine.js');
const ort = createRequire('/home/max/projects/big2-ai/web/package.json')('onnxruntime-node');
const tbl = new MoveTable(JSON.parse(readFileSync(W+'az_moves.json')));
const net = await ort.InferenceSession.create(W+'model_series.onnx',{intraOpNumThreads:2});
const max=[4,4,4,4,4,4,4,4,4,4,4,3,1], N=+process.argv[2], M=3000;
const draw=(deck,n)=>{const d=deck.slice();for(let i=0;i<n;i++){const j=i+Math.floor(Math.random()*(d.length-i));[d[i],d[j]]=[d[j],d[i]];}return d;};
const cnt=(a)=>{const h=new Array(13).fill(0);for(const x of a)h[x]++;return h;};
async function ev(h,own,a,b){
  const hand=new Float32Array(48),om=new Float32Array(48);
  tbl.encodeExact(h,hand,0); tbl.encodeThermo(tbl.oppMaxCounts(h,new Array(13).fill(0)),om,0);
  const o=await net.run({tokens:new ort.Tensor('int64',new BigInt64Array(0),[1,0]),hand:new ort.Tensor('float32',hand,[1,48]),
   oppmax:new ort.Tensor('float32',om,[1,48]),sides:new ort.Tensor('float32',Float32Array.from([1,1,own,a/50,b/50]),[1,5])});
  const p=o.opp_hand.data,e=[];let k=0;for(const m of max){let s=0;for(let i=0;i<m;i++)s+=p[k++];e.push(s);}
  const pol=o.policy.data;let t=0;for(let i=1;i<pol.length;i++)if(pol[i]>pol[t])t=i;
  return {v:o.value.data[0],e,t};
}
// kl[known][opener], shifts per rank 0..3 for rank-only truth and suit-aware truth and net
const R={1:[],0:[]}; const base=max.flatMap((k,r)=>new Array(k).fill(r));
for(let n=0;n<N;n++){
  const d=draw(base,16),h=cnt(d.slice(0,16)),rest=d.slice(16);
  // own spades: each held copy is the spade w.p. h/4 (ranks 3..K)
  const sp=[];for(let r=0;r<11;r++)sp.push(Math.random()<h[r]/4);
  let low=sp.indexOf(true); if(low<0)low=11;
  const O=[],wr=[],ws=[];
  for(let m=0;m<M;m++){const o=cnt(draw(rest,16).slice(0,16));O.push(o);
    let q=1,p=0;for(let r=0;r<11;r++){p+=q*h[r]/4;q*=(4-h[r]-o[r])/4;} wr.push(p);
    let s=1;for(let r=0;r<low;r++){const c=4-h[r];s*=(c-o[r])/c;} ws.push(s);}
  const st=(f)=>{let Z=0,kl=0;const e=new Array(13).fill(0);for(let m=0;m<M;m++)Z+=f(m);
    if(Z<1e-9)return null;for(let m=0;m<M;m++){const w=f(m)/Z;if(w>0)kl+=w*Math.log2(w*M);for(let r=0;r<13;r++)e[r]+=w*O[m][r];}return{P:Z/M,kl,e};};
  const pr=st(()=>1);
  for(const own of [1,0]){
    const a=st(m=>own?wr[m]:1-wr[m]), b=st(m=>own?ws[m]:1-ws[m]);
    if(!a)continue;
    const z=await ev(h,own,0,0), c1=await ev(h,own,1,0), c2=await ev(h,own,0,1), c3=await ev(h,own,1,1);
    R[own].push({P:a.P,klr:a.kl,b,low,pr:pr.e,a:a.e,h,z:z.e,c:z.e.map((_,r)=>(c1.e[r]+c2.e[r])/2),c3:c3.e,
      dv:z.v-(c1.v+c2.v)/2,dvc:c3.v-(c1.v+c2.v)/2,t:[z.t,c1.t,c2.t,c3.t]});
  }
}
const mean=(x,w)=>x.reduce((s,v,i)=>s+v*w[i],0)/w.reduce((s,v)=>s+v,0);
for(const own of [1,0]){
  const X=R[own],w=X.map(x=>x.P);console.log(own?'I OPEN':'OPPONENT OPENS','share',(w.reduce((a,b)=>a+b)/N).toFixed(3));
  console.log(' info bits, ranks only',mean(X.map(x=>x.klr),w).toFixed(3));
  const Y=X.filter(x=>x.b),wy=Y.map(x=>x.b.P);console.log(' info bits, own suits known',mean(Y.map(x=>x.b.kl),wy).toFixed(3));
  for(let r=0;r<4;r++)console.log(`  rank ${r+3}: opp expected ${mean(X.map(x=>x.pr[r]),w).toFixed(3)}; true shift ranks-only ${mean(X.map(x=>x.a[r]-x.pr[r]),w).toFixed(3)}, suits ${mean(Y.map(x=>x.b.e[r]-x.pr[r]),wy).toFixed(3)}; net 0-0 minus 1-0/0-1 ${mean(X.map(x=>x.z[r]-x.c[r]),w).toFixed(3)} (control 1-1: ${mean(X.map(x=>x.c3[r]-x.c[r]),w).toFixed(3)}); net 0-0 minus no-rule truth ${mean(X.map(x=>x.z[r]-x.pr[r]),w).toFixed(3)}`);
  console.log(' value shift 0-0',mean(X.map(x=>x.dv),w).toFixed(4),'control',mean(X.map(x=>x.dvc),w).toFixed(4),'mean abs',mean(X.map(x=>Math.abs(x.dv)),w).toFixed(4),mean(X.map(x=>Math.abs(x.dvc)),w).toFixed(4));
  if(own)console.log(' top policy differs: 0-0 vs 1-0',mean(X.map(x=>+(x.t[0]!==x.t[1])),w).toFixed(3),'0-0 vs 0-1',mean(X.map(x=>+(x.t[0]!==x.t[2])),w).toFixed(3),'1-1 vs 1-0',mean(X.map(x=>+(x.t[3]!==x.t[1])),w).toFixed(3),'1-1 vs 0-1',mean(X.map(x=>+(x.t[3]!==x.t[2])),w).toFixed(3));
  for(const s of [0,1,2,3,4]){const Q=Y.filter(x=>x.low===s);if(Q.length)console.log(`  my lowest spade ${s+3}: n ${Q.length}, P(${own?'I':'opp'} open) ${(Q.reduce((a,x)=>a+x.b.P,0)/Q.length).toFixed(2)}, bits ${mean(Q.map(x=>x.b.kl),Q.map(x=>x.b.P)).toFixed(2)}, threes shift ${mean(Q.map(x=>x.b.e[0]-x.pr[0]),Q.map(x=>x.b.P)).toFixed(2)}`);}
}
