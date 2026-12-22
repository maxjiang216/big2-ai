import { Big2, byId, El } from './test_page.mjs';
import { readFileSync, globSync } from 'node:fs';
import assert from 'node:assert/strict';
import { setTimeout as wait } from 'node:timers/promises';
import { grade, perspective, legal, advance, loadHand } from './positions.js';
import { requestForPly } from './replay.js';

for (const mover of ['cpu','player']) for (const seat of ['player','cpu'])
  assert.equal(perspective(.25,mover,seat),mover === seat ? .25 : .75);
const score = {moveId:1,candidates:[{moveId:1,value:.75,checked:true},{moveId:2,value:.5,checked:true}]};
assert.equal(grade(score,2,false).loss,.25);
assert.equal(grade(score,2,true),null);
assert.equal(grade({...score,range:.02,candidates:[score.candidates[0],{moveId:2,value:.744,checked:true}]},2,false).mark,'Blunder');

const html = readFileSync(new URL('./analysis.html',import.meta.url),'utf8');
for (const [,id] of html.matchAll(/id="([^"]+)"/g)) byId.set(id,new El());
const get = id => byId.get(id);
const tags = {main:new El(),meter:new El()};
document.querySelector = tag=>tags[tag];
El.prototype.matches = El.prototype.contains = ()=>false;
globalThis.Option = class { constructor(text,value){ Object.assign(this,{text,value}); } };
globalThis.location = {hash:''};
const requests = [], snapshots = [];
const send = Worker.prototype.postMessage;
Worker.prototype.postMessage = function(msg) {
  requests.push(msg);
  send.call(this,msg);
};
const analyse = Big2.analyse;
Big2.analyse = (req,cb)=>analyse(req,info=>{ snapshots.push(info); cb(info); });
async function until(f) {
  for(let i=0;i<3000;i++) {
    if (f()) return;
    await wait(10);
  }
  assert.fail(get('error').textContent || get('status').textContent);
}
await import('./analysis.js');
await until(Big2.isReady);
const files = globSync(process.argv[2] || '../../big2-ai/big2-hand*.json');
for (const file of files) loadHand(JSON.parse(readFileSync(file)),Big2);
console.log(files.length,'saved hands validated');

// A portable fixture for checkouts without local saves.
let p = {playerHand:[],cpuHand:[],who:'player',playerPts:0,cpuPts:0,
         history:[],lastMove:0,discard:Array(13).fill(0)};
for (let number=3;number<=10;number++) for(let s=0;s<4;s++)
  p[s%2?'playerHand':'cpuHand'].push({number,suit:String(s)});
p.playerHand[0]={number:12,suit:"0"};
p.cpuHand[3]={number:1,suit:"0"};
const plies=[];
while(!p.winner) {
  const moveId = legal(p,Big2).find(id=>id!==0) ?? 0;
  const next = advance(p,moveId,Big2);
  const key = p.who+'Hand';
  plies.push({...p,moveId,played:p[key].filter(c=>!next[key].includes(c))});
  p=next;
}
const data = {plies};
loadHand(data,Big2);
assert.throws(()=>loadHand({plies:plies.slice(1)},Big2));
assert.throws(()=>advance(plies[0],0,Big2));
const branch = advance(plies[0],legal(plies[0],Big2).at(-1),Big2);
assert.equal(branch.who,'cpu');
assert.equal(advance(branch,0,Big2).who,'player');

const open = obj=>get('file').onchange({target:{files:[{text:()=>JSON.stringify(obj)}]}});
open({});
await until(()=>get('error').textContent.includes('Cannot open'));
open(data);
await until(()=>!tags.main.hidden && !get('error').textContent);
assert.equal(get('toggle').checked,false);
assert.equal(get('engine-results').hidden,true);
assert.ok(!requests.some(r=>r.type==='analysis'));
get('toggle').onclick();
await until(()=>snapshots.length>=2 && snapshots.at(-1).looks>500);
assert.ok(snapshots[0].looks<snapshots.at(-1).looks);
const first = requests.find(r=>r.type==='analysis');
assert.deepEqual(first,{type:'analysis',reqId:first.reqId,...requestForPly(plies[0],500),played:plies[0].moveId,whole:false});
get('next').onclick();
await until(()=>requests.filter(r=>r.type==='analysis').length===2);
get('toggle').onclick();
const count=snapshots.length;
self.postMessage({type:'snapshot',reqId:first.reqId,info:snapshots[0]});
await wait(350);
assert.equal(snapshots.length,count);
assert.match(get('status').textContent,/Paused/);
get('prev').onclick();
assert.match(get('status').textContent,/looks/);
get('choice').value=branch.lastMove;
get('try').onclick();
assert.equal(get('real').disabled,false);
get('real').onclick();
get('review').onclick();
get('review').onclick();
assert.equal(get('review').textContent,'Review whole hand');

get("review").onclick();
await until(()=>get("review").textContent==="Review whole hand");
assert.ok(get("graph").children.every(b=>b.innerHTML.includes("height")));

const req = requestForPly(plies[0],1);
const cpu = await Big2.selectMove({...req,timeMs:Infinity});
const dropped = cpu.candidates.find(c=>!c.checked);
assert.ok(dropped);
for(const [mode,points,net] of [['single',0,'single'],['series',10,'series'],['series',49,'single']]) {
  const info=await analyse({...req,mode,myPts:points,oppPts:points,played:dropped.moveId,whole:true});
  assert.equal(info.net,net);
  assert.equal(info.objective,net==='series'?'series':'hand');
  assert.ok(grade(info,dropped.moveId,false));
}
const capped = await analyse({ ...req, lookLimit: 500 });
assert.ok(capped.capped && capped.looks >= 500);

get('infinite').checked = true;
get('infinite').onchange();
assert.equal(get('look-limit').disabled, true);
get('toggle').onclick();
await until(() => requests.some(r => r.type === 'analysis' && r.infinite));
get('toggle').onclick();
assert.match(get('status').textContent, /Paused/);
console.log('Analysis passed');
