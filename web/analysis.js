import { renderDiscard } from './discard.js';
import { appendMove, engineShortcut } from './move-record.js';
import engine from './ai.js';
import { moveLabel, requestForPly, cardCounts } from './replay.js';
import { mostLikelyHand } from './belief.js';
import { rankLabel, makeCardEl, previewHand } from './cards.js';
import { loadHand, legal, advance, perspective, grade } from './positions.js';

const $ = id => document.getElementById(id);
const label = id => moveLabel(engine.move(id));
const seat = who => who === 'cpu' ? 'CPU' : 'You';
const pct = v => v == null ? '—' : (100*v).toFixed(2)+'%';
const button = (title, click) => {
  const b = document.createElement('button');
  b.textContent = title;
  b.onclick = click;
  return b;
};
const launch = new URLSearchParams(location.hash.slice(1));
const embedded = launch.get('embed') === '1';
if (embedded) document.body.classList.add('embedded-analysis');
let main = [], branches = [], current, side = 'player', running = launch.get('engine') === '1';
let hoveredMove, focusedMove;

function previewAnalysisMove() {
  if (!current) return;
  const id = running ? hoveredMove ?? focusedMove : null;
  const hand = $(current.who + '-hand');
  hand.classList.toggle('previewing-move', id != null);
  previewHand(hand, current[current.who + 'Hand'], id == null ? null : engine.cardsForMove(id));
}

let job, reviewing = false, generation = 0, all = false, selected, order = [];
const moves = $('moves');
const chance = p => p.info ? perspective(p.info.value,p.who,side) : null;
const objective = p => p.mode === 'series' && !(p.cpuPts === 49 && p.playerPts === 49) ? 'series' : 'hand';
const result = p => grade(p.info,p.moveId,p.options.length === 1);

function node(p) {
  return {...p, options:p.winner ? [] : legal(p,engine)};
}

function record() {
  $('record').replaceChildren();
  $('graph').replaceChildren();
  function add(p, prefix) {
    const b = button('',()=>go(p));
    b.className = 'history-' + (p.winner || p.who);
    p.entry = b;
    p.prefix = prefix;
    $('record').append(b);
    if (!p.base) {
      p.bar = button('',()=>go(p));
      $('graph').append(p.bar);
    }
    updateRecord(p);
  }
  main.forEach((p,i)=>add(p,(i+1)+'. '));
  branches.forEach((line,i)=>{
    $('record').append(document.createElement('br'));
    line.forEach(p=>add(p,'↳ '+(i+1)+' · '+(p.history.length+1)+'. '));
  });
}

function updateRecord(p) {
  const mark = result(p)?.mark;
  p.entry.textContent = p.prefix + (p.winner ? seat(p.winner)+' won' : seat(p.who)+' · ');
  if (p.moveId != null) appendMove(p.entry, engine.move(p.moveId));
  else if (!p.winner) p.entry.append('Choose');
  if (mark) p.entry.append(' · ' + mark);
  p.entry.title = p.moveId == null ? p.entry.textContent : label(p.moveId);
  p.entry.setAttribute('aria-current',String(p === current));
  if (p.bar) {
    const v = chance(p);
    p.bar.title = p.entry.textContent+' · '+pct(v);
    p.bar.setAttribute('aria-label',p.bar.title);
    p.bar.setAttribute('aria-current',String(p === (current.base || current)));
    p.bar.innerHTML = v == null ? '' : '<span style="height:'+100*v+'%"></span>';
  }
}

function drawHands(p) {
  const counts = cardCounts(p);
  const up = p.info && running ? engine.cardsForMove(p.info.moveId).slice() : [];
  for (const who of ['cpu', 'player']) {
    const fan = document.createElement('div');
    fan.className = 'hand-fan';
    for (const card of p[who + 'Hand']) {
      const selected = who === p.who && up[(card.number + 10) % 13]-- > 0;
      fan.append(makeCardEl({ ...card, selected }));
    }
    $(`${who}-hand`).replaceChildren(fan);
  }
  previewAnalysisMove();
  $('cpu-info').textContent = 'CPU · ' + p.cpuHand.length + ' cards';
  $('trick-label').textContent = p.lastMove ? label(p.lastMove) : 'Open lead';
  const tableCards = p.trick ?? [];
  $('current-trick').replaceChildren(...tableCards.map(card => makeCardEl(card, true)));
  renderDiscard(p.discard, tableCards);
  $('turn-indicator').textContent = p.winner ? seat(p.winner) + ' won' : seat(p.who) + ' to play';
  $('turn-indicator').className = p.who === 'cpu' ? 'cpu-turn' : 'your-turn';
  const guess = p.probs && mostLikelyHand(p.probs,requestForPly(p).oppCount,counts.map(c=>c.unseen));
  $('guess').textContent = guess ? 'Mover’s guess · '+guess.counts.flatMap((n,i)=>Array(n).fill(counts[i].rank)).join(' ') : '';
}

function draw() {
  const p = current, info = p.info;
  updateRecord(p);
  drawHands(p);
  $('evaluation').textContent = seat(side)+' · '+objective(p)+' win '+pct(chance(p));
  document.querySelector('meter').value = chance(p) ?? .5;
  document.querySelector('meter').hidden = !info;
  $('toggle').checked = running;
  $('engine-results').hidden = !running;
  $('toggle').disabled = !!p.winner || reviewing;
  $('review').textContent = reviewing ? 'Cancel review · '+reviewing : 'Review whole hand';
  $('turn').textContent = p.winner ? seat(p.winner)+' won' : seat(p.who)+' to play · '+objective(p);
  $('status').textContent = (info ? info.looks+' looks · '+(info.reason === 'search' ? '' : info.reason+' · ') : '') +
    (p.winner ? 'Line complete' : reviewing ? 'Reviewing' : (p.capped ?? info?.capped) ? 'Look cap reached' :
     p.done ? 'Complete' : running ? 'Searching…' : 'Paused');
  const list = (info?.candidates ?? []).slice();
  // A proof or the one-card solver may leave alternatives outside the tree.
  if (info) for (const id of p.options) {
    if (!list.some(c=>c.moveId===id)) list.push({
      moveId:id, checked:false, visits:0, value:null, replies:[], line:[], omitted:true,
    });
  }
  list.sort((a,b)=>
    (b.moveId===info.moveId)-(a.moveId===info.moveId) || b.checked-a.checked || b.value-a.value);
  const top = Math.min(20, Math.max(1, Math.trunc(Number($('top-moves').value)) || 5));
  const ids = list.slice(0, all ? list.length : top).map(c=>c.moveId);
  if (list.some(c=>c.moveId===p.moveId) && !ids.includes(p.moveId)) ids.push(p.moveId);
  // Keep targets in place during pointer and keyboard interaction.
  if (!order.length || !(moves.matches(':hover') || moves.contains(document.activeElement))) order = ids;
  else if (!order.includes(info.moveId)) order.push(info.moveId);
  while (moves.children.length > order.length) moves.lastChild.remove();
  order.forEach((id,i)=>{
    const rank = list.findIndex(c=>c.moveId===id), c = list[rank];
    if (!c) return;
    const b = moves.children[i] || moves.appendChild(button('',null));
    b.onpointerenter = () => { hoveredMove = id; previewAnalysisMove(); };
    b.onpointerleave = () => { hoveredMove = null; previewAnalysisMove(); };
    b.onfocus = () => { focusedMove = id; previewAnalysisMove(); };
    b.onblur = () => { focusedMove = null; previewAnalysisMove(); };
    b.onclick = ()=>{ selected=id; $('choice').value=id; draw(); };
    b.setAttribute('aria-pressed',String(selected===id));
    const best = id === info.moveId;
    const value = c.value ?? (best && c.checked ? info.value : null);
    const estimate = (value != null && !c.checked ? '≈' : '') + pct(value);
    b.className = best ? 'best' : '';
    const loss = result(p)?.loss;
    const chips = engine.cardsForMove(id).map((n,r)=>('<i>'+rankLabel((r+2)%13+1)+'</i>').repeat(n)).join('');
    b.innerHTML = '<span><small class="engine-rank">'+(rank+1)+'.</small> '+label(id)+'<small>'+chips+'</small></span>'+
      '<span class="engine-chance">'+estimate+'<small>'+c.visits+' looks</small></span>'+
      '<span>'+(best?'★ Best ':'')+(id===p.moveId?'Played '+(loss==null?'':'−'+(loss*100).toFixed(2)+' pp'):'')+
      '<small>'+(c.omitted?'Unsearched':c.checked?'Checked':'Partial')+'</small></span>';
  });
  $('more').hidden = list.length <= top;
  $('more').textContent = all ? 'Top ' + top : 'Show all ('+list.length+')';
  const c = list.find(x=>x.moveId===selected);
  $('detail').innerHTML = c ? '<strong>'+label(selected)+' · likely replies</strong><br>'+
    (c.replies.slice(0,5).map(r=>label(r.moveId)+(r.members.length>1?' or similar':'')+' '+pct(r.prob)).join(' · ') || 'No replies recorded')+
    '<br>Line · '+[selected,...(c.noReply?[0]:[]),...c.line.map(x=>x.moveId)].map(label).join(' → ') : '';
  $('outcomes').hidden = p.mode !== 'series';
  const outcomes = c ? c.outcomes : info?.outcomes;
  const interval = (a,b,format) => format(a) === format(b) ? format(a) : format(a) + ' to ' + format(b);
  const handValue = info?.net === 'single' ? (c ? (c.checked ? c.handValue : null) : info.handValue) : null;
  const points = n => (n > 0 ? '+' : '') + n.toFixed(2);
  $('outcome-values').innerHTML = outcomes ?
    '<p>' + (c ? label(c.moveId) : label(info.moveId)) + ' · mover’s perspective</p>' +
    '<div>Hand win ' + (handValue == null ? interval(outcomes.win, outcomes.win + outcomes.unknown, pct) : pct(handValue)) + '</div>' +
    '<div>Hand loss ' + (handValue == null ? interval(outcomes.loss, outcomes.loss + outcomes.unknown, pct) : pct(1 - handValue)) + '</div>' +
    '<div>Expected net points ' + interval(outcomes.minEV, outcomes.maxEV, points) + '</div>' +
    outcomes.scores.map(([score, probability]) =>
      '<div>' + (score > 0 ? '+' : '') + score + ' points · ' + pct(probability) + '</div>').join('') +
    '<div>Unresolved · ' + pct(outcomes.unknown) + '</div>' +
    '<p>Based on explored continuations and modeled replies. Unresolved branches widen the ranges.</p>' :
    'No outcome estimate for this move yet.';

}

moves.onmouseleave = () => { if (current) draw(); };
moves.onfocusout = () => setTimeout(()=>{ if (current) draw(); },0);

function stop() {
  ++generation;
  job?.cancel();
  job = null;
  reviewing = false;
}

async function search(whole=false) {
  stop();
  const token = generation;
  try {
    for (const [i,p] of (whole ? main : [current]).entries()) {
      if (whole) reviewing = (i+1)+' / '+main.length;
      draw();
      if (p.winner) continue;
      const req = requestForPly(p,500);
      if (!whole && running && !p.probs) {
        job = engine.beliefs([{...req,ownerToMove:true}]);
        const [probs] = await job;
        if (token !== generation) return;
        p.probs = probs;
        drawHands(p);
      }
      if (!whole && (!running || p.done)) return;
      if (whole && p.reviewed) continue;
      const publish = info => {
        if (token !== generation || (p.info && p.info.looks > info.looks)) return;
        p.info = info;
        if (current===p) draw();
        else updateRecord(p);
      };
      const settings = {};
      if (!whole) {
        if ($('infinite').checked) settings.infinite = true;
        const limit = Number($('look-limit').value);
        if (limit && limit !== 12000) settings.lookLimit = limit;
      }
      job = engine.analyse({...req,played:p.moveId,whole,...settings},publish);
      const info = await job;
      if (token !== generation) return;
      if (!whole) { p.done = true; p.capped = info.capped; }
      if (whole) p.reviewed = true;
      publish(info);
      if (!whole && current === p) draw();
    }
    if (whole) search();
  } catch (e) {
    if (token !== generation) return;
    stop();
    running = false;
    $('error').textContent = e.message;
    draw();
  }
}

function go(p, startSearch = true) {
  if (!p) return;
  const old = current;
  current = p;
  if (old) updateRecord(old);
  selected = null;
  hoveredMove = focusedMove = null;
  order = [];
  all = false;
  moves.replaceChildren();
  $('score-bar').textContent = p.mode==='series' ? 'Series · You '+p.playerPts+' – '+p.cpuPts+' CPU' : 'Single game';
  $('choice').replaceChildren(...p.options.map(id=>new Option(label(id),id)));
  $('try').disabled = !!p.winner;
  $('real').disabled = !p.base;
  $('prev').disabled = !p.prev;
  $('next').disabled = !p.next;
  draw();
  const box = $('record');
  if (p.entry.offsetTop < box.scrollTop ||
      p.entry.offsetTop + p.entry.offsetHeight > box.scrollTop + box.clientHeight)
    box.scrollTop = p.entry.offsetTop;
  if (startSearch && !reviewing) search();
}

$('try').onclick = ()=>{
  const id = Number($('choice').value);
  if (current.moveId===id && current.next) return go(current.next);
  let p = current;
  if (!p.base || p.next) {
    const base = p.base || p;
    const line = [];
    branches.push(line);
    p = {...p,base,line,prev:p,bar:null,info:null,done:false};
    line.push(p);
  }
  p.moveId = id;
  p.done = false;
  p.next = {...node(advance(p,id,engine)),base:p.base,line:p.line,prev:p};
  p.line.push(p.next);
  record();
  go(p.next);
};
$('real').onclick = ()=>go(current.base);
$('prev').onclick = ()=>go(current.prev);
$('next').onclick = ()=>go(current.next);
$('flip').onclick = ()=>{
  side = side==='player'?'cpu':'player';
  main.forEach(updateRecord);
  draw();
};
$('top-moves').onchange = ()=>{ order=[]; draw(); };
$('more').onclick = ()=>{ all=!all; order=[]; draw(); };
$('toggle').onclick = ()=>{ running=!running; search(); };
function changeLimit() {
  $('look-limit').disabled = $('infinite').checked;
  for (const p of [...main, ...branches.flat()]) { p.done = false; p.capped = false; }
  if (current && !reviewing) search();
}
$('look-limit').onchange = changeLimit;
$('infinite').onchange = changeLimit;
$('review').onclick = ()=>search(!reviewing);
document.addEventListener('keydown',e=>{
  if (current && engineShortcut(e)) {
    e.preventDefault();
    $('toggle').click();
    return;
  }
  if (!current || ['SELECT','INPUT'].includes(e.target.tagName) || e.altKey || e.ctrlKey || e.metaKey) return;
  const dest = {Home:main[0],End:main.at(-1),ArrowLeft:current.prev,ArrowRight:current.next}[e.key];
  if (dest) { e.preventDefault(); go(dest); }
});

const ready = engine.init();
ready.then(()=>{ $('error').textContent=''; }, e=>{ $('error').textContent='Engine unavailable · '+e.message; });
async function openHand(source, { index = 0, whole = false, trusted = false } = {}) {
  try {
    await ready;
    const data = JSON.parse(await source);
    const rows = loadHand(data,engine).map(node);
    if (trusted) rows.forEach((p, i) => {
      const cached = data.cached?.[i];
      if (!cached) return;
      const actual = cached.candidates.find(c => c.moveId === p.moveId);
      if (p.options.length === 1 || (actual?.checked && cached.looks >= 500)) {
        p.info = cached;
        p.reviewed = true;
      }
    });
    stop();
    current = rows[0];
    main = rows;
    branches = [];
    running = trusted && launch.get('engine') === '1';
    rows.forEach((p,i)=>{ p.prev=rows[i-1]; p.next=rows[i+1]; });
    $('error').textContent='';
    document.querySelector('main').hidden=false;
    record();
    go(rows[index] ?? current, !whole);
    if (whole) search(true);
  } catch(e) { $('error').textContent='Cannot open hand · '+e.message; }
}
$('file').onchange = e=>{ if (e.target.files.length) openHand(e.target.files[0].text()); };
document.addEventListener('dragover',e=>e.preventDefault());
document.addEventListener('drop',e=>{
  e.preventDefault();
  if (e.dataTransfer.files.length) openHand(e.dataTransfer.files[0].text());
});
if (embedded) $('top-moves').value = launch.get('top') || '5';
if (location.hash === '#last' || launch.get('source') === 'last') {
  openHand(sessionStorage.getItem('analysis'), {
    index: Number(launch.get('index')) || 0, whole: launch.get('whole') === '1', trusted: true,
  });
}
