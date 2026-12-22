// End to end without a browser: the real page code (cardgame.js, ai.js, worker.js) and both
// real nets, with a stand-in for the page. Plays a few games of each mode by clicking the
// buttons, and checks which net plays, for what, and how games are scored.
//   node test_modes.mjs          (needs npm install; about a minute)
import { readFileSync, existsSync } from 'fs';
import { registerHooks } from 'node:module';
import { fileURLToPath } from 'url';
import assert from 'assert/strict';

// The worker loads ONNX Runtime from a CDN; give it the Node build instead.
registerHooks({
  resolve: (spec, ctx, next) => (spec.startsWith('https://cdn.jsdelivr.net/npm/onnxruntime-web')
    ? { url: 'ort-shim:', shortCircuit: true } : next(spec, ctx)),
  load: (url, ctx, next) => (url === 'ort-shim:' ? { format: 'module', shortCircuit: true, source: `
    import { createRequire } from 'node:module';
    import { fileURLToPath } from 'node:url';
    const ort = createRequire(${JSON.stringify(import.meta.url)})('onnxruntime-node');
    export const env = { wasm: {} }, Tensor = ort.Tensor;
    export const InferenceSession = { create: (u) =>
      ort.InferenceSession.create(fileURLToPath(u.split('?')[0]), { intraOpNumThreads: 1 }) };` } : next(url, ctx)),
});

// ─── Stand-in page ──────────────────────────────────────────────────────────
class El {
  constructor() {
    this.children = []; this.dataset = {}; this.style = {}; this.on = {}; this.textContent = ''; this.className = '';
    this.classes = new Set(); this.html = '';
    this.classList = { add: (c) => this.classes.add(c), remove: (c) => this.classes.delete(c),
      contains: (c) => this.classes.has(c),
      toggle: (c, on) => (on ? this.classes.add(c) : this.classes.delete(c)) };
  }
  set innerHTML(h) {
    this.html = h; this.children = [];
    if (this === byId.get('overlay-content')) for (const [, id] of h.matchAll(/id="([^"]+)"/g)) byId.set(id, new El());
  }
  get innerHTML() { return this.html; }
  append(...k) { this.children.push(...k); }
  appendChild(k) { this.children.push(k); return k; }
  replaceChildren(...k) { this.children = k; }
  setAttribute() {}
  get childNodes() { return this.children; }
  querySelector(q) {   // '.a.b' only
    const want = q.split('.').filter(Boolean);
    for (const k of this.children) {
      if (!(k instanceof El)) continue;
      if (want.every((c) => k.className.split(' ').includes(c))) return k;
      const hit = k.querySelector(q);
      if (hit) return hit;
    }
    return null;
  }
  scrollIntoView() {}
  words() { return [this.textContent, ...this.children.map((k) => (k instanceof El ? k.words() : String(k)))].join(' '); }
  addEventListener(t, f) { this.on[t] = f; }
  click() { if (!this.disabled) this.on.click?.(); }
}
const byId = new Map();
const page = readFileSync(new URL('./index.html', import.meta.url), 'utf8');
for (const [, id] of page.matchAll(/id="([^"]+)"/g)) byId.set(id, new El());
const units = [new El(), new El()];
byId.get('replay').classes.add('hidden');
globalThis.document = {
  // A button the open popup does not have must not be asked for, except optional ones.
  getElementById: (id) => byId.get(id) ?? null,
  createElement: () => new El(), createTextNode: (t) => t, addEventListener() {},
  querySelectorAll: (q) => (q === '.score-unit' ? units : []),
};
globalThis.window = globalThis;
globalThis.fetch = async (u) => {
  const f = fileURLToPath(new URL(String(u), import.meta.url).href.split('?')[0]);
  assert.ok(existsSync(f), `missing file ${f}`);
  return { json: async () => JSON.parse(readFileSync(f, 'utf8')) };
};
let toPage = null;
globalThis.self = { postMessage: (data) => setImmediate(() => toPage?.({ data: structuredClone(data) })) };
globalThis.Worker = class {
  constructor(url) { import(url.href); }
  set onmessage(f) { toPage = f; }
  postMessage(data) { const d = structuredClone(data); setImmediate(() => self.onmessage({ data: d })); }
};
const log = console.log;
console.log = (...a) => { if (!String(a[0]).startsWith('[cpu search]')) log(...a); };

const { default: Big2 } = await import('./ai.js');
const asked = [];   // every search the page asked for, with its answer
const real = Big2.selectMove;
Big2.selectMove = (req, onProgress) => {
  const p = real({ ...req, sims: Math.min(req.sims ?? 60, 60) }, onProgress);
  p.then((info) => asked.push({ req, info }), () => {});
  return p;
};
await import('./cardgame.js');
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
async function until(f, what) {
  for (let i = 0; i < 6000; ++i) { if (f()) return; await wait(10); }
  throw new Error(`timed out waiting for ${what}`);
}
const text = (id) => String(byId.get(id).textContent);
const popup = () => byId.get('overlay-content').html;
const RANKS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 1, 2];

// ─── Which net plays ────────────────────────────────────────────────────────
await until(() => byId.has('series-btn') && byId.has('single-btn'), 'the menu');
const base = { hand: [1, 2, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1, 1], discard: new Array(13).fill(0), oppCount: 16, lastMove: 0, history: [] };
const ask = (o) => real({ ...base, ...o, sims: 60, timeMs: 1e6 });
const [single, junk, even, last, close, unscored] = [
  await ask({ mode: 'single', myPts: 0, oppPts: 0 }), await ask({ mode: 'single', myPts: 30, oppPts: 5 }),
  await ask({ mode: 'series', myPts: 0, oppPts: 0 }), await ask({ mode: 'series', myPts: 49, oppPts: 49 }),
  await ask({ mode: 'series', myPts: 49, oppPts: 48 }), await ask({})];
assert.deepEqual([single, junk, even, last, close, unscored].map((i) => i.net),
  ['single', 'single', 'series', 'single', 'series', 'single']);
const numbers = (i) => i.candidates.map((c) => [c.moveId, c.value]);
assert.deepEqual(numbers(junk), numbers(single));   // the score must not reach a single game
assert.deepEqual(numbers(last), numbers(single));   // 49-49 is a single game
assert.notEqual(even.value, single.value);
// The score reaches the series net: far ahead is worth more than far behind.
const ahead = await ask({ mode: 'series', myPts: 45, oppPts: 2 }), behind = await ask({ mode: 'series', myPts: 2, oppPts: 45 });
assert.ok(ahead.value > even.value && even.value > behind.value, `${ahead.value} ${even.value} ${behind.value}`);
assert.ok(even.candidates.every((c) => c.handValue === null));
// Hand guesses use the same choice of net.
const item = { ...base, ownerToMove: true };
const [g1, g2, g3] = await Big2.beliefs([{ ...item, mode: 'single' }, { ...item, mode: 'series', myPts: 0, oppPts: 0 },
  { ...item, mode: 'series', myPts: 49, oppPts: 49 }]);
assert.deepEqual(g1, g3);
assert.notDeepEqual(g1, g2);

// ─── Playing by clicks ──────────────────────────────────────────────────────
async function playHand() {
  const history = [];
  for (;;) {
    await until(() => byId.get('result-btn').style.display === '' || text('turn-indicator') !== 'CPU is thinking…', 'the CPU');
    if (byId.get('result-btn').style.display === '') break;
    const fan = byId.get('player-hand').children[0].children;
    if (!byId.get('pass-btn').disabled) { byId.get('pass-btn').click(); history.push('pass'); await wait(5); continue; }
    fan[0].click();   // lead one card
    byId.get('play-btn').click();
    assert.notEqual(byId.get('play-btn').textContent, 'Invalid!');
    history.push('card');
    await wait(5);
  }
  const left = Number(text('cpu-count')), mine = byId.get('player-hand').children[0]?.children.length ?? 0;
  byId.get('result-btn').click();
  return { won: mine === 0, loserCards: Math.max(left, mine) };
}
const points = (n) => ({ 13: 20, 14: 30, 15: 40, 16: 50 }[n] ?? n);

byId.get('single-btn').click();
assert.equal(text('series-status'), 'Single games');
assert.deepEqual(units.map((u) => u.textContent), ['won', 'won']);
let you = 0, cpu = 0;
for (let g = 0; g < 2; ++g) {
  asked.length = 0;
  const r = await playHand();
  if (r.won) ++you; else ++cpu;
  assert.deepEqual([text('player-score'), text('cpu-score')], [you, cpu].map(String));
  assert.match(popup(), /Play Again/);
  assert.doesNotMatch(popup(), /pts|Points/);
  assert.ok(asked.length && asked.every((a) => a.info.net === 'single' && a.req.mode === 'single'));
  if (g === 0) { byId.get('next-game-btn').click(); }
}
await until(() => /the CPU with your cards/.test(popup()), 'the comparison');
byId.get('replay-btn-over').click();   // the replay opens and draws
assert.match(byId.get('replay').words(), /chance of winning this hand/);
assert.doesNotMatch(byId.get('replay').words(), /undefined|NaN/);
byId.get('menu-btn').click();
assert.match(popup(), /Series to 50/);

byId.get('series-btn').click();
assert.deepEqual([text('player-score'), text('cpu-score')], ['0', '0']);
assert.deepEqual(units.map((u) => u.textContent), ['pts', 'pts']);
you = cpu = 0;
let leader = null, hands = 0;
for (;;) {
  asked.length = 0;
  if (leader !== null) assert.equal(text('turn-indicator') === 'Your turn', leader);   // the last winner leads
  const before = [cpu, you];
  const r = await playHand();
  ++hands;
  if (r.won) you += points(r.loserCards); else cpu += points(r.loserCards);
  assert.deepEqual([text('player-score'), text('cpu-score')], [you, cpu].map(String));
  const live = asked.filter((a) => a.req.mode === 'series' && a.req.myPts === before[0] && a.req.oppPts === before[1]);
  assert.ok(live.length && live.every((a) => a.info.net === (before[0] === 49 && before[1] === 49 ? 'single' : 'series')));
  leader = r.won;
  if (you >= 50 || cpu >= 50) break;
  byId.get('next-game-btn').click();
}
byId.get('replay-btn-over').click();
{
  const w = byId.get('replay').words();
  assert.match(w, /chance of winning the series/);
  assert.doesNotMatch(w, /undefined|NaN/);
}
byId.get('series-result-btn').click();
assert.match(popup(), you >= 50 ? /You Win the Series/ : /CPU Wins the Series/);
byId.get('new-series-btn').click();
assert.deepEqual([text('player-score'), text('cpu-score')], ['0', '0']);
log(`web modes: ALL PASS (series of ${hands} hands, ${you}-${cpu})`);
process.exit(0);
