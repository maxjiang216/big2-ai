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
for (const [tag, id] of page.matchAll(/<[^>]*id="([^"]+)"[^>]*>/g)) {
  const el = new El();
  el.hidden = /\shidden(?:\s|>)/.test(tag);
  el.disabled = /\sdisabled(?:\s|>)/.test(tag);
  byId.set(id, el);
}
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
export { Big2, byId, units, log, El };
