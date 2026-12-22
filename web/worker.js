/**
 * Web Worker: ONNX Runtime Web (WASM) + the depth-2 search (mcts.js) for the Big2 AZ player.
 * Runs off the main thread so the UI stays responsive.
 *
 * model.onnx (single games) and model_series.onnx I/O (from nn/export_az_seq_onnx.py):
 *   inputs : tokens [1,T] int64,  hand [1,48] f32,  oppmax [1,48] f32,  sides [1,5] f32
 *   outputs: value [1,1],  policy [1,138],  behavior [1,458],  qa [1,458]
 *   sides = [oppSize/16, ourSize/16, ownerToMove?1:0, myPts/50, oppPts/50]   (49, 49 for a single-game net)
 *
 * Message in : { type:'move', reqId, mode?, myPts?, oppPts?, hand:[13], discard:[13], oppCount, lastMove, history:[ids],
 *                sims?, timeMs?, depth2? }
 *              mode 'series': the series net plays for the series at myPts-oppPts, except at 49-49,
 *              which is a single game; anything else: the single-game net plays to win the hand.
 *              depth 2 stops at `sims` looks or after `timeMs`, whichever comes first, but
 *              never before its first phase is done (every move fully checked).
 *              depth2 (default true): every move against every likely reply first, then the
 *              best fully checked move; false: the old plain search, the most-visited move.
 *              { type:'cancel', reqId }   abandon a queued or running search
 *              { type:'belief', reqId, items:[{ mode?, myPts?, oppPts?, hand:[13], discard:[13], oppCount, ownerToMove, history:[ids] }] }
 *                 the net's guess at the other hand for each position (output opp_hand; models
 *                 exported before it return probs: null)
 * Message out: { type:'move', reqId, moveId, info }   (info = Search.explain())
 *              { type:'belief', reqId, probs:[Float32Array(48) | null] }   P(other holds >= k of each rank)
 *              { type:'progress', reqId, done, total }   (depth 2 may run past total: done <= total kept)
 *              { type:'ready' }   |   { type:'error', reqId?, error }
 */
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.mjs';
import { MoveTable, kPASS, kUs } from './engine.js';
import { scoreOutcomes } from './outcomes.js';
import { Search } from './mcts.js';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
ort.env.wasm.numThreads = 1;

// The query string names the net: vercel.json caches the nets as immutable, so a new
// net needs a new URL or returning visitors keep the old one. Bump it on every export.
const MODEL_URLS = {
  single: new URL('./model.onnx?v=gen33', import.meta.url).href,
  series: new URL('./model_series.onnx?v=series1-gen16', import.meta.url).href,
};
const MOVES_URL = new URL('./az_moves.json', import.meta.url).href;
const SERIES_URL = new URL('./series_v.json?v=series1-gen16', import.meta.url).href;   // goes with the series net
const DEFAULT_SIMS = 500;
const UCB_C = 0.05;        // second phase by UCB over all root moves (0: top-4/2 turns)
const DEFAULT_TIME_MS = 2500;   // what a player will wait for one move
const SEQ_CAP = 65;       // longest token sequence model.onnx accepts
const PTS_NORM = 50.0;   // kPtsNorm / kSeriesTarget (matches the training pipeline)

let tbl = null;
const sessions = {};      // 'single' and 'series' nets
let seriesTable = null;   // 50x50 win-prob v[a][b], leader-perspective

async function init() {
  const json = async (url) => (await fetch(url)).json();
  const [movesJson, seriesJson] = await Promise.all([
    json(MOVES_URL),
    json(SERIES_URL),
  ]);
  tbl = new MoveTable(movesJson);
  seriesTable = seriesJson;
  for (const net of ['single', 'series'])
    sessions[net] = await ort.InferenceSession.create(MODEL_URLS[net], { executionProviders: ['wasm'] });
}
const ready = init();

// Which net plays, and the score it is shown. At 49-49 winning the hand is winning the
// series, which is what the single-game net was trained on (always at 49-49).
function netFor(msg) {
  const myPts = msg.myPts | 0, oppPts = msg.oppPts | 0;
  if (msg.mode === 'series' && !(myPts === 49 && oppPts === 49)) return { net: 'series', myPts, oppPts };
  return { net: 'single', myPts: 49, oppPts: 49 };
}

// Run one leaf evaluation through ONNX. feat from Search.selectLeaf().
async function evalLeaf(net, feat) {
  // Very long hands / deep searches can outgrow the net's position table, which
  // throws; keep the most recent moves instead.
  const recent = feat.tokens.slice(-SEQ_CAP);
  const T = recent.length;
  const tokens = BigInt64Array.from(recent.map((x) => BigInt(x)));
  const hand = new Float32Array(48);
  const oppmax = new Float32Array(48);
  tbl.encodeExact(feat.ourHand, hand, 0);
  tbl.encodeThermo(feat.oppMax, oppmax, 0);
  const sides = Float32Array.from([
    feat.oppSize / 16, feat.ourSize / 16, feat.ownerToMove ? 1 : 0,
    (feat.myPts | 0) / PTS_NORM, (feat.oppPts | 0) / PTS_NORM,
  ]);
  const feeds = {
    tokens: new ort.Tensor('int64', tokens, [1, T]),
    hand: new ort.Tensor('float32', hand, [1, 48]),
    oppmax: new ort.Tensor('float32', oppmax, [1, 48]),
    sides: new ort.Tensor('float32', sides, [1, 5]),
  };
  const out = await sessions[net].run(feeds);
  return {
    value: out.value.data[0],
    policy: out.policy.data,     // Float32Array[138]
    behavior: out.behavior.data, // Float32Array[458]
    qa: out.qa.data,             // Float32Array[458]
    oppHand: out.opp_hand ? out.opp_hand.data : null,   // Float32Array[48] (newer exports)
  };
}

async function chooseMove(msg) {
  const { net, myPts, oppPts } = netFor(msg);
  const series = net === 'series';
  const root = {
    ourHand: msg.hand.slice(),
    discard: msg.discard.slice(),
    oppSize: msg.oppCount,
    lastMove: msg.lastMove,
    side: kUs,
    myPts, oppPts,   // series points of the player to move and of the other
  };
  const analysing = msg.type === 'analysis';
  const maxTreeLooks = 24000;
  const cap = msg.infinite ? 8000 :
    Math.min(maxTreeLooks, Math.max(500, Math.trunc(msg.lookLimit) || 12000));
  const sims = analysing ? (msg.whole ? 500 : cap) : msg.sims || DEFAULT_SIMS;
  const depth2 = msg.depth2 ?? true;
  const timeMs = msg.timeMs ?? DEFAULT_TIME_MS;
  const t0 = performance.now();
  const config = {
    // The series net's values are chances to win the series, as are the table's; the
    // single-game net's are chances to win this hand. Neither needs converting.
    sims, training: false, seriesTable: series ? seriesTable : null, convertNet: false, depth2,
    // Second phase by UCB: paused moves can come back (C++ match: same strength, 0.486).
    ucbC: series ? 0 : UCB_C,
    // What the climb's self-play uses: ask where a look can most change the move, and
    // stop once the leader is safe. Takes the place of the UCB second phase.
    // Search turns both off for a series net, whose self-play does without them.
    frontier: true, frSd: 0.03, stopK: analysing ? 0 : 1.5,
    checkMove: analysing ? msg.played : undefined,
  };
  let search = new Search(tbl, root, msg.history || [], config);
  if (analysing) {
    let recycledLooks = 0;
    const snapshot = () => {
      const out = search.explain();
      if (msg.mode === 'series') {
        out.outcomes = scoreOutcomes(search, out.moveId);
        for (const candidate of out.candidates) {
          if (candidate.checked) candidate.outcomes = candidate.moveId === out.moveId ?
            out.outcomes : scoreOutcomes(search, candidate.moveId);
        }
      }
      return {
        ...out, looks: out.looks + recycledLooks, net, objective: series ? 'series' : 'hand',
        range: search.winValue(root) - search.lossValue(root),
        capped: !msg.infinite && search.looks >= cap,
      };
    };
    let yielded = performance.now(), reported = yielded;
    async function checkpoint() {
      if (performance.now() - yielded >= 24) {
        await new Promise(resolve => setTimeout(resolve, msg.infinite ? 12 : 0));
        yielded = performance.now();
      }
      if (cancelled.has(msg.reqId)) throw new Error('cancelled');
    }
    while (!search.root.terminal) {
      if (search.looks >= cap || ((!msg.infinite || msg.whole) && !search.wantsMore(search.looks))) {
        if (!msg.infinite || msg.whole) break;
        // Recycle the tree with a different exploration schedule to bound memory.
        recycledLooks += search.looks;
        search = new Search(tbl, root, msg.history || [], {
          ...config,
          sims: Math.round(cap * (.5 + .5 * Math.random())),
          ...(series ? {} : { frSd: .02 + .03 * Math.random() }),
        });
      }
      if (msg.infinite && search.root.expanded) {
        const edges = search.root.edges;
        if ((search.root.solved && edges.length === 1 && search.finished(edges[0])) ||
            (edges.length > 0 && edges.every(edge => edge.child?.terminal))) break;
      }
      await checkpoint();
      const asked = search.selectLooks();
      if (asked.length) {
        const answers = [];
        for (const f of asked) {
          await checkpoint();
          answers.push(await evalLeaf(net, f));
        }
        search.applyLooks(answers);
      }
      if (!msg.whole && performance.now() - reported >= 250) {
        self.postMessage({ type: 'snapshot', reqId: msg.reqId, info: snapshot() });
        reported = performance.now();
      }
    }
    search.finalize();
    return snapshot();
  }
  let lastReport = 0, evals = 0, netMs = 0, stop = 'looks';
  for (let looks = 0; search.wantsMore(looks);) {
    if (cancelled.has(msg.reqId)) throw new Error('cancelled');
    const spent = performance.now() - t0;
    if (depth2 && search.phase1Looks >= 0 && spent > timeMs) { stop = 'time'; break; }   // time is up
    if (looks - lastReport >= 50) {   // progress: looks or time, whichever is further along
      lastReport = looks;
      const f = Math.min(0.99, Math.max(looks / sims, depth2 ? spent / timeMs : 0));
      self.postMessage({ type: 'progress', reqId: msg.reqId, done: Math.round(1000 * f), total: 1000 });
    }
    const asked = search.selectLooks();
    looks += Math.max(1, asked.length);
    if (!asked.length) continue;
    const answers = [];
    const tn = performance.now();
    for (const f of asked) answers.push(await evalLeaf(net, f));
    netMs += performance.now() - tn;
    evals += asked.length;
    search.applyLooks(answers);
  }
  if (search.settled) stop = 'sure';
  const ms = performance.now() - t0;
  const timing = {   // for tuning the budget; ai.js prints it, saved games keep it
    ms: Math.round(ms), looks: search.looks, phase1: search.phase1Looks, evals,
    msPerEval: evals ? +(netMs / evals).toFixed(2) : null, outsideNetMs: Math.round(ms - netMs),
    stop: depth2 && search.phase1Looks < 0 ? 'phase 1' : stop, sims, timeMs: depth2 ? timeMs : null,
  };
  search.finalize();
  return { ...search.explain(), timing, net, objective: series ? 'series' : 'hand', ucb: false };   // frontier: paused moves stay out
}

// The net's guess at the other player's hand, for each position (replay's hand view).
async function runBelief(msg) {
  try {
    await ready;
    const probs = [];
    for (const it of msg.items) {
      if (cancelled.has(msg.reqId)) throw new Error('cancelled');
      const { net, myPts, oppPts } = netFor(it);
      const out = await evalLeaf(net, {
        tokens: it.history || [],
        ourHand: it.hand,
        oppMax: tbl.oppMaxCounts(it.hand, it.discard),
        oppSize: it.oppCount,
        ourSize: it.hand.reduce((a, b) => a + b, 0),
        ownerToMove: !!it.ownerToMove,
        myPts, oppPts,
      });
      probs.push(out.oppHand ? Array.from(out.oppHand) : null);
    }
    self.postMessage({ type: 'belief', reqId: msg.reqId, probs });
  } catch (e) {
    self.postMessage({ type: 'error', reqId: msg.reqId, error: String(e && e.stack || e) });
  } finally {
    cancelled.delete(msg.reqId);
  }
}

// Searches run strictly one at a time: an ONNX session cannot run concurrently,
// and a replay analysis may still be going when the next hand asks for a move.
const cancelled = new Set();
let queue = Promise.resolve();

async function runMove(msg) {
  try {
    await ready;
    const info = await chooseMove(msg);
    self.postMessage({ type: 'move', moveId: info.moveId, info, reqId: msg.reqId });
  } catch (e) {
    self.postMessage({ type: 'error', reqId: msg.reqId, error: String(e && e.stack || e) });
  } finally {
    cancelled.delete(msg.reqId);
  }
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  if (msg.type === 'move' || msg.type === 'analysis') { queue = queue.then(() => runMove(msg)); return; }
  if (msg.type === 'belief') { queue = queue.then(() => runBelief(msg)); return; }
  if (msg.type === 'cancel') { cancelled.add(msg.reqId); return; }
  if (msg.type === 'ping') { await ready; self.postMessage({ type: 'ready' }); }
};

ready.then(() => self.postMessage({ type: 'ready' }))
     .catch((e) => self.postMessage({ type: 'error', error: String(e) }));
