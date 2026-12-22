'use strict';
// AZ neural-net CPU brain for the web game. Replaces the old typed_search WASM
// path: spawns worker.js (ONNX Runtime Web + plain-tree MCTS) and exposes a
// small async move API to cardgame.js via window.Big2.
//
// Rank index convention (matches the engine): 0='3' … 10='K', 11='A', 12='2'.
import { MoveTable, kPASS } from './engine.js';

export function createEngine() {
  let tbl = null;          // MoveTable (main-thread: legality + cards→id map)
  let cardsToId = null;    // "c0,c1,…,c12" -> move id (unique for non-pass)
  let worker = null;
  let ready = false;
  let seq = 0;
  const pending = new Map();  // request id -> {resolve, reject}

  async function init(onProgress) {
    if (onProgress) onProgress(0.1);
    const response = await fetch('./az_moves.json');
    if (response.ok === false) throw new Error('Could not load the move table (HTTP ' + response.status + ')');
    const moves = await response.json();
    tbl = new MoveTable(moves);
    cardsToId = new Map();
    for (const m of tbl.moves) if (m.id !== kPASS) cardsToId.set(m.cards.join(','), m.id);
    if (onProgress) onProgress(0.4);

    let initialized, initializationFailed;
    const startup = new Promise((resolve, reject) => {
      initialized = resolve;
      initializationFailed = reject;
    });
    function fail(error) {
      ready = false;
      initializationFailed(error);
      for (const [, p] of pending) p.reject(error);
      pending.clear();
    }
    worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    worker.onerror = event => fail(new Error(event.message || 'The AI worker could not start'));
    worker.onmessage = (ev) => {
      const msg = ev.data;
      if (msg.type === 'ready') {
        ready = true;
        onProgress?.(1);
        initialized(true);
        return;
      }
      if (msg.type === 'snapshot') {
        pending.get(msg.reqId)?.snapshot?.(msg.info);
        return;
      }
      if (msg.type === 'move' && msg.reqId != null) {
        const p = pending.get(msg.reqId);
        if (p) { pending.delete(msg.reqId); p.resolve(msg.info); }
        const t = msg.info && msg.info.timing;
        if (t) console.log(`[cpu search] ${t.ms} ms, ${t.looks} looks (phase 1: ${t.phase1}), ` +
          `${t.evals} net calls at ${t.msPerEval} ms each, ${t.outsideNetMs} ms outside the net, ` +
          `stopped by ${t.stop}`);
        return;
      }
      if (msg.type === 'belief' && msg.reqId != null) {
        const p = pending.get(msg.reqId);
        if (p) { pending.delete(msg.reqId); p.resolve(msg.probs); }
        return;
      }
      if (msg.type === 'progress') {
        const p = pending.get(msg.reqId);
        if (p && p.onProgress) p.onProgress(msg.done / msg.total);
        return;
      }
      if (msg.type === 'error' && msg.reqId != null) {
        // One search failed or was cancelled; the others are unaffected.
        const p = pending.get(msg.reqId);
        if (p) { pending.delete(msg.reqId); p.reject(new Error(msg.error)); }
        return;
      }
      if (msg.type === 'error') fail(new Error(msg.error));
    };
    return startup;
  }

  // The move id for a 13-count vector of cards (0 / unknown => kPASS).
  function moveIdForCards(counts) {
    return cardsToId.get(counts.join(',')) ?? kPASS;
  }

  // The 13-count card vector a move id plays (all zeros for pass).
  function cardsForMove(id) { return tbl.moves[id].cards; }

  // Full move-table record (combo, rank, cards, …) for a move id.
  function move(id) { return tbl.moves[id]; }

  // Number of legal non-pass plays our hand has against lastMoveId.
  function legalMoveCount(handCounts, lastMoveId) {
    return tbl.computeLegalMoves(handCounts, lastMoveId).filter((m) => m !== kPASS).length;
  }

  // Every legal move id our hand has against lastMoveId (kPASS included when answering).
  function legalMoves(handCounts, lastMoveId) {
    return tbl.computeLegalMoves(handCounts, lastMoveId);
  }

  // Ask the worker to search a position. Resolves to Search.explain()'s summary:
  // `.moveId` is the chosen move (kPASS => pass), the rest is its reasoning.
  //   req = { hand:[13], discard:[13], oppCount, lastMove, history:[ids],
  //           mode: 'single' | 'series', myPts, oppPts, sims? }   (myPts/oppPts = mover's/other's points)
  // Returns a promise with an extra .cancel(), which makes it reject.
  function selectMove(req, onProgress, snapshot) {
    const reqId = ++seq;
    const promise = new Promise((resolve, reject) => {
      pending.set(reqId, { resolve, reject, onProgress, snapshot });
      worker.postMessage({ type: 'move', reqId, ...req });
    });
    promise.cancel = () => {
      if (!pending.has(reqId)) return;
      worker.postMessage({ type: 'cancel', reqId });
      if (req.type !== 'analysis') return;
      pending.get(reqId).reject(new Error('cancelled'));
      pending.delete(reqId);
    };
    return promise;
  }

  // The net's guess at the other player's hand for each position. Resolves to one entry
  // per item: 48 numbers, P(other holds >= k of each rank), or null for older models.
  //   items = [{ mode, myPts, oppPts, hand:[13], discard:[13], oppCount, ownerToMove, history:[ids] }]
  function beliefs(items) {
    const reqId = ++seq;
    const promise = new Promise((resolve, reject) => {
      pending.set(reqId, { resolve, reject });
      worker.postMessage({ type: 'belief', reqId, items });
    });
    promise.cancel = () => {
      if (pending.has(reqId)) worker.postMessage({ type: 'cancel', reqId });
    };
    return promise;
  }

  return {
    init,
    beliefs,
    isReady: () => ready,
    moveIdForCards,
    cardsForMove,
    move,
    legalMoveCount,
    legalMoves,
    selectMove,
    analyse: (req, snapshot) => selectMove({ ...req, type: 'analysis' }, null, snapshot),
    kPASS,
  };
}

const Big2 = createEngine();
window.Big2 = Big2;
export default Big2;
