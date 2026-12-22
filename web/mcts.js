'use strict';
// Plain-tree MCTS — faithful port of src/players/az_search/az_search.cpp for the
// browser. NO transpositions (invalid with move histories): every node has one
// parent. Single game, sims=100, training=false (deterministic opp representative
// = max-prob member), series=null (win_value=1, loss_value=0).
//
// Async eval flow (ONNX runs in the worker): the search is request/response, so
// no blocking needed —
//     for (let s=0; s<sims; ++s) {
//       const req = search.selectLeaf();
//       if (req) search.applyEval(await evalLeaf(req.feat));
//     }
//     search.finalize();           // eval-free forced-WIN proof
//     const move = search.bestMove();
//
// Depth 2 (cfg.depth2): port of the C++ depth2 + blocks + broad search, as the climb
// runs it. Drive it with wantsMore / selectLooks / applyLooks (see runSearch in
// worker.js); selectLooks can ask for several positions at once.
//   phase 1: every root move against every reply (minus the least likely 1%), a move
//            paused while even winning all its unchecked replies could not beat the
//            best finished move. Always completed, even past the budget.
//   phase 2: the rest of the budget by breadth: the top 4, later top 2, finished root
//            moves take turns; below them the likeliest replies, and all our likely
//            answers to a position at once, deeper only into the best answer.
//   The move is the finished root move with the best value.
//
// v1 OMISSIONS vs C++ (endgame strength refinements; core search identical):
//   - opp1 in-tree tablebase (opp1_series_move): series-shed line, skipped.
//   - forced_expand_root NN-valued extension: needs synchronous eval inside the
//     root finalize; skipped (post-budget root refinement only).
// The hand-emptying auto-win and the eval-free root forced-WIN proof ARE ported.

import {
  kSeriesTarget,
  kUs, kPASS, handSize, azTransition, normalizeForcedPass, groupOppMoves,
  seriesValueAfterWin,
} from './engine.js';
import { solveLead, solveResponse, solveDominant, opp1Belief } from './opp1.js';

const COMBO_BOMB = 5, COMBO_FH = 4;

// Group key for hierarchical selection (mirrors az_search.cpp group_key):
// trick type, with full houses / bombs also split by rank.
function groupKey(tbl, moveId) {
  const mv = tbl.moves[moveId];
  if (mv.combo === COMBO_FH || mv.combo === COMBO_BOMB) return mv.combo * 32 + mv.rank;
  return mv.combo;
}

function newNode(st) {
  return {
    st, expanded: false, terminal: false, forcedWinMove: -1,
    nnValue: 0.5, value: 0.5, N: 0, edges: [], groups: [],
    replies: null,      // depth2, opponent nodes below the root: every reply, unmerged
    noReplies: false,   // depth2: opponent node expanded without keeping its replies
    opened: false,      // depth2 phase 2: our likely moves here were asked for at once
    frValid: false, frNext: -1, frScore: 0, frSd: 0,   // frontier cache (frontEval)
  };
}

const edgeN = (e) => (e.child ? e.child.N : 0);

// Complementary error function: series below 2, continued fraction above.
function erfc(x) {
  if (x < 0) return 2 - erfc(-x);
  if (x < 2) {
    let term = x, sum = x;
    for (let k = 1; k < 60; ++k) { term *= -x * x / k; sum += term / (2 * k + 1); }
    return 1 - sum * 2 / Math.sqrt(Math.PI);
  }
  let f = 0;
  for (let k = 60; k > 0; --k) f = (k / 2) / (x + f);
  return Math.exp(-x * x) / (Math.sqrt(Math.PI) * (x + f));
}

// Error of a leaf the net values at v.
const leafErr = (v) => Math.sqrt(Math.max(0, v * (1 - v)));

// Chance that a value `gap` below the best ends above it, both with room sdA, sdB.
function overtake(gap, sdA, sdB, scale) {
  const s = scale * Math.sqrt(sdA * sdA + sdB * sdB) + 1e-3;
  return 0.5 * erfc(gap / (s * Math.SQRT2));
}

export class Search {
  constructor(tbl, rootState, history, cfg) {
    this.tbl = tbl;
    this.checkMove = cfg.checkMove; // analysis only, even below the pruning bound
    this.cPuct = cfg.cPuct ?? 1.5;
    this.sims = cfg.sims ?? 100;
    this.training = cfg.training ?? false;
    // Series win-prob table v[a][b] (50x50) or null. When set, terminal/forced
    // values become V(resulting series state) instead of 1/0 (port of C++
    // cfg_.series). Root player's points come from rootState.myPts/oppPts.
    this.seriesTable = cfg.seriesTable ?? null;
    // The net predicts P(win this hand) and ignores the score, while series
    // terminals are P(win the series). With this set, net outputs are converted
    // to the series scale so the two can be compared. Off = the old mixed scale.
    this.convertNet = cfg.convertNet ?? false;
    // A net trained on series: it sees the real score and its values are already chances
    // to win the series.
    this.seriesNet = !!this.seriesTable && !this.convertNet;
    // Depth 2 (C++ depth2 + blocks + broad) and its settings.
    this.depth2 = cfg.depth2 ?? false;
    this.skipReplies = cfg.skipReplies ?? 0.01;
    this.skipMoves = cfg.skipMoves ?? 0.05;
    this.replyGroup = cfg.replyGroup ?? 8;
    this.blockMin = cfg.blockMin ?? 1;
    this.tau = cfg.tau ?? 0.0455;
    // Second phase by UCB over every root move, paused ones included (C++ ucb_c):
    // value + ucbC * sqrt(ln(T + 1) / (1 + n)). 0: turns among the top 4/2 finished moves.
    this.ucbC = cfg.ucbC ?? 0;
    // Second phase by frontier (C++ SearchConfig::frontier = 3): ask the position,
    // anywhere below a finished root move, with the largest relevance x reach x leaf
    // error. Overrides ucbC.
    this.frontier = cfg.frontier ?? false;
    this.frSd = cfg.frSd ?? 1;
    // Stop once the leader's value - stopK * room to move beats every other move's
    // value + stopK * room (C++ stop_k). 0: off.
    this.stopK = cfg.stopK ?? 0;
    this.stopChecked = 0;
    this.settled = false;      // nothing left worth asking
    // Proven wins at every node of ours (forcedWin): how many moves they could answer
    // a proven line may contain. 0: only unbeatable moves.
    this.proofBeatable = cfg.proofBeatable ?? 1;
    this.proofHand = cfg.proofHand ?? 8;   // ... with at most this many cards of ours; above it 0
    if (this.seriesNet) {
      // As in C++: how much a hand is won by matters, so stop only at a win where they can
      // do nothing but pass. The early stop and the frontier are tuned for values from 0 to 1.
      this.proofBeatable = 0;
      this.stopK = 0;
      this.frontier = false;
    }
    this.looks = 0;            // net positions asked for (or steps without any)
    this.phase1Looks = -1;     // looks when phase 2 began
    this.contenderLooks = [];  // per root edge: phase-2 looks
    this.batch = [];           // nodes awaiting applyLooks, children of path's end
    this.history = history.slice();   // game move ids up to (excl.) the root
    this.path = [];
    this.pathTokens = [];
    this.pending = null;
    this.root = newNode(rootState);
    // cPuct is tuned for values spanning 0..1. Series values span far less (about
    // 0.1 at 0-0), so shrink the prior bonus to match or it swamps the values.
    this.valueRange = (this.convertNet && this.seriesTable)
      ? Math.max(this.winValue(rootState) - this.lossValue(rootState), 1e-6) : 1;
    this.cPuct *= this.valueRange;
    this.finalizeTerminal(this.root);
  }

  // No series table => legacy single-game objective (win=1, loss=0).
  // With a table, value = P(root player wins the series) after this game ends.
  winValue(s) {
    if (!this.seriesTable) return 1.0;
    // Root player wins; opponent is the loser holding s.oppSize cards.
    return seriesValueAfterWin(this.seriesTable, s.myPts, s.oppPts, s.oppSize);
  }

  lossValue(s) {
    if (!this.seriesTable) return 0.0;
    // Opponent wins; root player is the loser holding hand_size(ourHand) cards.
    return 1.0 - seriesValueAfterWin(this.seriesTable, s.oppPts, s.myPts,
                                     handSize(s.ourHand));
  }

  finalizeTerminal(n) {
    if (handSize(n.st.ourHand) === 0) { n.terminal = true; n.expanded = true; n.nnValue = n.value = this.winValue(n.st); }
    else if (n.st.oppSize === 0) { n.terminal = true; n.expanded = true; n.nnValue = n.value = this.lossValue(n.st); }
    else if (n.st.side === kUs) {
      // A proven win (forcedWin) needs no net and no search, wherever it is in the tree.
      const w = this.forcedWin(n.st, handSize(n.st.ourHand) <= this.proofHand ? this.proofBeatable : 0);
      if (w.move !== -1) {   // valued at the fewest cards they can keep
        n.terminal = true; n.expanded = true; n.forcedWinMove = w.move;
        n.nnValue = n.value = this.winValue({ ...n.st, oppSize: w.oppLeft });
      }
    }
  }

  expandPlayer(n, policy138) {
    const tbl = this.tbl;
    const ourSize = handSize(n.st.ourHand);
    const legal = tbl.computeLegalMoves(n.st.ourHand, n.st.lastMove);

    // Auto-win: any move that empties our hand wins outright. Prefer largest, lowest id.
    let win = -1, winCards = -1;
    for (const m of legal) {
      if (m === kPASS) continue;
      const c = tbl.moves[m].total;
      if (c === ourSize && c > winCards) { win = m; winCards = c; }
    }
    if (win !== -1) {
      n.terminal = true; n.forcedWinMove = win;
      // All hand-emptying moves leave opp at the same size => identical value.
      n.nnValue = n.value = this.winValue(n.st);
      return;
    }

    // Opp-has-1-card endgame: pin the exact, series-aware solver line. A 1-card
    // opponent can't beat any multi-card combo; the solver also handles straights
    // (brute-force over straight packings) and the response position (point 7),
    // and is belief-free wherever a k-dominating line exists. See web/opp1.js
    // (port of src/core/opp1_solver). Replaces the straight-blind opp1SeriesMove.
    // A series net takes a line only if it dominates; otherwise search and net decide.
    if (n.st.oppSize === 1) {
      const belief = opp1Belief(tbl, n.st.ourHand, n.st.discard);
      let mv;
      if (this.seriesNet) {
        mv = solveDominant(tbl, n.st.ourHand, n.st.lastMove, belief) ?? kPASS;
      } else {
        const sol = (n.st.lastMove === kPASS)
          ? solveLead(tbl, n.st.ourHand, belief, this.seriesTable, n.st.myPts, n.st.oppPts)
          : solveResponse(tbl, n.st.ourHand, n.st.lastMove, belief, this.seriesTable, n.st.myPts, n.st.oppPts);
        mv = sol.moves.length ? sol.moves[0] : kPASS;
      }
      if (mv !== kPASS) {
        n.solved = true;   // pinned by the exact solver, not searched (see explain)
        n.edges.push({ moveId: mv, prior: 1.0, child: null, fusedPass: false, moveValue: 0.5 });
        this.buildGroups(n);
        return;
      }
    }

    // Factored composed-logit masked softmax over the legal concrete moves.
    let maxl = -1e30;
    for (const m of legal) maxl = Math.max(maxl, tbl.composedLogit(m, policy138));
    let sum = 0;
    for (const m of legal) {
      const e = Math.exp(tbl.composedLogit(m, policy138) - maxl);
      n.edges.push({ moveId: m, prior: e, child: null, fusedPass: false, moveValue: 0.5 });
      sum += e;
    }
    if (sum > 0) for (const e of n.edges) e.prior /= sum;
    this.buildGroups(n);
  }

  expandOpp(n, qa, behavior, keepReplies = true) {
    const tbl = this.tbl;
    const poss = tbl.computePossibleMoves(n.st.ourHand, n.st.discard, n.st.oppSize,
                                          n.st.lastMove, false);
    // Behavior priors (masked softmax over the opp head logits of the plausible set).
    // Training counts each output once, so moves sharing one split its probability.
    const sharing = new Map();
    for (const m of poss) { const k = tbl.moves[m].oppHead; sharing.set(k, (sharing.get(k) ?? 0) + 1); }
    let maxl = -1e30;
    for (const m of poss) maxl = Math.max(maxl, behavior[tbl.moves[m].oppHead]);
    let sum = 0;
    const probs = [];
    for (const m of poss) {
      const k = tbl.moves[m].oppHead;
      const e = Math.exp(behavior[k] - maxl) / sharing.get(k);
      probs.push(e); sum += e;
    }
    if (sum > 0) for (let i = 0; i < probs.length; ++i) probs[i] /= sum;
    // Spending their last card wins them the game: no estimate needed.
    const moveValue = (m) => (tbl.moves[m].total === n.st.oppSize
      ? this.lossValue(n.st) : qa[tbl.moves[m].oppHead]);

    if (this.depth2 && keepReplies)
      n.replies = poss.map((m, i) => ({ moveId: m, prior: probs[i], moveValue: moveValue(m) }));
    if (n.noReplies) {   // looked at before: only the replies were missing
      n.noReplies = false;
      this.unmerge(n);
      return;
    }
    n.noReplies = this.depth2 && !keepReplies;

    // Collapse response-equivalent classes; one edge per class with summed prob.
    // Play-time (training=false): representative = max-probability member.
    const classes = groupOppMoves(tbl, n.st.ourHand, poss, probs, n.st.oppSize, this.seriesNet);
    for (const c of classes) {
      if (c.moves.length === 0) continue;
      let psum = 0; for (const p of c.probs) psum += p;
      let rep = c.moves[0], bestP = -1;
      for (let i = 0; i < c.moves.length; ++i) if (c.probs[i] > bestP) { bestP = c.probs[i]; rep = c.moves[i]; }
      n.edges.push({ moveId: rep, prior: psum, child: null, fusedPass: false, moveValue: 0.5,
                     members: c.moves, memberProbs: c.probs });
    }
    this.buildGroups(n);

    // Control-variate leaf value: prior-weighted mean of per-move q_a baselines.
    let v = 0;
    for (const e of n.edges) {
      e.moveValue = moveValue(e.moveId);
      v += e.prior * e.moveValue;
    }
    n.nnValue = n.value = n.edges.length === 0 ? 0.5 : v;
  }

  buildGroups(n) {
    const tbl = this.tbl;
    n.groups = [];
    if (n.st.side !== kUs) {
      // Opponent node: flat 2-level grouping by trick type (FH/bombs by rank).
      for (let i = 0; i < n.edges.length; ++i) {
        const k = groupKey(tbl, n.edges[i].moveId);
        let g = n.groups.find((eg) => eg.key === k);
        if (!g) { g = { key: k, idx: [], sub: [], priorSum: 0 }; n.groups.push(g); }
        g.idx.push(i); g.priorSum += n.edges[i].prior;
      }
      return;
    }
    // Player node: factored 3-level tree — family -> subgroup -> leaf.
    for (let i = 0; i < n.edges.length; ++i) {
      const fam = tbl.moves[n.edges[i].moveId].family;
      const sk = tbl.moves[n.edges[i].moveId].subKey;
      let g = n.groups.find((eg) => eg.key === fam);
      if (!g) { g = { key: fam, idx: [], sub: [], priorSum: 0 }; n.groups.push(g); }
      g.priorSum += n.edges[i].prior;
      let sg = g.sub.find((s) => s.key === sk);
      if (!sg) { sg = { key: sk, idx: [], sub: [], priorSum: 0 }; g.sub.push(sg); }
      sg.priorSum += n.edges[i].prior;
      sg.idx.push(i);
    }
  }

  // Opponent: flat 2-level most-undersampled selection (prob / (visits+1)).
  selectOpp(n) {
    let bg = null, bgScore = -1e30;
    for (const g of n.groups) {
      let Ng = 0; for (const i of g.idx) Ng += edgeN(n.edges[i]);
      const score = g.priorSum / (Ng + 1);
      if (score > bgScore) { bgScore = score; bg = g; }
    }
    let best = null, bestScore = -1e30;
    for (const i of bg.idx) {
      const e = n.edges[i];
      const score = e.prior / (edgeN(e) + 1);
      if (score > bestScore) { bestScore = score; best = e; }
    }
    return best;
  }

  // Player: hierarchical PUCT down the factored tree (conditional priors, max-Q).
  selectPlayer(n) {
    const c = this.cPuct;
    const childQ = (e) => (e.child && e.child.expanded) ? e.child.value : n.value;
    // Level 1: family.
    let Ntot = 0; for (const e of n.edges) Ntot += edgeN(e);
    const sqTot = Math.sqrt(Ntot + 1.0);
    let bg = null, bgs = -1e30;
    for (const g of n.groups) {
      let Ng = 0, Qg = -1.0;
      for (const sg of g.sub) for (const i of sg.idx) { Ng += edgeN(n.edges[i]); Qg = Math.max(Qg, childQ(n.edges[i])); }
      const score = Qg + c * g.priorSum * sqTot / (1.0 + Ng);
      if (score > bgs) { bgs = score; bg = g; }
    }
    // Level 2: subgroup (conditional prior within family).
    let NgF = 0; for (const sg of bg.sub) for (const i of sg.idx) NgF += edgeN(n.edges[i]);
    const sqG = Math.sqrt(NgF + 1.0);
    const invBg = bg.priorSum > 0 ? 1.0 / bg.priorSum : 0;
    let bsg = null, bsgs = -1e30;
    for (const sg of bg.sub) {
      let Ns = 0, Qs = -1.0;
      for (const i of sg.idx) { Ns += edgeN(n.edges[i]); Qs = Math.max(Qs, childQ(n.edges[i])); }
      const pcond = sg.priorSum * invBg;
      const score = Qs + c * pcond * sqG / (1.0 + Ns);
      if (score > bsgs) { bsgs = score; bsg = sg; }
    }
    // Level 3: leaf edge (conditional prior within subgroup).
    let Ns = 0; for (const i of bsg.idx) Ns += edgeN(n.edges[i]);
    const sqS = Math.sqrt(Ns + 1.0);
    const invSg = bsg.priorSum > 0 ? 1.0 / bsg.priorSum : 0;
    let best = null, bes = -1e30;
    for (const i of bsg.idx) {
      const e = n.edges[i];
      const pcond = e.prior * invSg;
      const score = childQ(e) + c * pcond * sqS / (1.0 + edgeN(e));
      if (score > bes) { bes = score; best = e; }
    }
    return best;
  }

  selectEdge(n) {
    if (n.edges.length === 0) return null;
    if (n.groups.length === 0) this.buildGroups(n);
    return (n.st.side === kUs) ? this.selectPlayer(n) : this.selectOpp(n);
  }

  resolveChild(parent, e) {
    if (e.child) return e.child;
    const raw = azTransition(this.tbl, parent.st, e.moveId);
    const cs = azTransition(this.tbl, parent.st, e.moveId); // independent copy to normalize
    normalizeForcedPass(this.tbl, cs);
    e.fusedPass = (cs.side !== raw.side);
    const c = newNode(cs);
    this.finalizeTerminal(c);
    e.child = c;
    return c;
  }

  // Net input for node n reached by `path` (move ids from the root).
  features(n, path) {
    const st = n.st;
    return {
      ourHand: st.ourHand,
      oppMax: this.tbl.oppMaxCounts(st.ourHand, st.discard),
      oppSize: st.oppSize,
      ourSize: handSize(st.ourHand),
      ownerToMove: st.side === kUs,
      // A single-game net always sees 49-49, where a win is the series; the real
      // score enters when its value is converted (expand).
      myPts: this.convertNet ? kSeriesTarget - 1 : st.myPts | 0,
      oppPts: this.convertNet ? kSeriesTarget - 1 : st.oppPts | 0,
      pathTokens: path.slice(),
      tokens: this.history.concat(path), // full move-id sequence
    };
  }

  // Returns { needsEval:true, feat } or null (terminal / backed-up, no eval).
  selectLeaf() {
    this.path = [];
    this.pathTokens = [];
    ++this.looks;
    let forcedReply = -1;
    let cur = this.root;
    for (;;) {
      this.path.push(cur);
      if (cur.terminal) { this.backup(); return null; }
      if (!cur.expanded) {
        this.pending = cur;
        return { needsEval: true, feat: this.features(cur, this.pathTokens) };
      }
      let e = null;
      if (this.depth2 && cur === this.root) {
        const r = this.nextUnchecked();
        e = r.edge; forcedReply = r.reply;
        if (!e) {
          if (this.phase1Looks < 0) this.phase1Looks = this.looks - 1;
          e = this.selectContender();
          if (e) ++this.contenderLooks[this.root.edges.indexOf(e)];
        }
      } else if (forcedReply >= 0) {
        e = cur.edges[forcedReply];
        forcedReply = -1;
      } else {
        e = this.selectEdge(cur);
      }
      if (!e) { this.backup(); return null; }
      cur = this.resolveChild(cur, e);
      this.pathTokens.push(e.moveId);
      if (e.fusedPass) this.pathTokens.push(kPASS);
    }
  }

  // ---- depth 2 (port of the C++ depth2 + blocks + broad search) --------------

  // Split merged replies back into one edge each; the searched one keeps its subtree.
  unmerge(n) {
    n.frValid = false;
    if (n.st.side === kUs || !n.replies) return;
    const edges = n.replies.map((r) => {
      const old = n.edges.find((o) => o.moveId === r.moveId);
      return { moveId: r.moveId, prior: r.prior, child: old ? old.child : null,
               fusedPass: old ? old.fusedPass : false, moveValue: r.moveValue,
               members: [r.moveId], memberProbs: [r.prior] };
    });
    edges.sort((a, b) => b.prior - a.prior);   // stable in JS, as in C++
    n.edges = edges;
    n.replies = null;
    n.groups = [];
    this.recomputeValue(n);
  }

  // Replies from this index on (sorted by probability) are too unlikely to look at.
  skippedFrom(n) {
    let tail = n.edges.length;
    for (let p = 0; tail > 1; --tail) if ((p += n.edges[tail - 1].prior) > this.skipReplies) break;
    return tail;
  }

  // Best case of an expanded opponent node: unchecked replies all count as wins.
  replyBound(n) {
    const win = this.winValue(n.st);
    let v = 0, next = -1;
    const tail = this.skippedFrom(n);
    n.edges.forEach((e, i) => {
      if (e.child && e.child.expanded) v += e.prior * e.child.value;
      else if (i >= tail || this.tbl.moves[e.moveId].total === n.st.oppSize) v += e.prior * e.moveValue;
      else { v += e.prior * win; if (next === -1) next = i; }
    });
    return { bestCase: v, nextReply: next };
  }

  // Every reply to this root move is checked.
  finished(e) {
    if (!e.child || !e.child.expanded) return false;
    if (e.child.terminal || e.child.st.side === kUs) return true;   // a win, or a forced pass
    return this.replyBound(e.child).nextReply === -1;
  }

  // Phase 1: the root move to look at next ({edge:null} when all are finished or
  // paused); reply = edge index below it, -1 to look at the move itself; bar = value
  // of the best finished move (-1: none yet).
  nextUnchecked() {
    let best = -1;
    const open = [];
    for (const e of this.root.edges) {
      if (!e.child || !e.child.expanded) { open.push([e, { bestCase: 2, nextReply: -1 }]); continue; }
      if (!e.child.terminal && e.child.st.side !== kUs) {
        this.unmerge(e.child);
        const b = this.replyBound(e.child);
        if (b.nextReply !== -1) { open.push([e, b]); continue; }
      }
      best = Math.max(best, e.child.value);
    }
    let pick = null, reply = -1;   // likeliest move first, so that the bar is high early
    for (const [e, b] of open)
      if ((b.bestCase > best || e.moveId === this.checkMove) && (!pick || e.prior > pick.prior)) { pick = e; reply = b.nextReply; }
    return { edge: pick, reply, bar: best };
  }

  // Phase 2: the four best finished moves share the first half of what is left of
  // the budget, the best two the second half. Priors play no part.
  selectUcb(finishedOnly) {
    while (this.contenderLooks.length < this.root.edges.length) this.contenderLooks.push(0);
    const lg = Math.log(this.contenderLooks.reduce((a, b) => a + b, 0) + 1);
    let pick = null, best = -1e9;
    this.root.edges.forEach((e, i) => {
      if (!e.child || !e.child.expanded || e.child.terminal) return;
      if (finishedOnly && !this.finished(e)) return;
      const u = e.child.value + this.ucbC * Math.sqrt(lg / (1 + this.contenderLooks[i]));
      if (u > best) { best = u; pick = e; }
    });
    return pick;
  }

  selectContender() {
    if (this.ucbC > 0) return this.selectUcb(true);
    let top = this.root.edges.filter((e) => this.finished(e) && !e.child.terminal);
    if (top.length === 0) return null;
    top.sort((a, b) => b.child.value - a.child.value);
    const late = 2 * this.looks > this.sims + this.phase1Looks;
    top = top.slice(0, late ? 2 : 4);
    while (this.contenderLooks.length < this.root.edges.length) this.contenderLooks.push(0);
    const idx = (e) => this.root.edges.indexOf(e);
    return top.reduce((a, b) => (this.contenderLooks[idx(b)] < this.contenderLooks[idx(a)] ? b : a));
  }

  // False once `looks` are enough. Depth 2 always completes its first phase.
  wantsMore(looks) {
    if (this.settled) return false;
    if (this.stopK > 0 && this.depth2 && this.phase1Looks >= 0 && looks < this.sims &&
        looks - this.stopChecked >= 16) {
      this.stopChecked = looks;
      if (this.confident()) { this.settled = true; return false; }
    }
    if (looks < this.sims) return true;
    if (!this.depth2 || this.root.terminal || this.phase1Looks >= 0) return false;
    if (!this.root.expanded) return true;
    return this.nextUnchecked().edge !== null;
  }

  // Room to move (standard deviation) of a node's value: a net value v may be off by
  // sqrt(v(1-v)), a finished game by 0; opponent replies combine by chance as
  // independent errors, our node is as unsure as its best looked-at answer.
  uncertainty(n) {
    if (!n || !n.expanded) return 0.5;
    if (n.terminal || n.forcedWinMove !== -1) return 0;
    if (n.st.side === kUs) {
      let best = null;
      for (const e of n.edges)
        if (e.child && e.child.expanded && (!best || e.child.value > best.value)) best = e.child;
      return best ? this.uncertainty(best) : leafErr(n.nnValue);
    }
    let v = 0;
    for (const e of n.edges) {
      let d;
      if (e.child && e.child.expanded) d = this.uncertainty(e.child);
      else if (this.tbl.moves[e.moveId].total === n.st.oppSize) d = 0;
      else d = leafErr(e.moveValue);
      v += e.prior * e.prior * d * d;
    }
    return Math.sqrt(v);
  }

  // The leader is safe: no other root move can still be expected to pass it.
  confident() {
    let lead = null;
    for (const e of this.root.edges)
      if (this.finished(e) && (!lead || e.child.value > lead.child.value)) lead = e;
    if (!lead) return false;
    const lo = lead.child.value - this.stopK * this.uncertainty(lead.child);
    for (const e of this.root.edges) {
      if (e === lead) continue;
      if (!e.child || !e.child.expanded) return false;
      const hi = this.finished(e) ? e.child.value + this.stopK * this.uncertainty(e.child)
                                  : this.replyBound(e.child).bestCase;
      if (hi >= lo) return false;
    }
    return true;
  }

  // A subtree's best score of a position to ask and its room to move, cached in the
  // node. next: index of the edge toward that position; -2 at our node: open it.
  frontEval(n) {
    if (!n || n.terminal || n.forcedWinMove !== -1 || !n.expanded) return { score: 0, sd: 0 };
    if (n.frValid) return { score: n.frScore, sd: n.frSd };
    let score = 0, sd = 0, next = -1;
    if (n.st.side === kUs) {
      const open = n.opened &&
        Search.likelyEdges(n, this.skipMoves).every((e) => e.child && e.child.expanded);
      if (!open) {
        score = sd = leafErr(n.nnValue);
        next = -2;
      } else {
        const kids = new Array(n.edges.length);
        let best = -1;
        n.edges.forEach((e, i) => {
          if (!e.child || !e.child.expanded) return;
          kids[i] = this.frontEval(e.child);
          if (best < 0 || e.child.value > n.edges[best].child.value) best = i;
        });
        if (best >= 0) {
          const vb = n.edges[best].child.value, sdb = kids[best].sd;
          sd = sdb;
          n.edges.forEach((e, i) => {
            if (!kids[i]) return;
            // The best move's own error counts fully; a rival's by its chance to overtake.
            const rel = i === best ? 1 : overtake(vb - e.child.value, kids[i].sd, sdb, this.frSd);
            if (rel * kids[i].score > score) { score = rel * kids[i].score; next = i; }
          });
        }
      }
    } else {
      let v = 0;
      const tail = this.skippedFrom(n);   // edges are sorted by prior here
      n.edges.forEach((e, i) => {
        let sc = 0, d = 0;
        if (this.tbl.moves[e.moveId].total === n.st.oppSize) {
          // they go out: known
        } else if (e.child && e.child.expanded) {
          const k = this.frontEval(e.child);
          d = k.sd; sc = k.score;
        } else {
          d = leafErr(e.moveValue);
          sc = e.child && e.child.terminal ? 0 : d;
        }
        v += e.prior * e.prior * d * d;
        if (i < tail && e.prior * sc > score) { score = e.prior * sc; next = i; }
      });
      sd = Math.sqrt(v);
    }
    n.frValid = true; n.frScore = Math.fround(score); n.frSd = Math.fround(sd); n.frNext = next;
    return { score, sd };
  }

  // One frontier step. False: nothing worth asking.
  askFrontier(out) {
    const kids = [];
    let lead = null;
    for (const e of this.root.edges) {
      if (!this.finished(e)) continue;   // paused moves wait
      kids.push({ e, k: this.frontEval(e.child) });
      if (!lead || e.child.value > lead.child.value) lead = e;
    }
    if (!lead) return false;
    let leadSd = 0, v2 = -1, sd2 = 0;
    for (const { e, k } of kids) {
      if (e === lead) leadSd = k.sd;
      else if (e.child.value > v2) { v2 = e.child.value; sd2 = k.sd; }
    }
    if (v2 < 0) return false;   // one move: nothing to decide
    let top = null, best = 0;
    for (const { e, k } of kids) {
      const rel = e === lead ? overtake(lead.child.value - v2, leadSd, sd2, this.frSd)
                             : overtake(lead.child.value - e.child.value, k.sd, leadSd, this.frSd);
      if (rel * k.score > best) { best = rel * k.score; top = e; }
    }
    if (!top) return false;
    this.stepInto(top);
    const room = () => this.looks + out.length < this.sims;
    for (;;) {
      const n = this.path[this.path.length - 1];
      n.frValid = false;
      if (n.st.side === kUs && n.frNext === -2) {   // open it
        n.opened = true;   // likeliest first; past the budget the rest wait
        for (const e of Search.likelyEdges(n, this.skipMoves))
          if ((!e.child || !e.child.expanded) && (out.length === 0 || room())) this.ask(e, out);
        break;
      }
      if (n.frNext < 0) break;
      const next = n.edges[n.frNext];
      if (n.st.side !== kUs && (!next.child || !next.child.expanded)) {
        // the chosen reply, and with it the likeliest other unasked ones of this node
        this.ask(next, out);
        const tail = this.skippedFrom(n);
        for (let i = 0; i < tail && out.length < this.replyGroup && room(); ++i) {
          const e = n.edges[i];
          if (e !== next && (!e.child || !e.child.expanded) && this.tbl.moves[e.moveId].total !== n.st.oppSize)
            this.ask(e, out);
        }
        break;
      }
      this.stepInto(next);
    }
    for (const n of this.path) n.frValid = false;
    while (this.contenderLooks.length < this.root.edges.length) this.contenderLooks.push(0);
    this.contenderLooks[this.root.edges.indexOf(top)] += Math.max(1, out.length);
    return true;
  }

  // Add child of the path's end to the batch unless the game is over there.
  ask(e, out) {
    const fresh = !e.child;
    const c = this.resolveChild(this.path[this.path.length - 1], e);
    if (c.expanded && !c.noReplies) {   // the game is over there, or proven: nothing to ask
      // A child born finished (a proven win) gets no answer and so no backup: count
      // it now, or the values above it stay stale.
      if (fresh) for (let i = this.path.length - 1; i >= 0; --i) this.recomputeValue(this.path[i]);
      return;
    }
    const path = this.pathTokens.concat(e.fusedPass ? [e.moveId, kPASS] : [e.moveId]);
    out.push(this.features(c, path));
    this.batch.push(c);
  }

  stepInto(e) {
    this.path.push(e.child);
    this.pathTokens.push(e.moveId);
    if (e.fusedPass) this.pathTokens.push(kPASS);
  }

  // Edges by probability, without the least likely ones that together have at most `skip`.
  static likelyEdges(n, skip) {
    const es = n.edges.slice().sort((a, b) => b.prior - a.prior);
    for (let p = 0; es.length > 1; es.pop()) if ((p += es[es.length - 1].prior) > skip) break;
    return es;
  }

  // One phase-2 step.
  askBroad(out) {
    const top = this.selectContender();
    if (!top) return;
    this.stepInto(top);
    for (;;) {
      const n = this.path[this.path.length - 1];
      if (n.terminal) break;
      let next = null;
      if (n.st.side === kUs) {
        if (!n.opened) {
          n.opened = true;
          for (const e of Search.likelyEdges(n, this.skipMoves))
            if (!e.child || !e.child.expanded) this.ask(e, out);
          if (out.length) break;
        }
        for (const e of n.edges)
          if (e.child && e.child.expanded && (!next || e.child.value > next.child.value)) next = e;
      } else {
        const es = Search.likelyEdges(n, this.skipReplies)
          .filter((e) => this.tbl.moves[e.moveId].total !== n.st.oppSize);   // value is known
        let best = -1;
        for (const e of es) { const w = e.prior / (edgeN(e) + 1); if (w > best) { best = w; next = e; } }
        if (next && (!next.child || !next.child.expanded)) {
          for (const e of es)
            if (out.length < this.replyGroup && (!e.child || !e.child.expanded)) this.ask(e, out);
          if (out.length) break;
        }
      }
      if (!next) break;
      this.stepInto(next);
    }
    this.contenderLooks[this.root.edges.indexOf(top)] += Math.max(1, out.length);
  }

  // Every position that can be asked about at once (empty: the step needed no net).
  // Depth 2: first all root moves, then replies to one move at a time, then phase 2.
  // Otherwise one leaf, as selectLeaf().
  selectLooks() {
    const out = [];
    this.batch = [];
    if (this.depth2 && this.root.expanded && !this.root.terminal) {
      this.path = [this.root];
      this.pathTokens = [];
      for (const e of this.root.edges)
        if (!e.child || !e.child.expanded || e.child.noReplies) this.ask(e, out);
      if (out.length === 0) {
        const { edge: mv, reply, bar } = this.nextUnchecked();
        if (mv && reply >= 0) {
          this.stepInto(mv);
          const n = mv.child;
          const tail = this.skippedFrom(n);
          const win = this.winValue(n.st);
          let expected = this.replyBound(n).bestCase;   // the bound after these looks
          for (let i = 0; i < tail; ++i) {
            if (expected <= bar && out.length >= this.blockMin) break;
            const e = n.edges[i];
            if ((e.child && e.child.expanded) || this.tbl.moves[e.moveId].total === n.st.oppSize) continue;
            this.ask(e, out);
            // A reply proven a win for us adds nothing to look at; others are guessed
            // at the net's own value for them.
            expected -= e.prior * (win - (e.child.expanded ? e.child.value : e.moveValue));
          }
        } else if (!mv) {
          if (this.phase1Looks < 0) this.phase1Looks = this.looks;
          if (this.frontier) {
            const found = this.askFrontier(out);
            if (out.length) { this.looks += out.length; return out; }
            if (found) { ++this.looks; this.backup(); return out; }   // only proven wins asked
            this.path = [this.root];   // nothing worth asking by frontier: the plain path
            this.pathTokens = [];
          }
          // UCB may pick a paused move: look at its unchecked replies first.
          const u = this.ucbC > 0 ? this.selectUcb(false) : null;
          if (u && !this.finished(u)) {
            this.stepInto(u);
            const n = u.child, tail = this.skippedFrom(n);
            for (let i = 0; i < tail && out.length < this.replyGroup; ++i) {
              const e = n.edges[i];
              if ((e.child && e.child.expanded) || this.tbl.moves[e.moveId].total === n.st.oppSize) continue;
              this.ask(e, out);
            }
            this.contenderLooks[this.root.edges.indexOf(u)] += Math.max(1, out.length);
            if (out.length === 0) { ++this.looks; return out; }
            this.looks += out.length;
            return out;
          }
          this.askBroad(out);
          if (out.length === 0) { ++this.looks; this.backup(); return out; }
        }
      }
      if (out.length) { this.looks += out.length; return out; }
    }
    const req = this.selectLeaf();
    if (req && req.needsEval) out.push(req.feat);
    return out;
  }

  // Answers in the order selectLooks() asked.
  applyLooks(answers) {
    if (this.batch.length === 0) { this.applyEval(answers[0]); return; }
    const parent = this.path[this.path.length - 1];
    this.batch.forEach((n, i) => { this.expand(n, answers[i], parent === this.root); n.N += 1; });
    for (const n of this.path) n.N += this.batch.length - 1;
    this.backup();   // counts the remaining one
    this.batch = [];
  }

  recomputeValue(n) {
    n.frValid = false;   // what hangs below changed
    if (n.terminal || !n.expanded) return;
    if (n.st.side === kUs) {
      let best = -1.0, any = false;
      for (const e of n.edges) if (e.child && e.child.expanded) { best = Math.max(best, e.child.value); any = true; }
      if (this.depth2 && n === this.root) {   // half-checked moves do not set the value
        let done = -1;
        for (const e of n.edges) if (this.finished(e)) done = Math.max(done, e.child.value);
        if (done >= 0) best = done;
      }
      n.value = any ? best : n.nnValue;
    } else {
      if (n.edges.length === 0) { n.value = n.nnValue; return; }
      let v = 0;
      for (const e of n.edges) v += e.prior * ((e.child && e.child.expanded) ? e.child.value : e.moveValue);
      n.value = v;
    }
  }

  backup() {
    for (const n of this.path) n.N += 1;
    for (let i = this.path.length - 1; i >= 0; --i) this.recomputeValue(this.path[i]);
  }

  // netEval = { value, policy:[138], behavior:[458], qa:[458] }. No backup.
  expand(n, netEval, keepReplies) {
    n.expanded = true;
    n.frValid = false;
    if (this.convertNet && this.seriesTable) {
      const win = this.winValue(n.st), loss = this.lossValue(n.st);
      const conv = (p) => loss + p * (win - loss);
      netEval = { ...netEval, value: conv(netEval.value), qa: Array.from(netEval.qa, conv) };
    }
    if (n.st.side === kUs) {
      n.nnValue = netEval.value; n.value = netEval.value;
      this.expandPlayer(n, netEval.policy);
    } else {
      this.expandOpp(n, netEval.qa, netEval.behavior, keepReplies);
    }
  }

  applyEval(netEval) {
    // Without depth 2 every node keeps its replies (they are only read there).
    this.expand(this.pending, netEval, !this.depth2 || this.path.length <= 2);
    this.backup();
    this.pending = null;
  }

  // ---- forced-win proof (eval-free), ported from find_forced_win ----------
  oppUpperBound(hand, discard) {
    const ub = new Array(13);
    for (let r = 0; r < 13; ++r) ub[r] = this.tbl.maxDeck[r] - hand[r] - discard[r];
    return ub;
  }

  // Port of prove_forced_win (src/core/util.cpp). A proven win for us from st,
  // leading or answering: the line may contain up to `beatable` moves they could
  // answer, provided every answer they could hold (passing included) still leaves
  // us a proven win. Our own passes are not tried. Returns { move, oppLeft }: the
  // first move and the fewest cards they can be held to when we go out (the line
  // keeping the most is chosen); move -1 when nothing is proven within `budget`.
  forcedWin(st, beatable = this.proofBeatable, budget = 2000) {
    const none = { move: -1, oppLeft: -1 };
    if (st.side !== kUs) return none;   // proves only our own wins
    const tbl = this.tbl, memo = new Map();
    let left = budget;
    const play = (h, d, m) => {
      const c = tbl.moves[m].cards, nh = h.slice(), nd = d.slice();
      for (let r = 0; r < 13; ++r) { nh[r] -= c[r]; nd[r] += c[r]; }
      return [nh, nd];
    };
    // Us to move: the fewest cards we can hold them to when we go out, -1 if unproven.
    const ours = (h, d, opp, last, k, out) => {
      const key = `${h.join('')}|${d.join('')}|${opp}|${last}|${k}`;
      if (!out && memo.has(key)) return memo.get(key);
      if (--left < 0) return -1;
      const hs = handSize(h);
      const legal = tbl.computeLegalMoves(h, last).filter((m) => m !== kPASS)
        .sort((a, b) => tbl.moves[b].total - tbl.moves[a].total || a - b);
      const ub = this.oppUpperBound(h, d);
      let best = -1, bestMove = -1;
      for (const m of legal) {
        if (tbl.moves[m].total === hs) { best = opp; bestMove = m; break; }
        const [nh, nd] = play(h, d, m);
        let v;
        if (!tbl.opponentCanRespond(m, ub, opp)) v = ours(nh, nd, opp, kPASS, k, null);
        else if (k === 0) continue;
        else v = theirs(nh, nd, opp, m, k - 1);
        if (v > best) { best = v; bestMove = m; if (best === opp) break; }   // cannot keep more
      }
      memo.set(key, best);   // a failure for lack of budget too: less complete, never wrong
      if (out) out.move = bestMove;
      return best;
    };
    // Them to move, answering our move m: the worst case over everything they could do.
    const theirs = (h, d, opp, m, k) => {
      let worst = ours(h, d, opp, kPASS, k, null);   // they pass
      if (worst < 0) return -1;
      for (const r of tbl.computePossibleMoves(h, d, opp, m, false)) {
        if (r === kPASS) continue;
        const c = tbl.moves[r].total;
        if (c >= opp) return -1;   // they go out
        const nd = d.slice(), rc = tbl.moves[r].cards;
        for (let i = 0; i < 13; ++i) nd[i] += rc[i];
        const v = ours(h, nd, opp - c, r, k, null);
        if (v < 0) return -1;
        worst = Math.min(worst, v);
      }
      return worst;
    };
    const out = { move: -1 };
    const l = ours(st.ourHand.slice(), st.discard.slice(), st.oppSize, st.lastMove, beatable, out);
    return l >= 0 ? { move: out.move, oppLeft: l } : none;
  }

  // Also done when the root is made; kept for a root that came from elsewhere.
  applyRootForcedWin() {
    const n = this.root;
    if (n.terminal) return;
    const w = this.forcedWin(n.st);
    if (w.move !== -1) { n.forcedWinMove = w.move; n.value = this.winValue({ ...n.st, oppSize: w.oppLeft }); }
  }

  finalize() { this.applyRootForcedWin(); }

  bestMove() {
    const n = this.root;
    if (n.forcedWinMove !== -1) return n.forcedWinMove;
    if (this.depth2) {   // the finished move with the best value
      let top = null;
      for (const e of n.edges)
        if (this.finished(e) && (!top || e.child.value > top.child.value ||
                                 (e.child.value === top.child.value && e.prior > top.prior))) top = e;
      if (top) return top.moveId;
    }
    let best = -1, bestN = -1, bestPrior = -1;
    for (const e of n.edges) {
      const cn = e.child ? e.child.N : 0;
      if (cn > bestN || (cn === bestN && e.prior > bestPrior)) { bestN = cn; bestPrior = e.prior; best = e.moveId; }
    }
    return best;
  }

  // ---- introspection (replay / debug view) --------------------------------

  // Most-expected continuation below node `n`: our most-visited move, the
  // opponent's most likely one. Stops where the tree was not expanded.
  principalLine(n, maxLen = 8) {
    const line = [];
    while (n && n.expanded && line.length < maxLen) {
      if (n.forcedWinMove !== -1) { line.push({ side: n.st.side, moveId: n.forcedWinMove }); break; }
      let best = null;
      for (const e of n.edges) {
        if (!e.child || !e.child.expanded) continue;
        const better = !best || (n.st.side === kUs
          ? (e.child.N > best.child.N || (e.child.N === best.child.N && e.prior > best.prior))
          : e.prior > best.prior);
        if (better) best = e;
      }
      if (!best) break;
      line.push({ side: n.st.side, moveId: best.moveId });
      if (best.fusedPass) line.push({ side: 1 - n.st.side, moveId: kPASS });
      n = best.child;
    }
    return line;
  }

  // Plain-data summary of why bestMove() is what it is. Call after finalize().
  // Every value is the root player's estimated win chance (series win chance
  // when a series table is set). `value` is null for moves never examined.
  //   reason: 'finish'     a move empties our hand now
  //           'forced-win' proven: the opponent can never respond
  //           'solver'     exact opponent-has-1-card solver picked it
  //           'only-move'  nothing else is legal
  //           'search'     most-visited move of the tree search
  // A series value at node n turned back into a chance of winning this hand:
  // the inverse of the conversion applyEval does. Exact for a net estimate at n;
  // for a backed-up value it is an approximation (children have other ranges).
  handChance(n, v) {
    if (v === null || v === undefined) return null;
    if (!this.seriesTable) return v;
    if (this.seriesNet) return null;   // the value also holds the margin: no way back to one hand
    const w = this.winValue(n.st), l = this.lossValue(n.st);
    if (w - l < 1e-9) return v >= w ? 1 : 0;
    return Math.min(1, Math.max(0, (v - l) / (w - l)));
  }

  explain() {
    const n = this.root;
    const moveId = this.bestMove();
    let reason = 'search';
    if (n.forcedWinMove !== -1)   // empties the hand now, or a proven line
      reason = this.tbl.moves[n.forcedWinMove].total === handSize(n.st.ourHand) ? 'finish' : 'forced-win';
    else if (n.terminal) reason = 'finish';
    else if (n.solved) reason = 'solver';
    else if (n.edges.length === 1) reason = 'only-move';

    const candidates = n.edges.map((e) => {
      const c = e.child;
      const seen = !!(c && c.expanded);
      const oppToMove = seen && !c.terminal && c.st.side !== kUs;
      return {
        moveId: e.moveId,
        prior: e.prior,
        visits: edgeN(e),
        value: seen ? c.value : null,
        checked: this.depth2 ? this.finished(e) : seen,   // depth 2: every reply looked at
        handValue: seen ? this.handChance(c, c.value) : null,
        noReply: e.fusedPass,          // opponent provably could not respond
        replies: !oppToMove ? [] : c.edges.map((r) => ({
          moveId: r.moveId,            // most likely member of the class
          prob: r.prior,
          value: (r.child && r.child.expanded) ? r.child.value : r.moveValue,
          handValue: (r.child && r.child.expanded) ? this.handChance(r.child, r.child.value)
                                                   : this.handChance(c, r.moveValue),
          members: r.members.map((id, i) => ({ moveId: id, prob: r.memberProbs[i] })),
        })).sort((a, b) => b.prob - a.prob),
        line: seen ? this.principalLine(c) : [],
      };
    }).sort((a, b) => b.visits - a.visits || b.prior - a.prior);
    // A proven win can use a move the tree never had (e.g. the opp-1 solver pinned another).
    if (!candidates.some((c) => c.moveId === moveId))
      candidates.unshift({ moveId, prior: 0, visits: 0, value: null, checked: true,
                           handValue: null, noReply: false, replies: [], line: [] });

    // The root's value comes from deeper positions with fewer of our cards, so convert it
    // where it was found: the chosen move's own figure, not the root's card counts.
    const chosen = candidates.find((c) => c.moveId === moveId);
    const handValue = chosen && chosen.handValue !== null ? chosen.handValue : this.handChance(n, n.value);
    return { moveId, reason, sims: this.sims, depth2: this.depth2, looks: this.looks, netValue: n.nnValue, value: n.value,
             handNet: this.handChance(n, n.nnValue), handValue, candidates };
  }
}
