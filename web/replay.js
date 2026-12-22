'use strict';
// Post-game replay: step through a finished hand with both hands face up and
// see what the CPU's search was thinking at each of its turns. Positions can be
// re-searched with a bigger budget, and the human's turns can be analysed too.
//
// Takes the plies recorded by cardgame.js; each CPU ply carries the
// Search.explain() summary (mcts.js) that actually produced the move.

// What the game itself uses (worker.js defaults): looks, or the time, whichever runs out first.
const NORMAL_SIMS = 500, NORMAL_MS = 2500;
const DEEP_SIMS = 2500, DEEP_MS = 15000;
const ROWS = 8;          // candidate moves shown before "show all"

import { RANK_MAX, atLeast, mostLikelyHand } from './belief.js';

const RANKS = ['3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A', '2'];
// Engine rank value (3..15; 2 = the deuce played low in a straight) -> label.
const rankName = (v) => (v === 2 ? '2' : RANKS[v - 3]);

const times = (r, n) => new Array(n).fill(r).join(r === '10' ? ' ' : '');   // '99', '10 10'

/** Human-readable name for a move-table record. */
export function moveLabel(mv) {
  const r = rankName(mv.rank);
  const run = (per) => {
    const low = rankName(mv.rank - mv.total / per + 1);
    return `${times(low, per)}-${times(r, per)}`;
  };
  if (mv.combo === 0) return 'Pass';
  if (mv.combo === 1) return `Single ${r}`;
  if (mv.combo === 2) return `Pair ${times(r, 2)}`;
  if (mv.combo === 3) return `Triple ${times(r, 3)}`;
  if (mv.combo === 4) return `Full house ${times(r, 3)}+${times(rankName(mv.aux), 2)}`;
  if (mv.combo === 5) {
    const bare = mv.aux ? mv.total - 1 : mv.total;
    return `Bomb ${times(r, bare)}${mv.aux ? '+' + rankName(mv.aux) : ''}`;
  }
  if (mv.combo <= 14) return `Straight ${run(1)}`;
  if (mv.combo <= 21) return `Sisters ${run(2)}`;
  return `Triple straight ${run(3)}`;
}

/**
 * Probability the search gave to the reply that was actually made, or null if
 * the chosen move's replies were never explored.
 */
export function probOfReply(candidate, moveId) {
  for (const r of candidate.replies)
    for (const m of r.members) if (m.moveId === moveId) return m.prob;
  return null;
}

/** True when the player to move at `ply` had no legal play and had to pass. */
export function forcedPass(ply) {
  const big2 = typeof window !== 'undefined' ? window.Big2 : null;
  if (!ply.lastMove || !big2 || !big2.isReady()) return false;
  return big2.legalMoveCount(requestForPly(ply, 0).hand, ply.lastMove) === 0;
}

/** 13 rank counts for a list of cards ({number: 1 = A, 2 = 2, 3..13}). */
export function countsOf(cards) {
  const c = new Array(13).fill(0);
  for (const x of cards) c[x.number === 1 ? 11 : x.number === 2 ? 12 : x.number - 3]++;
  return c;
}

/** Search request for the player to move at `ply`, using only what they knew. */
export function requestForPly(ply, sims) {
  const cpu = ply.who === 'cpu';
  const hand = new Array(13).fill(0);
  for (const c of cpu ? ply.cpuHand : ply.playerHand)
    hand[c.number === 1 ? 11 : c.number === 2 ? 12 : c.number - 3]++;
  return {
    hand,
    discard: ply.discard,
    oppCount: (cpu ? ply.playerHand : ply.cpuHand).length,
    lastMove: ply.lastMove,
    history: ply.history,
    mode: ply.mode ?? 'single',   // hands saved before there was a choice were single games
    myPts: cpu ? ply.cpuPts : ply.playerPts,
    oppPts: cpu ? ply.playerPts : ply.cpuPts,
    sims,
  };
}

const DECK = [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 1];   // cards of each rank

/**
 * What the player to move can work out about each rank: how many are in their
 * own hand, already played, or unseen (with the opponent or not dealt).
 */
export function cardCounts(ply) {
  const { hand, discard } = requestForPly(ply, 0);
  return DECK.map((n, r) => ({ rank: RANKS[r], hand: hand[r], played: discard[r], unseen: n - hand[r] - discard[r] }));
}

// Chance to win this hand; with the series net (and in the oldest saves), the series.
const handPct = (o, key = 'handValue', fallback = 'value') =>
  pct(o[key] ?? o[fallback]);

const pct = (p) => {
  const x = 100 * p;
  return x > 0 && x < 1 ? '<1%' : `${Math.round(x)}%`;
};

export function createReplay({ Big2, makeCardEl, saveVerdict = null }) {
  const root = document.getElementById('replay');
  let plies = [];
  let result = null;
  let at = 0;
  let picked = null;      // candidate move id whose details are shown
  let showAll = false;
  let job = null;         // { promise, ply } of a running analysis
  let error = '';
  // Review mode (review.js): { at, why, label, onNext }. The position is judged
  // blind: no estimates, no opponent's hand and no later moves until a verdict.
  let review = null;
  let title = null;       // set for a simulated hand (both seats CPU)
  let beliefJob = null;   // pending Big2.beliefs() for the hand-guess view

  const name = (id) => moveLabel(Big2.move(id));
  // The series net's numbers are chances to win the series, not this hand.
  const bySeries = (info) => info?.net === 'series';
  const prize = (info) => (bySeries(info) ? 'the series' : 'this hand');

  // ─── DOM helpers ────────────────────────────────────────────────────────
  function h(tag, cls, ...kids) {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    el.append(...kids);
    return el;
  }
  function button(text, cls, onClick, disabled = false) {
    const b = h('button', cls, text);
    b.type = 'button';
    b.disabled = disabled;
    b.addEventListener('click', onClick);
    return b;
  }

  // ─── Navigation ─────────────────────────────────────────────────────────
  function stopJob() {
    if (job) job.promise.cancel();
    job = null;
  }
  function go(i) {
    if (i < 0 || i >= plies.length || i === at || blind()) return;
    stopJob();
    at = i; picked = null; showAll = false; error = '';
    render();
  }
  const blind = () => review !== null && !plies[review.at].verdict;
  function open(newPlies, gameResult, reviewing = null, heading = null) {
    if (!newPlies.length) return;
    plies = newPlies; result = gameResult; review = reviewing; title = heading;
    for (const p of plies) {
      // All analyses of this position; the in-game one (CPU turns) comes first.
      if (!p.analyses) p.analyses = p.info ? [{ label: 'In game', info: p.info }] : [];
      p.shown = p.shown ?? 0;
    }
    at = review ? review.at : Math.max(0, plies.findIndex((p) => p.who === 'cpu'));
    picked = null; showAll = false; error = '';
    root.classList.remove('hidden');
    render();
    loadBeliefs();
  }

  // The net's guess at each hand, from both seats, for every position (one net call each).
  async function loadBeliefs() {
    if (!Big2.beliefs || plies.every((p) => p.belief)) return;
    const mine = plies;
    const items = [];
    for (const p of mine)
      for (const seat of ['cpu', 'player']) {
        const own = seat === 'cpu' ? p.cpuHand : p.playerHand;
        const other = seat === 'cpu' ? p.playerHand : p.cpuHand;
        items.push({ hand: countsOf(own), discard: p.discard, oppCount: other.length,
                     ownerToMove: p.who === seat, history: p.history, mode: p.mode,
                     myPts: seat === 'cpu' ? p.cpuPts : p.playerPts, oppPts: seat === 'cpu' ? p.playerPts : p.cpuPts });
      }
    beliefJob = Big2.beliefs(items);
    try {
      const probs = await beliefJob;
      mine.forEach((p, i) => { p.belief = { cpu: probs[2 * i], player: probs[2 * i + 1] }; });
      if (plies === mine && isOpen()) render();
    } catch (e) {
      if (!String(e).includes('cancelled')) console.error(e);
    }
    beliefJob = null;
  }
  function close() {
    stopJob();
    if (beliefJob) beliefJob.cancel();
    root.classList.add('hidden');
    root.replaceChildren();
  }
  const isOpen = () => !root.classList.contains('hidden');

  document.addEventListener('keydown', (e) => {
    if (e.defaultPrevented || !isOpen()) return;
    if (e.key === 'Escape' && !review) close();
    else if (e.target?.tagName === 'INPUT') return;
    else if (e.key === 'ArrowLeft') go(at - 1);
    else if (e.key === 'ArrowRight') go(at + 1);
    else return;
    e.preventDefault();
  });

  // ─── Analysis on demand ─────────────────────────────────────────────────
  async function analyse(ply, sims, timeMs, label) {
    stopJob();
    error = '';
    const mine = { ply, progress: 0 };
    job = mine;
    mine.promise = Big2.selectMove({ ...requestForPly(ply, sims), timeMs }, (f) => {
      const el = document.getElementById('replay-progress');
      if (job === mine && el) el.textContent = `Thinking… ${pct(f)}`;
    });
    render();
    try {
      const info = await mine.promise;
      ply.analyses.push({ label, info });
      if (job === mine) { ply.shown = ply.analyses.length - 1; picked = null; showAll = false; }
    } catch (e) {
      if (job !== mine) return;          // cancelled by navigating away
      console.error(e);
      error = 'Analysis failed. See the browser console for details.';
    }
    if (job === mine) { job = null; render(); }
  }

  function download() {
    const data = {
      result,
      rankOrder: RANKS,
      plies: plies.map(({ shown, info, analyses, ...p }) => ({
        ...p, move: name(p.moveId), analyses,
      })),
    };
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(data, null, 1)], { type: 'application/json' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = 'big2-hand.json';
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // ─── Rendering ──────────────────────────────────────────────────────────
  function handRow(title, cards, raised, hidden = false) {
    const up = new Set(raised.map((c) => `${c.number}/${c.suit}`));
    const fan = h('div', 'hand-fan');
    for (const c of cards)
      fan.append(makeCardEl({ ...c, selected: up.has(`${c.number}/${c.suit}`) }, true, hidden));
    return h('div', 'replay-hand', h('div', 'replay-label', title), fan);
  }

  function boardView(ply) {
    const cpu = ply.who === 'cpu';
    const trick = h('div', 'replay-trick');
    if (ply.trick.length) {
      const row = h('div', 'trick-cards');
      for (const c of ply.trick) row.append(makeCardEl(c, true, false));
      trick.append(h('div', 'replay-label', 'To beat'), row);
    } else {
      trick.append(h('div', 'replay-label', cpu ? 'CPU leads' : 'You lead'));
    }
    return h('div', 'replay-board',
      handRow(`CPU: ${ply.cpuHand.length} cards`, ply.cpuHand, cpu ? ply.played : [], blind() && !cpu),
      trick,
      handRow(`You: ${ply.playerHand.length} cards`, ply.playerHand, cpu ? [] : ply.played, blind() && cpu));
  }

  function countsView(ply) {
    const rows = cardCounts(ply);
    const line = (title, key) => h('tr', '', h('th', '', title),
      ...rows.map((c) => h('td', c[key] ? '' : 'none', String(c[key]))));
    const out = rows.reduce((t, c) => t + c.unseen, 0);
    const opp = (ply.who === 'cpu' ? ply.playerHand : ply.cpuHand).length;
    const table = h('table', 'replay-counts',
      h('thead', '', h('tr', '', h('th', '', ''), ...rows.map((c) => h('th', '', c.rank)))),
      h('tbody', '', line('Played', 'played'), line('Not seen yet', 'unseen')));
    return h('section', 'replay-counts-box',
      h('div', 'replay-label', `Cards, as ${ply.who === 'cpu' ? 'the CPU sees them' : 'you see them'}: ${out} not seen, ${opp} of them in the other hand`),
      table);
  }

  // Heatmap of one seat's guess at the other hand: rows "at least k", columns ranks.
  // Outlined cells are true (the other hand holds at least k of that rank).
  function guessBlock(title, probs, truth, size, cap) {
    const ge = atLeast(probs);
    const rows = [];
    for (let k = 1; k <= 4; ++k)
      rows.push(h('tr', '', h('th', '', `≥${k}`), ...RANKS.map((_, r) => {
        if (k > RANK_MAX[r]) return h('td', 'na', '');
        const p = ge[r][k - 1];
        const td = h('td', truth[r] >= k ? 'truth' : '', p >= 0.005 ? String(Math.round(100 * p)) : '');
        td.style.background = `rgba(59, 130, 246, ${p.toFixed(3)})`;
        td.title = `${(100 * p).toFixed(1)}% to hold at least ${k} × ${RANKS[r]}`;
        return td;
      })));
    const ml = mostLikelyHand(probs, size, cap);
    const show = (counts) => counts.flatMap((c, r) => new Array(c).fill(RANKS[r])).join(' ') || '—';
    const hit = ml ? ml.counts.reduce((t, c, r) => t + Math.min(c, truth[r]), 0) : 0;
    return h('div', 'replay-guess',
      h('div', 'replay-label', title),
      h('table', 'replay-counts replay-heat',
        h('thead', '', h('tr', '', h('th', '', ''), ...RANKS.map((r) => h('th', '', r)))),
        h('tbody', '', ...rows)),
      h('div', 'replay-guess-line', `Most likely hand: ${ml ? show(ml.counts) : '—'}` +
        (ml ? `  (${hit} of ${size} cards right)` : '')),
      h('div', 'replay-guess-line replay-muted', `Actual: ${show(truth)}`));
  }

  function beliefView(ply) {
    const box = (...kids) => h('section', 'replay-counts-box replay-belief', ...kids);
    if (!ply.belief) return box(h('div', 'replay-muted', Big2.beliefs ? 'Working out the net’s hand guesses…' : ''));
    if (!ply.belief.cpu) return box(h('div', 'replay-muted', 'This model has no hand guess (export it with opp_hand).'));
    const cpuHand = countsOf(ply.cpuHand), playerHand = countsOf(ply.playerHand);
    const capFor = (own) => RANK_MAX.map((m, r) => Math.max(0, m - own[r] - ply.discard[r]));
    return box(
      h('div', 'replay-label', 'The net’s guess at the other hand (chance, in %, to hold at least k of each rank; outlined = true)'),
      guessBlock('The CPU’s guess at your hand', ply.belief.cpu, playerHand, ply.playerHand.length, capFor(cpuHand)),
      guessBlock('The net in your seat: its guess at the CPU’s hand', ply.belief.player, cpuHand, ply.cpuHand.length, capFor(playerHand)));
  }

  function moveList() {
    const list = h('div', 'replay-moves');
    plies.forEach((p, i) => {
      if (blind() && i > at) return;
      const b = button('', `replay-move replay-${p.who}` + (i === at ? ' current' : ''), () => go(i));
      b.append(h('span', '', `${i + 1}. ${p.who === 'cpu' ? 'CPU' : 'You'}: ${name(p.moveId)}`));
      if (p.info && !blind()) b.append(h('span', 'replay-num', handPct(p.info)));
      if (i === at) b.setAttribute('aria-current', 'step');
      list.append(b);
    });
    return h('div', 'replay-side',
      h('div', 'replay-label', blind() ? 'Moves so far'
        : `Moves, with ${title ? 'each mover’s' : 'the CPU’s'} chance of winning ${prize(plies.find((p) => p.info)?.info)}`), list);
  }

  function reasonText(info, ply) {
    const cpu = ply.who === 'cpu';
    const who = cpu ? 'The CPU' : 'The CPU, in your seat,';
    const mv = name(info.moveId);
    switch (info.reason) {
      case 'finish':     return `${who} plays ${mv}, which empties the hand and wins.`;
      case 'forced-win': return `${who} plays ${mv}. It proved a win: the opponent can’t answer anything in the rest of the line.`;
      case 'solver':     return `${who} plays ${mv}. With the opponent on 1 card, an exact endgame solver chooses the move, not the search.`;
      case 'only-move':  return `${who} plays ${mv}. It was the only legal option.`;
      default:
        if (bySeries(info))
          return `${who} plays ${mv}. It checked every move against every likely reply, then looked ahead ${info.looks} times in all (up to ${info.sims}, or until time ran out), and picked the move with the best fully checked chance to win the series from ${ply.who === 'cpu' ? ply.cpuPts : ply.playerPts}–${ply.who === 'cpu' ? ply.playerPts : ply.cpuPts}. That counts the cards left at the end, so it can give up some chance of winning the hand to avoid a big loss or to win by more. “Ruled out”: even winning against every reply it had not checked, the move could not catch the chosen one.`;
        if (info.depth2 && info.objective === 'hand' && info.ucb)
          return `${who} plays ${mv}. It checked every move against every likely reply, then looked ahead ${info.looks} times in all (up to ${info.sims}, or until time ran out), giving more looks to moves that were close to the best, and picked the move with the best fully checked chance to win this hand. “Not fully checked”: the move was behind by enough that the search never finished checking its replies; a move set aside early could still be picked up again later.`;
        if (info.depth2 && info.objective === 'hand')
          return `${who} plays ${mv}. It checked every move against every likely reply, then looked ahead ${info.looks} times in all (up to ${info.sims}, or until time ran out), and picked the move with the best fully checked chance to win this hand. “Ruled out”: even winning against every reply it had not checked, the move could not catch the chosen one.`;
        if (info.depth2)
          return `${who} plays ${mv}. It checked every move against every likely reply, then looked ahead ${info.looks} times in all (up to ${info.sims}, or until time ran out), and picked the move with the best fully checked series estimate. (That older version converted to series values as if the hand ended with the current card counts, which overrated dumping many cards.) “Ruled out”: even winning against every reply it had not checked, the move could not catch the chosen one.`;
        return `${who} plays ${mv}. It looked ahead ${info.sims} times and picked the move it examined most.`;
    }
  }

  function candidateTable(info, ply) {
    // Best chance to win first; moves never examined last (then by visits).
    const win = (c) => c.value === null ? -1 : (c.handValue ?? c.value);
    const rows = info.candidates.slice().sort((a, b) => win(b) - win(a) || b.visits - a.visits);
    let visible = showAll ? rows : rows.slice(0, ROWS);
    // The move really made is always worth seeing, however little it was examined.
    for (const id of [ply.moveId, info.moveId]) {
      const c = rows.find((r) => r.moveId === id);
      if (c && !visible.includes(c)) visible = [...visible, c];
    }
    const series = info.objective !== 'hand' && !bySeries(info);  // older saves: both, ranked by series value
    const head = h('tr', '', ...['Move', 'First instinct', 'Times examined', `Win ${prize(info)}`, ...(series ? ['Series'] : [])]
      .map((t) => h('th', '', t)));
    const body = h('tbody', '');
    for (const c of visible) {
      const pick = button(name(c.moveId), 'replay-pick', () => { picked = c.moveId; render(); });
      pick.setAttribute('aria-pressed', String(c.moveId === picked));
      const first = h('td', '', pick);
      if (c.moveId === info.moveId) first.append(h('span', 'replay-tag', 'chosen'));
      if (c.moveId === ply.moveId && ply.moveId !== info.moveId)
        first.append(h('span', 'replay-tag played', 'played'));
      body.append(h('tr', c.moveId === picked ? 'picked' : '', first,
        h('td', 'replay-num', pct(c.prior)),
        h('td', 'replay-num', String(c.visits)),
        h('td', 'replay-num', c.value === null ? 'not examined'
          : info.depth2 && !c.checked ? `${handPct(c)}, ${info.ucb ? 'not fully checked' : 'ruled out'}` : handPct(c)),
        ...(series ? [h('td', 'replay-num replay-muted', c.value === null ? '' : pct(c.value))] : [])));
    }
    const wrap = h('div', 'replay-table', h('table', '', h('thead', '', head), body));
    if (rows.length > ROWS)
      wrap.append(button(showAll ? 'Show fewer' : `Show all ${rows.length} moves`,
        'replay-link', () => { showAll = !showAll; render(); }));
    return wrap;
  }

  function candidateDetail(c, ply, info) {
    const cpu = ply.who === 'cpu';
    const opp = cpu ? 'you' : 'the CPU';
    const box = h('div', 'replay-detail', h('h3', '', `If ${name(c.moveId)}`));

    if (c.noReply) {
      box.append(h('p', '', `It worked out that ${opp} could not possibly beat this.`));
    } else if (c.replies.length) {
      box.append(h('p', '', `Replies it expected from ${opp}:`));
      const ul = h('ul', 'replay-replies');
      for (const r of c.replies.slice(0, 5)) {
        const extra = r.members.length - 1;
        const label = name(r.moveId) + (extra > 0 ? ` or ${extra} similar` : '');
        ul.append(h('li', '', h('span', '', label),
          h('span', 'replay-num', `${pct(r.prob)} likely`),
          h('span', 'replay-num', `then ${handPct(r)} to win ${prize(info)}`)));
      }
      box.append(ul);
    } else if (c.value === null) {
      box.append(h('p', '', 'The search never looked at this move, so it has no estimate for it.'));
    }

    const next = plies[at + 1];
    if (c.moveId === ply.moveId && next && c.replies.length) {
      const p = probOfReply(c, next.moveId);
      if (p !== null)
        box.append(h('p', 'replay-actual',
          `What actually came next: ${name(next.moveId)}. It had given that ${pct(p)}.`));
    }
    if (c.line.length) {
      // side 0 = the player whose turn is being analysed.
      const who = (side) => ((side === 0) === cpu ? 'CPU' : 'You');
      box.append(h('p', '', 'Line it expected: ' +
        c.line.map((s) => `${who(s.side)} ${name(s.moveId)}`).join(', ')));
    }
    return box;
  }

  // "Does this move look right?" Saved for checking later nets against.
  function verdictView(ply) {
    const box = h('section', 'replay-verdict',
      h('h2', '', `CPU plays ${name(ply.moveId)}. Does that look right?`));
    const note = h('input', 'replay-note');
    note.type = 'text';
    note.placeholder = 'Optional: what would you play, and why?';
    note.setAttribute('aria-label', 'Comment');
    note.value = ply.comment ?? '';
    const row = h('div', 'replay-actions');
    for (const [id, text] of [['wrong', 'Looks wrong'], ['fine', 'Looks fine'], ['unsure', 'Not sure']]) {
      const b = button(text, 'btn ' + (ply.verdict === id ? 'btn-green' : 'btn-gray'), async () => {
        const wasBlind = blind();
        ply.verdict = id; ply.comment = note.value.trim();
        render();
        const where = await saveVerdict({
          verdict: id, comment: ply.comment, blind: wasBlind, moveId: ply.moveId, move: name(ply.moveId),
          position: requestForPly(ply, ply.info ? ply.info.sims : 100), info: ply.info,
          why: review && at === review.at ? review.why : null,
        });
        ply.saved = where;
        render();
      });
      b.setAttribute('aria-pressed', String(ply.verdict === id));
      row.append(b);
    }
    box.append(note, row);
    if (ply.saved) box.append(h('p', 'replay-muted', ply.saved));
    if (review && at === review.at && ply.verdict)
      box.append(h('p', 'replay-actual', `Why it was picked: ${review.why}`),
        button('Next position →', 'btn btn-green', review.onNext));
    return box;
  }

  function thinkingView(ply) {
    const cpu = ply.who === 'cpu';
    const box = h('section', 'replay-thinking',
      h('h2', '', cpu ? 'What the CPU was thinking'
        : title ? 'What the CPU was thinking in your seat' : `You played ${name(ply.moveId)}`));

    const entry = ply.analyses[ply.shown];
    if (ply.analyses.length > 1) {
      const tabs = h('div', 'replay-tabs');
      ply.analyses.forEach((a, i) => {
        const b = button(`${a.label}: ${name(a.info.moveId)}`, 'replay-tab',
          () => { ply.shown = i; picked = null; showAll = false; render(); });
        b.setAttribute('aria-pressed', String(i === ply.shown));
        tabs.append(b);
      });
      box.append(tabs);
    }

    if (entry) {
      const { info } = entry;
      if (picked === null) picked = info.moveId;
      box.append(h('p', '', reasonText(info, ply)));
      if (info.reason === 'search')
        box.append(h('p', 'replay-muted',
          `Estimated chance ${cpu ? 'the CPU wins' : 'you win'} ${prize(info)}: ${handPct(info, 'handNet', 'netValue')} at first glance, ${handPct(info)} after searching${info.objective === 'hand' || bySeries(info) ? '' : ` (series: ${pct(info.value)})`}.`));

      // The plain search picks by visits, so a thinly examined move can look better.
      // (Depth 2 picks by value; a move not fully checked was ruled out.)
      const chosen = info.candidates.find((c) => c.moveId === info.moveId);
      if (info.reason === 'search' && !info.depth2 && chosen && chosen.value !== null) {
        const top = info.candidates.filter((c) => c.value !== null)
          .reduce((a, b) => (b.value > a.value ? b : a));
        if (top.value - chosen.value >= 0.01)
          box.append(h('p', 'replay-warn',
            `${name(top.moveId)} had a higher estimate (${pct(top.value)} against ${pct(chosen.value)}), but it was examined only ${top.visits} time${top.visits === 1 ? '' : 's'}, so it wasn’t picked.`));
      }
      if (info.candidates.length) {
        box.append(candidateTable(info, ply));
        const c = info.candidates.find((x) => x.moveId === picked);
        if (c) box.append(candidateDetail(c, ply, info));
      }
    } else {
      box.append(h('p', 'replay-muted', forcedPass(ply)
        ? 'You had no legal play here, so passing was forced.'
        : 'Ask the CPU what it would have done with your hand. It won’t see its own cards.'));
    }

    const actions = h('div', 'replay-actions');
    if (job && job.ply === ply) {
      const p = h('span', 'replay-muted', 'Thinking…');
      p.id = 'replay-progress';
      actions.append(p);
    } else {
      if (!cpu && !ply.analyses.length && !forcedPass(ply))
        actions.append(button('What would the CPU play?', 'btn btn-indigo',
          () => analyse(ply, NORMAL_SIMS, NORMAL_MS, 'Normal')));
      const decided = entry && entry.info.reason !== 'search';
      if (entry && !decided && !ply.analyses.some((a) => a.info.sims === DEEP_SIMS))
        actions.append(button('Think 5× longer', 'btn btn-indigo',
          () => analyse(ply, DEEP_SIMS, DEEP_MS, '5× longer')));
    }
    if (actions.childNodes.length) box.append(actions);
    if (error) box.append(h('p', 'replay-warn', error));
    return box;
  }

  function render() {
    const ply = plies[at];
    const outcome = result
      ? `${result.winner === 'player' ? 'You' : 'CPU'} won, ${result.loserRemaining} card${result.loserRemaining === 1 ? '' : 's'} left in the other hand`
      : '';
    const keepScroll = root.querySelector('.replay-moves');
    const scroll = keepScroll ? keepScroll.scrollTop : 0;

    root.replaceChildren(
      h('header', 'replay-head',
        h('h1', '', review ? review.label : title ?? 'Replay'),
        h('span', 'replay-muted', blind() ? 'Both sides are the CPU here; “You” is the other seat.' : outcome),
        h('div', 'replay-nav',
          button('← Back', 'btn btn-gray', () => go(at - 1), at === 0 || blind()),
          h('span', 'replay-num', `${at + 1} / ${plies.length}`),
          button('Next →', 'btn btn-gray', () => go(at + 1), at === plies.length - 1 || blind())),
        button('Save as file', 'btn btn-gray', download, blind()),
        ...(review ? [] : [button('Close', 'btn btn-green', close)])),
      h('div', 'replay-body',
        h('div', 'replay-main', boardView(ply), countsView(ply),
          ...(saveVerdict && ply.who === 'cpu' ? [verdictView(ply)] : []),
          ...(blind() ? [] : [thinkingView(ply), beliefView(ply)])),
        moveList()));

    const list = root.querySelector('.replay-moves');
    list.scrollTop = scroll;
    const cur = root.querySelector('.replay-move.current');
    if (cur) cur.scrollIntoView({ block: 'nearest' });
  }

  return { open, close, isOpen };
}
