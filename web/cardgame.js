'use strict';
import { createEngine } from './ai.js';
import { appendMove, engineShortcut, moveNotation, rankedMoves } from './move-record.js';
import { renderDiscard } from './discard.js';
import { createReplay } from './replay.js';
import { simulateHand, shareAnalyses, handPoints, signedPoints } from './simulate.js';
import { makeCardEl, previewHand, rankLabel, suitSymbol } from './cards.js';
import { saveVerdict } from './verdicts.js';
import {
  numToIdx, idxToNum, countsFromCards, sortHand, playType, validPlay, straightBetween,
} from './rules.js';

// ─── State ────────────────────────────────────────────────────────────────────
const state = {
  /** 'series': first to 50 points; 'single': every game stands alone. */
  mode: 'series',
  gamePhase: 'menu',   // 'menu' | 'play' | 'gameover' | 'series-over'
  showRules: false,    // rules overlay sits on top without changing gamePhase
  rulesPage: 1,
  player: [],
  cpu: [],
  current: [],
  currType: [0, 0, 0], // [type, length, rank] of the trick on the table
  turn: true,          // true = player's turn
  playerScore: 0,
  cpuScore: 0,
  playerWins: 0,       // single games won since the menu
  cpuWins: 0,
  lastWinner: null,    // 'player' | 'cpu' | null (for series initiative)
  gameResult: null,
  invalidMove: false,
  /** Rank-count array of every card played so far (engine rank order). */
  discard: new Array(13).fill(0),
  /** @type {{ who: 'player'|'cpu'|'system', text: string }[]} */
  history: [],
  /** Public move-id sequence this hand (both players, incl. passes) — the
   *  history-transformer's input. Resets each new hand. */
  moveHistory: [],
  /** Move id of the current trick's last play (kPASS/0 = lead position). */
  lastMoveId: 0,
  /** Every turn of the current/last hand, for the post-game replay. */
  plies: [],
  /** One entry per finished hand of the series: { actual, plies, sim, failed }. */
  tally: [],
};

const replay = createReplay({ Big2, makeCardEl, saveVerdict });

// ─── Card Utilities ───────────────────────────────────────────────────────────
function getPlay() {
  return playType(state.player.filter(c => c.selected));
}

// ─── Deck / Deal ─────────────────────────────────────────────────────────────
function buildAndShuffle() {
  const deck = [];
  // 3–K: 4 of each suit
  for (let n = 3; n <= 13; n++) {
    for (let s = 0; s < 4; s++) {
      deck.push({ number: n, suit: String(s), selected: false });
    }
  }
  // 3 aces (remove one ace as per the rules)
  for (let s = 0; s < 3; s++) {
    deck.push({ number: 1, suit: String(s), selected: false });
  }
  // 1 two (remove three 2s as per the rules)
  deck.push({ number: 2, suit: '0', selected: false });

  // Fisher-Yates shuffle
  for (let i = deck.length - 1; i > 0; i--) {
    const r = Math.floor(Math.random() * (i + 1));
    [deck[i], deck[r]] = [deck[r], deck[i]];
  }
  return deck;
}

function findCard(n, s, isPlayer) {
  const hand = isPlayer ? state.player : state.cpu;
  return hand.some(c => c.number === n && c.suit === s);
}

function deal() {
  const deck = buildAndShuffle();
  state.player = sortHand(deck.slice(0, 16));
  state.cpu    = sortHand(deck.slice(16, 32));
  // third pile (32-47) is unused

  // Initiative: the previous winner leads in a series; the first game and single games
  // use the lowest spade rule (lastWinner stays null)
  if (state.lastWinner === 'player') { state.turn = true;  return; }
  if (state.lastWinner === 'cpu')    { state.turn = false; return; }

  // Find lowest spade (3♠ → 4♠ → … → 2♠)
  for (let i = 3; i <= 15; i++) {
    const n = ((i - 1) % 13) + 1;
    if (findCard(n, '0', true))  { state.turn = true;  return; }
    if (findCard(n, '0', false)) { state.turn = false; return; }
  }
  // Fallback: lowest heart (very unlikely — all spades in unused pile)
  for (let i = 3; i <= 6; i++) {
    if (findCard(i, '1', true))  { state.turn = true;  return; }
    if (findCard(i, '1', false)) { state.turn = false; return; }
  }
}

// ─── Play Actions ─────────────────────────────────────────────────────────────
function endGame(winner) {
  const loserRemaining = winner === 'player' ? state.cpu.length : state.player.length;
  const points = handPoints(loserRemaining);
  const bonus  = points === loserRemaining ? 0 : points;

  pushHistory('system', winner === 'player' ? 'You won the hand.' : 'CPU won the hand.');

  if (state.mode === 'single') {
    if (winner === 'player') state.playerWins++;
    else                     state.cpuWins++;
  } else {
    state.lastWinner = winner;
    if (winner === 'player') state.playerScore += points;
    else                     state.cpuScore    += points;
  }

  const seriesWon    = state.playerScore >= 50 || state.cpuScore >= 50;
  const seriesWinner = state.playerScore >= 50 ? 'player'
                     : state.cpuScore    >= 50 ? 'cpu' : null;

  state.gameResult = { winner, loserRemaining, bonus, points, seriesWon, seriesWinner };
  // Pause on the final board (last move + revealed hands visible) until the
  // player clicks through to the result popup.
  state.gamePhase  = 'review';
  queueSimulation();
}

// ─── "What if the CPU had your hand" ──────────────────────────────────────────
// Each finished hand is replayed with the CPU in both seats. One hand at a time, one
// move at a time, so a live CPU move waits for one search at most.
let simChain = Promise.resolve();

function queueSimulation() {
  const tally = state.tally;
  const entry = { actual: signedPoints(state.gameResult), plies: state.plies, sim: null, failed: false };
  tally.push(entry);
  const cancelled = () => state.tally !== tally;   // a new series, or back to the menu
  simChain = simChain.then(async () => {
    if (cancelled()) return;
    try {
      entry.sim = await simulateHand(entry.plies[0], {
        search: (req) => Big2.selectMove(req), cardsFor: Big2.cardsForMove, cancelled,
      });
      if (entry.sim) shareAnalyses(entry.plies, entry.sim.plies);
    } catch (e) {
      console.error(e);
      entry.failed = true;
    }
    if (!cancelled() && (state.gamePhase === 'review' || state.gamePhase === 'gameover' || state.gamePhase === 'series-over'))
      renderOverlay();
  });
}

const signed = (n) => (n > 0 ? '+' : n < 0 ? '−' : '') + Math.abs(n);

// Lines for the result popups: this hand's comparison and the series totals.
function luckHtml() {
  const last = state.tally[state.tally.length - 1];
  if (!last) return '';
  const compared = state.tally.filter(entry => entry.sim);
  if (state.mode === 'series') {
    if (!compared.length) {
      return '<p class="overlay-sub">' + (last.failed ? 'Series comparison unavailable.' : 'Calculating series delta…') + '</p>';
    }
    const delta = compared.reduce((total, entry) => total + entry.actual - signedPoints(entry.sim.result), 0);
    const pending = compared.length < state.tally.length
      ? ` <small>(${compared.length} of ${state.tally.length} hands compared)</small>` : '';
    return `<p class="overlay-sub">Series delta vs. CPU with your cards <strong>${signed(delta)} pts</strong>${pending}</p>`;
  }
  let hand;
  if (last.failed) hand = 'The CPU’s try with your cards failed (see the browser console).';
  else if (!last.sim) hand = 'The CPU is now playing this hand with your cards…';
  else {
    const winner = last.sim.result.winner;
    hand = `With your cards the CPU ${winner === 'player' ? 'won' : 'lost'}${winner === state.gameResult.winner ? ' too' : ''}.`;
  }
  const won = score => compared.filter(entry => score(entry) > 0).length;
  return `<p class="overlay-sub">${hand}</p>` + (!compared.length ? '' :
    `<p class="overlay-sub">${compared.length} of ${state.tally.length} games compared: you won
      <strong>${won(entry => entry.actual)}</strong>, the CPU with your cards <strong>${won(entry => signedPoints(entry.sim.result))}</strong></p>`);
}

function openSimulation() {
  const last = state.tally[state.tally.length - 1];
  if (last?.sim) replay.open(last.sim.plies, last.sim.result, null, 'If the CPU had your hand');
}

const simButton = () => (state.tally[state.tally.length - 1]?.sim
  ? '<button id="sim-btn" class="btn btn-indigo">See CPU play your hand</button>' : '');

function pushHistory(who, text) {
  state.history.push({ who, text });
  if (state.history.length > 200) state.history.shift();
}

/** Compact display of played cards (sorted by rank). */
function cardsShortString(cards) {
  if (!cards.length) return '';
  const sorted = sortHand(cards);
  let s = sorted.map(c => rankLabel(c.number) + suitSymbol(c.suit)).join(' ');
  if (s.length > 96) s = s.slice(0, 93) + '…';
  return s;
}

// Snapshots the position a move is about to be made from. `info` is the CPU
// search's reasoning (absent for the human's turns).
function recordPly(who, moveId, played, info) {
  const copy = cards => cards.map(c => ({ number: c.number, suit: c.suit }));
  state.plies.push({
    who, moveId,
    played: copy(played),
    playerHand: copy(state.player),
    cpuHand: copy(state.cpu),
    trick: copy(state.current),
    discard: state.discard.slice(),
    lastMove: state.lastMoveId,
    history: state.moveHistory.slice(),
    mode: state.mode,
    playerPts: state.playerScore,
    cpuPts: state.cpuScore,
    info: info || null,
    hint: who === 'player' && hintPosition?.key === state.moveHistory.join(',') ? hintInfo : null,
  });
}

const ui = id => document.getElementById(id);
let hintEngine, hintReady, hintJob, hintInfo, hintPosition;
let frameSizeObserver;
let analysisOpening = 0;
let infiniteLiveSearch = false;
let hoveredHint, focusedHint;

function previewHint() {
  const id = hoveredHint ?? focusedHint;
  previewHand(ui('player-hand'), state.player, id == null ? null : Big2.cardsForMove(id));
}

function selectPlayerCards(moveId) {
  const remaining = Big2.cardsForMove(moveId).slice();
  for (const card of state.player) {
    const rank = numToIdx(card.number);
    card.selected = remaining[rank] > 0;
    if (card.selected) remaining[rank]--;
  }
}

function selectHint(moveId) {
  if (state.gamePhase !== 'play' || !state.turn || !ui('live-engine').checked) return;
  const hand = countsFromCards(state.player);
  if (!Big2.legalMoves(hand, state.lastMoveId).includes(moveId)) return;
  selectPlayerCards(moveId);
  state.invalidMove = false;
  renderBoard();
  if (moveId === Big2.kPASS) ui('pass-btn').focus();
}

function showHints() {
  hoveredHint = focusedHint = null;
  previewHint();
  ui('live-engine-panel').hidden = !ui('live-engine').checked;
  const n = Math.min(20, Math.max(1, Math.trunc(Number(ui('live-top').value)) || 5));
  ui('live-moves').replaceChildren(...rankedMoves(hintInfo).slice(0, n).map((candidate, i) => {
    const item = document.createElement('li');
    const row = document.createElement('button');
    row.type = 'button';
    row.className = 'engine-move';
    row.addEventListener('click', () => selectHint(candidate.moveId));
    row.title = candidate.moveId === Big2.kPASS ? 'Focus Pass' : 'Select these cards';
    row.onpointerenter = () => { hoveredHint = candidate.moveId; previewHint(); };
    row.onpointerleave = () => { hoveredHint = null; previewHint(); };
    row.onfocus = () => { focusedHint = candidate.moveId; previewHint(); };
    row.onblur = () => { focusedHint = null; previewHint(); };
    const value = candidate.value ?? (candidate.checked && i === 0 ? hintInfo.value : null);
    const rank = document.createElement('span');
    rank.className = 'engine-rank';
    rank.textContent = (i + 1) + '.';
    const move = document.createElement('strong');
    move.textContent = moveNotation(Big2.move(candidate.moveId));
    const chance = document.createElement('span');
    chance.className = 'engine-chance';
    chance.textContent = value == null ? '—' :
      (candidate.checked ? '' : '≈') + (100 * value).toFixed(1) + '%';
    if (!candidate.checked) chance.title = 'Estimate based on a partial search of replies.';
    row.append(rank, move, chance);
    item.append(row);
    return item;
  }));
}

async function refreshHints() {
  const enabled = ui('live-engine').checked && state.gamePhase === 'play' && state.turn;
  const key = enabled ? state.moveHistory.join(',') : null;
  const infinite = infiniteLiveSearch;
  if (hintPosition?.plies === state.plies && hintPosition.key === key && hintPosition.infinite === infinite) return;
  hintJob?.cancel();
  const position = { plies: state.plies, key, infinite };
  hintPosition = position;
  hintInfo = null;
  showHints();
  if (!enabled) {
    ui('live-status').textContent = 'Available on your turn';
    return;
  }
  const hand = countsFromCards(state.player);
  if (Big2.legalMoveCount(hand, state.lastMoveId) === 0) {
    ui('live-status').textContent = 'Forced pass';
    return;
  }
  ui('live-status').textContent = 'Searching your turn…';
  try {
    if (!hintEngine) {
      hintEngine = createEngine();
      hintReady = hintEngine.init();
    }
    await hintReady;
    if (hintPosition !== position) return;
    const req = {
      hand, discard: state.discard.slice(),
      oppCount: state.cpu.length, lastMove: state.lastMoveId, history: state.moveHistory.slice(),
      mode: state.mode, myPts: state.playerScore, oppPts: state.cpuScore, whole: !infinite, infinite,
    };
    const publish = (info, done = false) => {
      if (hintPosition !== position) return;
      hintInfo = info;
      ui('live-status').textContent = (info.objective === 'series' ? 'Series' : 'Hand') +
        ' win chance · ' + info.looks + ' looks' + (done ? '' : ' · searching');
      // Preserve the row under the pointer or keyboard focus during updates.
      if (hoveredHint == null && focusedHint == null) showHints();
    };
    hintJob = hintEngine.analyse(req, publish);
    publish(await hintJob, true);
  } catch (error) {
    if (hintPosition === position) ui('live-status').textContent = error.message;
  }
}

function closeAnalysis() {
  frameSizeObserver?.disconnect();
  const frame = ui('analysis-frame');
  if (frame.hidden) return;
  frame.hidden = true;
  frame.src = 'about:blank';
  ui('game-board').hidden = false;
  ui('history-panel').hidden = false;
  ui('close-analysis').hidden = true;
}

function openAnalysis(index = 0, whole = true) {
  const hand = state.plies.map(({info, analyses, belief, hint, ...p}) => p);
  const cached = state.plies.map(p => p.hint ?? null);
  sessionStorage.setItem('analysis', JSON.stringify({ plies: hand, cached }));
  const frame = ui('analysis-frame');
  frame.src = './analysis.html?review=' + (++analysisOpening) + '#' + new URLSearchParams({
    source: 'last', embed: '1', index, whole: whole ? '1' : '0',
    engine: ui('live-engine').checked ? '1' : '0', top: ui('live-top').value || '5',
  });
  frame.hidden = false;
  ui('game-board').hidden = true;
  ui('history-panel').hidden = true;
  ui('close-analysis').hidden = false;
}

function openReplay() {
  replay.open(state.plies, state.gameResult);
}

// Commits the currently-selected cards for the given player, updates state.
function playCurrent(isPlayer, info) {
  const hand      = isPlayer ? state.player : state.cpu;
  const played    = hand.filter(c => c.selected);
  const remaining = hand.filter(c => !c.selected);

  const moveId = Big2.moveIdForCards(countsFromCards(played));
  recordPly(isPlayer ? 'player' : 'cpu', moveId, played, info);

  played.forEach(c => { c.selected = false; state.discard[numToIdx(c.number)]++; });
  state.current  = played;
  state.currType = playType(played);

  // Track the move-id sequence for the NN (this play becomes the new trick).
  state.moveHistory.push(moveId);
  state.lastMoveId = moveId;

  const label = isPlayer ? 'You' : 'CPU';
  pushHistory(isPlayer ? 'player' : 'cpu',
    `${label} played ${typeName(state.currType)} — ${cardsShortString(played)}`);

  if (isPlayer) {
    state.player = remaining;
    if (state.player.length === 0) { endGame('player'); return; }
  } else {
    state.cpu = remaining;
    if (state.cpu.length === 0) { endGame('cpu'); return; }
  }
  state.turn = !isPlayer;
}

// ─── CPU AI (neural net + search, in a Web Worker) ─────────────────────────────────────

// Selects `cards` (a 13-element rank-count vector from the engine) out of the
// CPU's hand by marking matching cards (suit-agnostic). Returns true if the
// full requested combination was found.
function selectCpuCards(cards) {
  let ok = true;
  for (let idx = 0; idx < 13; idx++) {
    let need = cards[idx];
    if (need === 0) continue;
    const num = idxToNum(idx);
    for (const card of state.cpu) {
      if (need === 0) break;
      if (card.number === num && !card.selected) { card.selected = true; need--; }
    }
    if (need > 0) ok = false;  // engine asked for cards we don't hold (shouldn't happen)
  }
  return ok;
}

// The CPU's move never shows sooner than this after the player's (a search can be
// near-instant in the endgame, or already done while the player was thinking).
const MIN_RESPONSE_MS = 900;
// While the player has at most this many options (1: a forced pass), the CPU's
// reply to each is searched during the player's turn. Each search sees only what
// the CPU would see after that move; the player's hand only decides which to start.
const PONDER_MAX = 4;
const ponders = new Map();   // move history after the player's move -> search promise

// The CPU's search request once the player has made `playerMove` (undefined: the
// position as it stands).
function cpuRequest(playerMove) {
  const req = {
    hand: countsFromCards(state.cpu),
    discard: state.discard.slice(),
    oppCount: state.player.length,
    lastMove: state.lastMoveId,
    history: state.moveHistory.slice(),
    mode: state.mode,           // which net plays (worker.js netFor)
    myPts: state.cpuScore,      // CPU's own points
    oppPts: state.playerScore,  // human opponent's points
  };
  if (playerMove !== undefined) {
    const cards = Big2.cardsForMove(playerMove);
    cards.forEach((n, r) => { req.discard[r] += n; });
    req.oppCount -= Big2.move(playerMove).total;
    req.lastMove = playerMove;   // a pass leaves the CPU the lead: kPASS
    req.history.push(playerMove);
  }
  return req;
}

function cancelPonders() {
  for (const p of ponders.values()) p.cancel();
  ponders.clear();
}

// Start the CPU's searches while the player has a few options to consider.
function startPonders() {
  cancelPonders();
  if (!state.turn || state.gamePhase !== 'play' || !Big2.isReady()) return;
  const options = Big2.legalMoves(countsFromCards(state.player), state.lastMoveId);
  if (options.length > PONDER_MAX || (options.length === 1 && options[0] === Big2.kPASS)) return;
  options.sort((a, b) => (a === Big2.kPASS ? -1 : b === Big2.kPASS ? 1 : 0));
  for (const m of options) {
    if (m !== Big2.kPASS && Big2.move(m).total === state.player.length) continue;  // ends the hand
    const req = cpuRequest(m);
    const p = Big2.selectMove(req);
    p.catch(() => {});   // cancelled: never awaited
    ponders.set(req.history.join(','), p);
  }
}

// Asks the AZ worker (ONNX + MCTS) for the CPU's move and applies it.
async function cpuChoose() {
  const hand = state.plies;
  const t0 = performance.now();
  const key = state.moveHistory.join(',');
  let search = ponders.get(key);   // already searched while the player was thinking
  ponders.delete(key);
  cancelPonders();
  if (search) console.log('[cpu search] reusing the search started during your turn');
  else search = Big2.selectMove(cpuRequest());
  let info;
  try { info = await search; }
  catch (error) {
    if (hand !== state.plies) return;
    throw error;
  }
  const wait = MIN_RESPONSE_MS - (performance.now() - t0);
  if (wait > 0) await new Promise((r) => setTimeout(r, wait));
  if (hand !== state.plies) return;
  const moveId = info.moveId;

  if (moveId === Big2.kPASS || !selectCpuCards(Big2.cardsForMove(moveId))) {
    // Pass: trick ends, the player (who led last) leads next.
    state.cpu.forEach(c => { c.selected = false; });
    recordPly('cpu', Big2.kPASS, [], info);
    state.moveHistory.push(Big2.kPASS);
    state.lastMoveId = Big2.kPASS;
    pushHistory('cpu', 'CPU passed');
    state.current  = [];
    state.currType = [0, 0, 0];
    state.turn     = true;
    return;
  }
  playCurrent(false, info);
}

function fillStraight(clicked) {
  const selectedCards = state.player.filter(card => card.selected);
  const selected = countsFromCards(selectedCards);
  const clickedRank = numToIdx(clicked.number);
  if (selected[clickedRank] || selected.filter(Boolean).length !== 2) return false;
  const ordinarySelection = [...selectedCards, ...state.player.filter(card => card.number === clicked.number)];
  if (validPlay(playType(ordinarySelection), state.currType)) return false;

  const legal = Big2.legalMoves(countsFromCards(state.player), state.lastMoveId);
  const move = straightBetween(selected, clickedRank, legal.map(id => Big2.move(id)));
  if (!move) return false;

  const remaining = move.cards.map((count, rank) => count - selected[rank]);
  // Keep the endpoints and use the exact suit the player clicked.
  for (const card of [clicked, ...state.player]) {
    const rank = numToIdx(card.number);
    if (!card.selected && remaining[rank] > 0) {
      card.selected = true;
      remaining[rank]--;
    }
  }
  return true;
}

// ─── Rendering ────────────────────────────────────────────────────────────────

function renderHand(cards, container, faceDown, onCardClick) {
  container.innerHTML = '';
  if (!cards.length) return;
  const fan = document.createElement('div');
  fan.className = 'hand-fan';
  cards.forEach((card, i) => {
    const el = makeCardEl(card, false, faceDown);
    el.dataset.index = String(i);
    if (onCardClick) {
      el.addEventListener('click', () => onCardClick(i));
      el.addEventListener('contextmenu', event => {
        if (onCardClick(i, true)) event.preventDefault();
      });
    }
    fan.appendChild(el);
  });
  container.appendChild(fan);
}

function renderTrick(cards, container) {
  container.innerHTML = '';
  if (!cards.length) return;
  const row = document.createElement('div');
  row.className = 'trick-cards';
  cards.forEach(card => row.appendChild(makeCardEl(card, true, false)));
  container.appendChild(row);
}

function typeName(ct) {
  if (ct[0] === 1 && ct[1] === 1) return 'Single';
  if (ct[0] === 1) return `${ct[1]}-card Straight`;
  if (ct[0] === 2 && ct[1] === 1) return 'Pair';
  if (ct[0] === 2) return `${ct[1]}-pair Sisters`;
  if (ct[0] === 3 && ct[1] === 1) return 'Triple';
  if (ct[0] === 3) return `${ct[1]}-triple Straight`;
  if (ct[0] === 4) return 'Bomb';
  if (ct[0] === 5) return 'Full House';
  return '';
}

function renderBoard() {
  if (state.gamePhase !== 'play' && state.gamePhase !== 'review') return;
  const reviewing = state.gamePhase === 'review';

  // Scores
  const single = state.mode === 'single';
  document.getElementById('player-score').textContent = single ? state.playerWins : state.playerScore;
  document.getElementById('cpu-score').textContent    = single ? state.cpuWins : state.cpuScore;
  document.querySelectorAll('.score-unit').forEach((el) => { el.textContent = single ? 'won' : 'pts'; });
  document.getElementById('series-status').textContent = single ? 'Single games' : 'First to 50 pts wins the series';

  // CPU hand (face-down during play; revealed face-up at hand's end)
  renderHand(state.cpu, document.getElementById('cpu-hand'), !reviewing, null);
  document.getElementById('cpu-count').textContent = state.cpu.length;

  // Trick area
  renderTrick(state.current, document.getElementById('current-trick'));
  ui('discard-pile').hidden = false;
  renderDiscard(state.discard, state.current);
  const label = document.getElementById('trick-label');
  if (reviewing) {
    const winner = state.gameResult && state.gameResult.winner === 'player' ? 'You' : 'CPU';
    label.textContent = `Hand over — ${winner} played the final ${typeName(state.currType) || 'card'}`;
  } else if (state.currType[0] === 0) {
    label.textContent = state.turn ? 'Your lead — play any combination' : 'CPU is leading…';
  } else {
    label.textContent = typeName(state.currType) + ' on the table';
  }

  // Does the player have a legal response, or are they forced to pass?
  const yourTurn = state.turn && state.gamePhase === 'play';
  let mustPass = false;
  if (yourTurn && state.currType[0] !== 0 && Big2.isReady()) {
    mustPass = Big2.legalMoveCount(countsFromCards(state.player),
                                   state.lastMoveId) === 0;
  }

  // Turn indicator
  const ind = document.getElementById('turn-indicator');
  if (reviewing) {
    ind.textContent = 'Hand over';
    ind.className = 'review-turn';
  } else if (mustPass) {
    ind.textContent = 'No legal play — you must pass';
    ind.className = 'must-pass';
  } else {
    ind.textContent = state.turn ? 'Your turn' : 'CPU is thinking…';
    ind.className   = state.turn ? 'your-turn' : 'cpu-turn';
  }

  // Player hand with click handlers
  renderHand(state.player, document.getElementById('player-hand'), false, (i, selectRank = false) => {
    if (!state.turn || state.gamePhase !== 'play') return false;
    const card = state.player[i];
    if (!(selectRank && fillStraight(card))) {
      const group = selectRank ? state.player.filter(other => other.number === card.number) : [card];
      const selected = !group.every(other => other.selected);
      for (const other of group) other.selected = selected;
    }
    state.invalidMove = false;
    renderBoard();
    return true;
  });

  previewHint();

  // Button states: normal controls during play, a single "see result" in review.
  const playBtn   = document.getElementById('play-btn');
  const passBtn   = document.getElementById('pass-btn');
  const clearBtn  = document.getElementById('clear-btn');
  const resultBtn = document.getElementById('result-btn');
  document.getElementById('replay-btn').style.display = reviewing ? '' : 'none';
  [playBtn, passBtn, clearBtn].forEach(b => {
    b.style.display = reviewing ? 'none' : '';
  });
  resultBtn.style.display = reviewing ? '' : 'none';

  playBtn.disabled  = !yourTurn;
  passBtn.disabled  = !yourTurn || state.currType[0] === 0;
  clearBtn.disabled = !yourTurn;
  passBtn.classList.toggle('btn-green', mustPass);
  passBtn.classList.toggle('btn-gray', !mustPass);

  if (state.invalidMove) {
    playBtn.textContent = 'Invalid!';
    playBtn.classList.add('btn-invalid');
  } else {
    playBtn.textContent = 'Play';
    playBtn.classList.remove('btn-invalid');
  }
}

function renderHistory() {
  const list = document.getElementById('history-list');
  if (!list) return;
  list.innerHTML = '';
  const complete = !!state.gameResult;
  for (const [index, ply] of state.plies.entries()) {
    const move = Big2.move(ply.moveId);
    const entry = document.createElement('button');
    entry.className = 'move-entry history-' + ply.who;
    entry.textContent = (index + 1) + '. ' + (ply.who === 'player' ? 'You' : 'CPU') + ' ';
    appendMove(entry, move);
    entry.disabled = !complete;
    entry.addEventListener('click', () => openAnalysis(index, false));
    list.appendChild(entry);
  }
  list.scrollTop = list.scrollHeight;
}

function renderAll() {
  renderOverlay();
  renderBoard();
  renderHistory();
  refreshHints();
  if (state.gamePhase === 'review' && ui('autoanalyse').checked && state.autoReviewed !== state.plies) {
    state.autoReviewed = state.plies;
    openAnalysis();
  }
}

// ─── Overlay / Menus ──────────────────────────────────────────────────────────

function renderOverlay() {
  const overlay = document.getElementById('overlay');
  const content = document.getElementById('overlay-content');
  ui('next-series-hand').hidden = state.mode !== 'series' || !state.gameResult ||
    state.gameResult.seriesWon || !['review', 'gameover'].includes(state.gamePhase);

  const host = state.showRules ? document.getElementById('layout') : document.getElementById('game-board');
  if (overlay.parentElement !== host) host.appendChild(overlay);
  overlay.classList.toggle('board-result', !state.showRules);
  // Rules overlay takes priority and doesn't change gamePhase
  if (state.showRules) {
    overlay.classList.remove('hidden');
    renderRulesPage(content);
    return;
  }

  // During play and the end-of-hand review, the overlay stays out of the way
  // so the board (and final move) is visible.
  if (state.gamePhase === 'play' || state.gamePhase === 'menu') {
    overlay.classList.add('hidden');
    return;
  }

  overlay.classList.remove('hidden');
  content.innerHTML = '';

  if (state.gamePhase === 'gameover' || state.gamePhase === 'review') {
    const r = state.gameResult;
    const youWon = r.winner === 'player';
    const single = state.mode === 'single';
    content.innerHTML = `
      <h1 class="overlay-title">${youWon ? 'You Win!' : 'CPU Wins'}</h1>
      <p class="overlay-sub">${youWon ? 'CPU' : 'You'} had <strong>${r.loserRemaining}</strong> card${r.loserRemaining !== 1 ? 's' : ''} remaining</p>
      ${single ? `
      <div class="overlay-scores">
        <span>You: <strong>${state.playerWins}</strong> won</span>
        <span>CPU: <strong>${state.cpuWins}</strong> won</span>
      </div>` : `
      <p class="overlay-sub">Points earned: <strong>${r.points}</strong>${r.bonus ? ` (${r.loserRemaining}-card bonus)` : ''}</p>
      <div class="overlay-scores">
        <span>You: <strong>${state.playerScore}</strong> pts</span>
        <span class="series-note">First to 50 pts wins series</span>
        <span>CPU: <strong>${state.cpuScore}</strong> pts</span>
      </div>`}
      ${luckHtml()}
      <div class="overlay-btns">
        ${r.seriesWon
          ? `<button id="series-result-btn" class="btn btn-green">Series Result</button>`
          : `${single ? '<button id="next-game-btn" class="btn btn-green">Play Again</button>' : ''}
             <button id="menu-btn" class="btn btn-gray">${single ? 'Menu' : 'Quit Series'}</button>`}
        <button id="replay-btn-over" class="btn btn-indigo">Replay hand</button>
        <button id="analysis-btn" class="btn btn-indigo">Analyse</button>
        ${simButton()}
      </div>
    `;
    document.getElementById('replay-btn-over').addEventListener('click', openReplay);
    document.getElementById('analysis-btn').addEventListener('click', () => openAnalysis());
    document.getElementById('sim-btn')?.addEventListener('click', openSimulation);
    if (r.seriesWon) {
      document.getElementById('series-result-btn').addEventListener('click', () => {
        state.gamePhase = 'series-over';
        renderOverlay();
      });
    } else {
      document.getElementById('next-game-btn')?.addEventListener('click', startGame);
      document.getElementById('menu-btn').addEventListener('click', toMenu);
    }

  } else if (state.gamePhase === 'series-over') {
    const r = state.gameResult;
    const youWon = r.seriesWinner === 'player';
    content.innerHTML = `
      <h1 class="overlay-title">${youWon ? 'You Win the Series!' : 'CPU Wins the Series'}</h1>
      <div class="overlay-scores">
        <span>You: <strong>${state.playerScore}</strong> pts</span>
        <span>CPU: <strong>${state.cpuScore}</strong> pts</span>
      </div>
      ${luckHtml()}
      <div class="overlay-btns">
        <button id="new-series-btn" class="btn btn-green">New Series</button>
        <button id="menu-btn" class="btn btn-gray">Menu</button>
        <button id="replay-btn-series" class="btn btn-indigo">Replay last hand</button>
        <button id="analysis-btn" class="btn btn-indigo">Analyse</button>
        ${simButton()}
      </div>
    `;
    document.getElementById('replay-btn-series').addEventListener('click', openReplay);
    document.getElementById('analysis-btn').addEventListener('click', () => openAnalysis());
    document.getElementById('sim-btn')?.addEventListener('click', openSimulation);
    document.getElementById('new-series-btn').addEventListener('click', () => begin('series'));
    document.getElementById('menu-btn').addEventListener('click', toMenu);
  }
}

function renderRulesPage(content) {
  const pages = getRulesPages();
  const page  = pages[state.rulesPage - 1];
  content.innerHTML = `
    <h2 class="overlay-title rules-page-title">${page.title}</h2>
    <div class="rules-text">${page.content}</div>
    <div class="overlay-btns">
      ${state.rulesPage > 1
        ? `<button id="rules-prev" class="btn btn-gray">← Back</button>`
        : ''}
      <button id="rules-close" class="btn btn-gray">${state.gamePhase === 'play' ? 'Close' : 'Back to Menu'}</button>
      ${state.rulesPage < pages.length
        ? `<button id="rules-next" class="btn btn-indigo">Next →</button>`
        : ''}
    </div>
    <p style="text-align:center;font-size:0.78rem;color:#6b7280;margin-top:-4px">
      Page ${state.rulesPage} of ${pages.length}
    </p>
  `;
  document.getElementById('rules-close').addEventListener('click', hideRulesOverlay);
  if (state.rulesPage > 1) {
    document.getElementById('rules-prev').addEventListener('click', () => {
      state.rulesPage--;
      renderRulesPage(content);
    });
  }
  if (state.rulesPage < pages.length) {
    document.getElementById('rules-next').addEventListener('click', () => {
      state.rulesPage++;
      renderRulesPage(content);
    });
  }
}

// ─── Rules Content ────────────────────────────────────────────────────────────
function getRulesPages() {
  return [
    {
      title: 'Overview & Setup',
      content: `
        <p><strong>Goal:</strong> Be the first to play all your cards. In a series, accumulate points by leaving your opponent with more cards.</p>
        <p><strong>Deck:</strong> Standard 52-card deck — remove three 2s and one Ace, leaving one 2 and three Aces. Suits are ignored; only ranks matter.</p>
        <p><strong>Deal:</strong> Shuffle and split into three piles of 16. Each player takes one pile; the third is unused so hands are partly unknown.</p>
        <p><strong>Initiative:</strong> The player with 3♠ goes first. If neither has it, check 4♠, 5♠, … In a series, the previous winner leads every game after the first.</p>
      `,
    },
    {
      title: 'How to Play',
      content: `
        <p>The player with initiative starts a trick by playing any valid combination. The opponent must play the <strong>same combination type and length at a higher rank</strong>, or pass. If either player passes, the trick ends — the last player to play wins the trick and leads the next one with any combination.</p>
        <h3>Valid Combinations</h3>
        <ul>
          <li><strong>Single:</strong> Any one card. Order: 3 &lt; 4 &lt; … &lt; K &lt; A &lt; 2 (highest).</li>
          <li><strong>Pair:</strong> Two cards of the same rank. No double 2.</li>
          <li><strong>Triple:</strong> Three of the same rank. Triple Ace = Bomb.</li>
          <li><strong>Full House:</strong> Triple + pair of a different rank. Ranked by the triple.</li>
          <li><strong>Straight:</strong> 5+ consecutive singles. A can follow K; 2 can be high (J-Q-K-A-2) or low (2-3-4-5-6). Note: A-2-3-4-5 is <em>invalid</em>.</li>
          <li><strong>Sisters:</strong> 2+ consecutive pairs (e.g. 6-6, 7-7). No double 2. Ranked by highest pair.</li>
          <li><strong>Triple Straight:</strong> 2+ consecutive triples. Ranked by highest triple.</li>
          <li><strong>Bomb:</strong> Four of same rank, or triple Ace (highest bomb). You may add one extra card. Beats any non-bomb; compared by bomb rank. Ace bomb is the highest.</li>
        </ul>
      `,
    },
    {
      title: 'Scoring & Series',
      content: `
        <p>The first player to play all their cards wins the game.</p>
        <p><strong>Points:</strong> The winner scores the number of cards left in the loser's hand. If the loser barely played, a fixed bonus score applies <em>instead</em> (it replaces the count, it doesn't add to it):</p>
        <ul>
          <li>16 cards remaining (never played): 50 points</li>
          <li>15 cards remaining: 40 points</li>
          <li>14 cards remaining: 30 points</li>
          <li>13 cards remaining: 20 points</li>
        </ul>
        <p><strong>Series:</strong> The first player to reach <strong>50 points</strong> wins the series. The winner of each game leads the next.</p>
        <p><strong>Single game:</strong> No points: only winning counts, however many cards are left.</p>
        <p>After any game you can go back to the menu to switch or start fresh.</p>
      `,
    },
  ];
}

// ─── Game Flow ────────────────────────────────────────────────────────────────
function showRulesOverlay() {
  state.showRules = true;
  state.rulesPage = 1;
  renderOverlay();
}

function hideRulesOverlay() {
  state.showRules = false;
  renderAll();
}

function startGame() {
  closeAnalysis();
  cancelPonders();
  state.gameResult = null;
  deal();
  state.current     = [];
  state.currType    = [0, 0, 0];
  state.discard     = new Array(13).fill(0);
  state.gamePhase   = 'play';
  state.showRules   = false;
  state.invalidMove = false;
  state.history     = [];
  state.moveHistory = [];
  state.lastMoveId  = 0;
  state.plies       = [];
  pushHistory('system', state.turn ? 'New hand — your lead.' : 'New hand — CPU leads.');
  renderAll();
  if (!state.turn) {
    scheduleCpuTurn();
  }
}

function begin(mode) {
  state.mode = mode;
  resetScores();
  startGame();
}

function resetScores() {
  state.playerScore = 0;
  state.cpuScore    = 0;
  state.playerWins  = 0;
  state.cpuWins     = 0;
  state.lastWinner  = null;
  state.gameResult  = null;
  state.tally       = [];
}

function toMenu() {
  closeAnalysis();
  cancelPonders();
  resetScores();
  state.plies = [];
  state.player = [];
  state.cpu = [];
  state.current = [];
  ui('player-hand').replaceChildren();
  ui('cpu-hand').replaceChildren();
  ui('current-trick').replaceChildren();
  ui('discard-pile').hidden = true;
  ui('turn-indicator').textContent = 'Choose a game';
  ui('trick-label').textContent = 'Waiting for play';
  for (const id of ['play-btn', 'pass-btn', 'clear-btn']) ui(id).disabled = true;
  ui('result-btn').style.display = 'none';
  ui('replay-btn').style.display = 'none';
  state.gamePhase   = 'menu';
  state.showRules   = false;
  state.history     = [];
  renderAll();
}

function scheduleCpuTurn() {
  const hand = state.plies;
  setTimeout(() => {
    if (state.plies === hand) runCpuTurn();
  }, 0);
}

async function runCpuTurn() {
  // Guard: only run when it's actually the CPU's turn during active play
  if (state.gamePhase !== 'play' || state.turn) return;
  const hand = state.plies;
  await cpuChoose();
  if (hand !== state.plies) return;
  renderAll();
  startPonders();
}

// ─── Event Handlers ───────────────────────────────────────────────────────────
document.getElementById('play-btn').addEventListener('click', () => {
  if (!state.turn || state.gamePhase !== 'play') return;
  if (!state.player.some(card => card.selected)) {
    const plays = Big2.legalMoves(countsFromCards(state.player), state.lastMoveId)
      .filter(moveId => moveId !== Big2.kPASS);
    if (plays.length === 1) selectPlayerCards(plays[0]);
  }
  const type = getPlay();
  if (validPlay(type, state.currType)) {
    state.invalidMove = false;
    playCurrent(true);
    renderAll();
    if (state.gamePhase === 'play') {
      scheduleCpuTurn();
    }
  } else {
    state.invalidMove = true;
    renderBoard();
    setTimeout(() => {
      state.invalidMove = false;
      const btn = document.getElementById('play-btn');
      if (btn) { btn.textContent = 'Play'; btn.classList.remove('btn-invalid'); }
    }, 1200);
  }
});

document.getElementById('pass-btn').addEventListener('click', () => {
  if (!state.turn || state.currType[0] === 0 || state.gamePhase !== 'play') return;
  recordPly('player', Big2.kPASS, []);
  state.moveHistory.push(Big2.kPASS);
  state.lastMoveId = Big2.kPASS;
  pushHistory('player', 'You passed');
  state.current  = [];
  state.currType = [0, 0, 0];
  state.turn     = false;
  renderAll();
  scheduleCpuTurn();
});

document.getElementById('clear-btn').addEventListener('click', () => {
  if (state.gamePhase !== 'play') return;
  state.player.forEach(c => { c.selected = false; });
  state.invalidMove = false;
  renderBoard();
});

document.getElementById('result-btn').addEventListener('click', () => {
  if (state.gamePhase !== 'review') return;
  state.gamePhase = 'gameover';
  renderAll();
});

document.getElementById('replay-btn').addEventListener('click', openReplay);

ui('start-single').addEventListener('click', () => begin('single'));
ui('start-series').addEventListener('click', () => begin('series'));
ui('next-series-hand').addEventListener('click', startGame);
ui('sidebar-rules').addEventListener('click', showRulesOverlay);
ui('close-analysis').addEventListener('click', closeAnalysis);
ui('live-top').addEventListener('change', showHints);
ui('live-depth').addEventListener('click', () => {
  const button = ui('live-depth');
  infiniteLiveSearch = !infiniteLiveSearch;
  button.setAttribute('aria-pressed', String(infiniteLiveSearch));
  button.textContent = infiniteLiveSearch ? 'Infinite' : 'Quick';
  refreshHints();
});
ui('live-moves').addEventListener('pointerleave', () => {
  if (focusedHint == null) showHints();
});
ui('live-engine').addEventListener('change', () => {
  showHints();
  refreshHints();
});
ui('analysis-frame').addEventListener('load', () => {
  frameSizeObserver?.disconnect();
  const frame = ui('analysis-frame');
  if (frame.hidden) return;
  const root = frame.contentDocument.body;
  frameSizeObserver = new ResizeObserver(() => {
    frame.style.height = root.scrollHeight + 'px';
  });
  frameSizeObserver.observe(root);
});

document.addEventListener('keydown', e => {
  if (e.defaultPrevented) return;
  if (e.key === 'Escape' && state.showRules) {
    e.preventDefault();
    hideRulesOverlay();
    return;
  }
  if (!state.showRules && !replay.isOpen() && engineShortcut(e)) {
    const frame = ui('analysis-frame');
    const toggle = frame.hidden ? ui('live-engine') : frame.contentDocument?.getElementById('toggle');
    toggle?.click();
    e.preventDefault();
    return;
  }
  if (state.showRules || replay.isOpen() || !ui('analysis-frame').hidden ||
      ['BUTTON', 'INPUT', 'SELECT', 'SUMMARY'].includes(e.target?.tagName)) return;  // replay has its own keys
  if (state.gamePhase === 'review' && (e.key === ' ' || e.key === 'Enter')) {
    e.preventDefault();
    document.getElementById('result-btn').click();
    return;
  }
  if (state.gamePhase !== 'play' || !state.turn) return;
  if (e.key === ' ' || e.key === 'Enter') {
    e.preventDefault();
    document.getElementById('play-btn').click();
  } else if (e.key === 'p' || e.key === 'P') {
    document.getElementById('pass-btn').click();
  } else if (e.key === 'Escape') {
    document.getElementById('clear-btn').click();
  }
});

// ─── Initialise ───────────────────────────────────────────────────────────────
function setLoadingProgress(frac) {
  const pct = Math.round(frac * 100);
  const bar = document.getElementById('ai-progress-bar');
  const txt = document.getElementById('ai-progress-text');
  if (bar) bar.style.width = pct + '%';
  if (txt) txt.textContent = pct + '%';
}

(async function boot() {
  try {
    await Big2.init(setLoadingProgress);
  } catch (e) {
    const txt = document.getElementById('ai-progress-text');
    if (txt) txt.textContent = 'Failed to load AI: ' + (e && e.message ? e.message : e);
    return;
  }
  const loading = document.getElementById('ai-loading');
  if (loading) loading.classList.add('hidden');
  ui('start-single').disabled = false;
  ui('start-series').disabled = false;
  toMenu();
})();
