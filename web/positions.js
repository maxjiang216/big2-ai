import { requestForPly, countsOf } from './replay.js';
import { RANK_MAX } from './belief.js';

const thresholds = [[.2,'Blunder'], [.1,'Mistake'], [.05,'Inaccuracy']];
export const perspective = (value, mover, seat) => mover === seat ? value : 1 - value;
export function grade(info, played, forced) {
  if (!info || played == null || forced) return null;
  const find = id => info.candidates.find(c => c.moveId === id);
  const best = find(info.moveId), actual = find(played);
  if (!actual?.checked || !best?.checked || actual.value == null || best.value == null) return null;
  const loss = Math.max(0, best.value - actual.value);
  // Scale by the available series swing, with a floor for near-decided scores.
  const scale = Math.max(.01, info.range ?? 1);
  return { loss, mark: thresholds.find(([t]) => loss >= t * scale)?.[1] ?? '' };
}

export function legal(p, engine) {
  return engine.legalMoves(requestForPly(p).hand, p.lastMove);
}

const key = c => c.number + ':' + c.suit;
const same = (a,b) => JSON.stringify(a) === JSON.stringify(b);
const cards = list => list.map(key).sort();
function check(ok, message) {
  if (!ok) throw new Error(message);
}

export function advance(p, id, engine, played) {
  check(legal(p, engine).includes(id), 'Illegal move');
  const field = p.who + 'Hand';
  const need = engine.cardsForMove(id).slice();
  if (played) check(Array.isArray(played), 'Invalid played cards');
  const taken = [];
  const rest = p[field].filter(c => {
    if (played) return !played.some(x => key(c) === key(x));
    const i = (c.number + 10) % 13;
    if (need[i]-- <= 0) return true;
    taken.push(c);
    return false;
  });
  if (played) check(same(countsOf(played), need) && rest.length + played.length === p[field].length,
                    'Played cards do not match the hand');
  return {
    playerHand:p.playerHand, cpuHand:p.cpuHand, [field]:rest,
    mode:p.mode, playerPts:p.playerPts, cpuPts:p.cpuPts,
    trick:played ?? taken,
    who:p.who === 'cpu' ? 'player' : 'cpu', lastMove:id,
    discard:p.discard.map((n,i) => n + engine.cardsForMove(id)[i]),
    history:[...p.history,id], winner:rest.length ? null : p.who,
  };
}

export function loadHand(data, engine) {
  const rows = data?.plies;
  check(Array.isArray(rows) && rows.length && rows.length <= 62, 'Expected a saved hand with a list of moves');
  const first = rows[0];
  check(['cpu','player'].includes(first?.who), 'Missing opening seat');
  const mode = first.mode ?? 'single';
  check(['single','series'].includes(mode) && [first.cpuPts,first.playerPts].every(n =>
    Number.isInteger(n) && n >= 0 && n < 50), 'Invalid mode or score');
  function hand(list) {
    check(Array.isArray(list) && list.length === 16, 'Expected 16 cards per seat');
    return list.map(({number,suit}) => {
      check(Number.isInteger(number) && number >= 1 && number <= 13 && ['0','1','2','3'].includes(suit),
            'Invalid card');
      return {number,suit};
    });
  }
  let p = {who:first.who, mode, playerPts:first.playerPts, cpuPts:first.cpuPts,
    cpuHand:hand(first.cpuHand), playerHand:hand(first.playerHand),
    discard:Array(13).fill(0), history:[], lastMove:0};
  const deal = [...p.cpuHand,...p.playerHand];
  check(new Set(cards(deal)).size === 32 && countsOf(deal).every((n,i)=>n<=RANK_MAX[i]), 'Impossible deal');
  const result = [];
  for (const [index,row] of rows.entries()) {
    try {
      check(!p.winner && (row.mode ?? 'single') === mode &&
        ['who','playerPts','cpuPts','discard','history','lastMove'].every(k=>same(row[k],p[k])) &&
        ['playerHand','cpuHand'].every(k=>same(cards(row[k]),cards(p[k]))), 'Inconsistent position');
      check(Array.isArray(row.played), 'Missing played cards');
      result.push({...p,moveId:row.moveId});
      p = advance(p,row.moveId,engine,row.played);
    } catch (e) { throw new Error('Invalid move ' + (index + 1) + " · " + e.message); }
  }
  check(p.winner && (!data.result || data.result.winner === p.winner), 'Incomplete hand or wrong winner');
  return result;
}
