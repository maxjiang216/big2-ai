// No unfinished position may be worth more than winning it right now, or less than losing it
// right now: every node of the search tree is checked, over random positions,
// scores and (fake) net outputs.   node test_value_scale.mjs
import { readFileSync } from 'fs';
import assert from 'assert/strict';
import { MoveTable, kPASS, kUs, handSize } from './engine.js';
import { Search } from './mcts.js';

const read = (f) => JSON.parse(readFileSync(new URL(f, import.meta.url), 'utf8'));
const tbl = new MoveTable(read('./az_moves.json')), seriesTable = read('./series_v_gen5.json');
let seed = 11;
const rnd = () => { seed = (Math.imul(seed, 1103515245) + 12345) >>> 0; return seed / 2 ** 32; };
const int = (n) => Math.floor(rnd() * n);
const arr = (n, f) => Float32Array.from({ length: n }, f);

function violations(convertNet) {
  let bad = 0, nodes = 0;
  seed = 11;
  for (let g = 0; g < 200; ++g) {
    const deck = tbl.maxDeck.flatMap((k, r) => new Array(k).fill(r));
    const draw = (n) => { const h = new Array(13).fill(0); for (let i = 0; i < n; ++i) h[deck.splice(int(deck.length), 1)[0]]++; return h; };
    const ourHand = draw(1 + int(16));
    const oppSize = 1 + int(16);
    const leads = tbl.computeLegalMoves(draw(16), kPASS);
    const lastMove = g % 2 ? leads[int(leads.length)] : kPASS;
    const s = new Search(tbl, { ourHand, discard: new Array(13).fill(0), oppSize, lastMove, side: kUs, myPts: int(50), oppPts: int(50) },
      [], { sims: 80, seriesTable, convertNet });
    for (let i = 0; i < 80; ++i) {
      const leaf = s.selectLeaf();
      // A single-game net is told 49-49 whatever the score; a series net the real one.
      if (leaf) assert.deepEqual([leaf.feat.myPts, leaf.feat.oppPts], convertNet ? [49, 49] : [s.root.st.myPts, s.root.st.oppPts]);
      if (leaf) s.applyEval({ value: rnd(), policy: arr(138, rnd), behavior: arr(458, rnd), qa: arr(458, rnd) });
    }
    s.finalize();
    (function walk(n) {
      if (!n.expanded) return;
      // Finished hands are exact, and have no "what if the other side won now".
      if (handSize(n.st.ourHand) === 0 || n.st.oppSize === 0) return;
      nodes++;
      if (n.value > s.winValue(n.st) + 1e-6 || n.value < s.lossValue(n.st) - 1e-6) bad++;
      for (const e of n.edges) if (e.child) walk(e.child);
    })(s.root);
  }
  return { bad, nodes };
}
const fixed = violations(true), old = violations(false);
assert.equal(fixed.bad, 0, `${fixed.bad} of ${fixed.nodes} nodes out of bounds`);
assert.ok(old.bad > 0, 'the check should catch the old mixed scale');
console.log(`web value scale: ALL PASS (${fixed.nodes} nodes; old mixed scale broke ${old.bad} of ${old.nodes})`);
