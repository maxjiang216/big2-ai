import assert from 'node:assert/strict';
import { scoreOutcomes } from './outcomes.js';

const node = (ours, oppSize, side, edges = []) => ({
  st: { ourHand: [ours, ...Array(12).fill(0)], oppSize, side }, edges, expanded: true,
});
const search = {
  tbl: { moves: [{total:0}, {total:1}, {total:4}] },
  root: node(4, 3, 0, [{
    moveId: 1,
    child: node(3, 3, 1, [
      {moveId:0, prior:.5, child:node(0, 3, 0)},
      {moveId:1, prior:.25, child:node(3, 0, 0)},
      {moveId:1, prior:.25},
    ]),
  }]),
};
assert.deepEqual(scoreOutcomes(search, 1), {
  scores:[[3,.5],[-3,.25]], win:.5, loss:.25, unknown:.25, minEV:0, maxEV:1.5,
});
assert.deepEqual(scoreOutcomes(search, 2), {
  scores:[[3,1]], win:1, loss:0, unknown:0, minEV:3, maxEV:3,
});
console.log('Score outcomes passed');
