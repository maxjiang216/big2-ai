import { handSize, pointsForCards, kUs } from './engine.js';

// Follow the search's preferred continuations and its modeled reply probabilities.
// Leave leaf probability unresolved whenever the search has no final score.
export function scoreOutcomes(search, moveId) {
  const scores = new Map();
  let remaining = 2000;
  function add(points, mass) {
    scores.set(points, (scores.get(points) ?? 0) + mass);
  }
  function visit(node, mass) {
    if (!node || --remaining < 0 || mass < .00001) return;
    const ours = handSize(node.st.ourHand);
    const theirs = node.st.oppSize;
    if (!ours || !theirs) {
      add(ours ? -pointsForCards(ours) : pointsForCards(theirs), mass);
      return;
    }
    if (node.terminal) {
      if (search.tbl.moves[node.forcedWinMove]?.total === ours) add(pointsForCards(theirs), mass);
      return;
    }
    if (node.st.side === kUs) {
      let best;
      for (const edge of node.edges) {
        if (edge.child?.expanded && (!best || edge.child.value > best.child.value)) best = edge;
      }
      visit(best?.child, mass);
      return;
    }
    for (const edge of node.edges) {
      if (search.tbl.moves[edge.moveId].total === theirs) add(-pointsForCards(ours), mass * edge.prior);
      else visit(edge.child, mass * edge.prior);
    }
  }
  const { root } = search;
  const move = search.tbl.moves[moveId];
  if (move?.total === handSize(root.st.ourHand)) add(pointsForCards(root.st.oppSize), 1);
  else visit(root.edges.find(edge => edge.moveId === moveId)?.child, 1);
  let win = 0, loss = 0, points = 0;
  for (const [score, mass] of scores) {
    if (score > 0) win += mass;
    else loss += mass;
    points += score * mass;
  }
  const unknown = Math.max(0, 1 - win - loss);
  return {
    scores: [...scores].sort(([a], [b]) => b - a), win, loss, unknown,
    minEV: points - unknown * pointsForCards(handSize(root.st.ourHand) - (move?.total ?? 0)),
    maxEV: points + unknown * pointsForCards(root.st.oppSize),
  };
}
