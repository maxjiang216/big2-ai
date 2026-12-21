// How many net calls a complete endgame fan-out would need (torch-free).
//
//   make fanout_size && ./bin/fanout_size [games=2000] [seed=1] [cap=2000000]
//
//   [max_total=8]; rows are (mover's cards, opponent's cards).
// Plays quick heuristic games (shed the most cards, lowest rank first; pass 10% of
// the time when able) and, at every decision with 4..8 cards left in both hands
// together, expands the whole tree from the mover's view to the end of the hand:
// every legal move of ours, every move the opponent could hold (no probability
// cutoff). Only opponent positions with more than one option need a net call (for
// the reply chances); our positions, finished hands and forced passes need none.
// "calls>=2" leaves out opponent positions with one card, which the opp1 table covers.

#include "az_search/az_search.h"
#include "game.h"
#include "move.h"
#include "util.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <vector>

using namespace az_search;

static void normalize(SearchState &s) {
  for (;;) {
    if (s.last_move == kPASS) return;
    if (hand_size(s.our_hand) == 0 || s.opp_size == 0) return;
    const Move last(s.last_move);
    std::vector<int> mv = s.side == kUs
        ? compute_legal_moves(s.our_hand, last)
        : compute_possible_moves(s.our_hand, s.discard, s.opp_size, last, false);
    if (std::any_of(mv.begin(), mv.end(), [](int m) { return m != kPASS; })) return;
    s.side = 1 - s.side;
    s.last_move = kPASS;
  }
}

struct Count {
  long nodes = 0, calls = 0, calls2 = 0;
  long pcalls = 0, pcalls2 = 0;  // after pruning certain subtrees (see solve)
  bool capped = false;
};

// Certain results, from the cards alone: a CPU position whose every option ends the
// same way, or one of ours with a certain win (we play it) or only certain losses,
// needs no net call; the reply chances cannot change its value.
enum Status { WIN, LOSS, MIXED };
struct Solved { Status st; long calls, calls2; };

static Solved solve(const SearchState &s, Count &c, long cap) {
  if (c.nodes >= cap) { c.capped = true; return {MIXED, 0, 0}; }
  ++c.nodes;
  if (hand_size(s.our_hand) == 0) return {WIN, 0, 0};
  if (s.opp_size == 0) return {LOSS, 0, 0};
  const Move last(s.last_move);
  std::vector<int> mv = s.side == kUs
      ? compute_legal_moves(s.our_hand, last)
      : compute_possible_moves(s.our_hand, s.discard, s.opp_size, last, false);
  bool any_win = false, all_win = true, all_loss = true;
  long calls = 0, calls2 = 0;
  for (int m : mv) {
    SearchState n = az_transition(s, m);
    normalize(n);
    const Solved r = solve(n, c, cap);
    if (c.capped) return {MIXED, 0, 0};
    any_win |= r.st == WIN;
    all_win &= r.st == WIN;
    all_loss &= r.st == LOSS;
    if (r.st == MIXED) { calls += r.calls; calls2 += r.calls2; }
  }
  if (s.side == kUs) {
    if (any_win) return {WIN, 0, 0};
    if (all_loss) return {LOSS, 0, 0};
    return {MIXED, calls, calls2};
  }
  if (all_win) return {WIN, 0, 0};
  if (all_loss) return {LOSS, 0, 0};
  return {MIXED, calls + 1, calls2 + (s.opp_size >= 2 ? 1 : 0)};
}

static void walk(const SearchState &s, Count &c, long cap) {
  if (c.nodes >= cap) { c.capped = true; return; }
  ++c.nodes;
  if (hand_size(s.our_hand) == 0 || s.opp_size == 0) return;
  const Move last(s.last_move);
  std::vector<int> mv = s.side == kUs
      ? compute_legal_moves(s.our_hand, last)
      : compute_possible_moves(s.our_hand, s.discard, s.opp_size, last, false);
  if (s.side != kUs && mv.size() > 1) {
    ++c.calls;
    if (s.opp_size >= 2) ++c.calls2;
  }
  for (int m : mv) {
    SearchState n = az_transition(s, m);
    normalize(n);
    walk(n, c, cap);
    if (c.capped) return;
  }
}

static int heuristic(const Game &g, std::mt19937 &rng) {
  std::vector<int> legal = g.get_legal_moves();
  int best = -1, best_cards = -1, best_rank = 99;
  for (int m : legal) {
    if (m == kPASS) continue;
    const int cards = MOVE_TO_CARDS[m][13], rank = Move(m).rank;
    if (cards > best_cards || (cards == best_cards && rank < best_rank)) {
      best = m; best_cards = cards; best_rank = rank;
    }
  }
  const bool can_pass = std::find(legal.begin(), legal.end(), kPASS) != legal.end();
  if (best < 0 || (can_pass && std::uniform_real_distribution<>(0, 1)(rng) < 0.1)) return kPASS;
  return best;
}

int main(int argc, char **argv) {
  const int games = argc > 1 ? std::atoi(argv[1]) : 2000;
  const unsigned seed = argc > 2 ? (unsigned)std::atoi(argv[2]) : 1;
  const long cap = argc > 3 ? std::atol(argv[3]) : 2000000;
  const int max_total = argc > 4 ? std::atoi(argv[4]) : 8;
  std::mt19937 rng(seed);
  std::map<int, std::vector<Count>> by_total;
  for (int gi = 0; gi < games; ++gi) {
    Game g;
    g.shuffle_deal(rng);
    std::map<int, bool> seen;  // one sample per total per game
    while (!g.is_over()) {
      const int me = g.current_player();
      const int total = g.get_player_hand_size(0) + g.get_player_hand_size(1);
      const int key = g.get_player_hand_size(me) * 100 + g.get_player_hand_size(1 - me);
      if (total >= 4 && total <= max_total && !seen[key]) {
        seen[key] = true;
        SearchState s;
        s.our_hand = g.player_hand(me);
        s.opp_size = (std::int8_t)g.get_player_hand_size(1 - me);
        s.discard = g.discard_pile();
        s.last_move = (std::int16_t)encodeMove(g.last_move());
        s.side = kUs;
        Count c;
        walk(s, c, cap);
        if (!c.capped) {
          Count d;
          const Solved r = solve(s, d, cap);
          c.pcalls = r.calls;
          c.pcalls2 = r.calls2;
        }
        by_total[key].push_back(c);
      }
      g.apply_move(heuristic(g, rng));
    }
  }
  std::printf("us v opp n   calls: median   p90     max   | calls>=2: median  p90     max  "
              "| pruned: median   p90     max   | pruned>=2: median  p90     max  | capped\n");
  for (auto &[t, v] : by_total) {
    auto q = [&](auto key, double p) {
      std::vector<long> x;
      for (auto &c : v) x.push_back(key(c));
      std::sort(x.begin(), x.end());
      return x[std::min(x.size() - 1, (std::size_t)(p * x.size()))];
    };
    auto calls = [](const Count &c) { return c.calls; };
    auto calls2 = [](const Count &c) { return c.calls2; };
    auto pc = [](const Count &c) { return c.capped ? 1L << 40 : c.pcalls; };
    auto pc2 = [](const Count &c) { return c.capped ? 1L << 40 : c.pcalls2; };
    int capped = 0;
    for (auto &c : v) capped += c.capped;
    std::printf("%2d v %2d %4zu   %7ld %7ld %7ld   |  %7ld %7ld %7ld  |  %7ld %7ld %7ld  |  %7ld %7ld %7ld  | %d\n",
                t / 100, t % 100, v.size(), q(calls, 0.5), q(calls, 0.9), q(calls, 1.0),
                q(calls2, 0.5), q(calls2, 0.9), q(calls2, 1.0),
                q(pc, 0.5), q(pc, 0.9), q(pc, 1.0), q(pc2, 0.5), q(pc2, 0.9), q(pc2, 1.0), capped);
  }
}
