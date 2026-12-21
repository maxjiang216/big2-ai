// Checks EndgameTree (SearchConfig::endgame) against a plain recursion with no
// pruning and no opp1 solver, under a fake net (all behavior logits 0).
//
//   make endgame_check && ./bin/endgame_check [games=300] [seed=1] [rule=10]
//
// The plain recursion expands every position to the end of the hand. Opponent
// positions with 2+ cards use the masked softmax of zero logits (the same split as
// the tree); with 1 card, the belief rule of the tree (chances in proportion to the
// cards it could hold, capped by the singles it passed on).

#include "az_search/az_search.h"
#include "az_search/considered_moves.h"
#include "az_search/features.h"
#include "game.h"
#include "move.h"
#include "util.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace az_search;

static double plain(const SearchState &s, int xmax) {
  if (hand_size(s.our_hand) == 0) return 1.0;
  if (s.opp_size == 0) return 0.0;
  const Move last(s.last_move);
  std::vector<int> mv = s.side == kUs
      ? compute_legal_moves(s.our_hand, last)
      : compute_possible_moves(s.our_hand, s.discard, s.opp_size, last, false);
  std::vector<double> p(mv.size(), 1.0);
  if (s.side != kUs && s.opp_size >= 2) {
    std::array<int, AZ_OPP_HEAD_DIM> sharing{};
    for (int m : mv) ++sharing[az_opp_head_index(m)];
    for (std::size_t i = 0; i < mv.size(); ++i) p[i] = 1.0 / sharing[az_opp_head_index(mv[i])];
  } else if (s.side != kUs) {
    const auto om = opp_max_counts(s.our_hand, s.discard);
    std::array<double, 13> b{};
    double tot = 0.0;
    for (int r = 0; r < 13; ++r) { b[r] = r <= xmax ? std::max(0, om[r]) : 0; tot += b[r]; }
    if (tot == 0.0) for (int r = 0; r < 13; ++r) { b[r] = std::max(0, om[r]); tot += b[r]; }
    for (double &x : b) x /= tot;
    for (std::size_t i = 0; i < mv.size(); ++i) {
      if (mv[i] == kPASS) { p[i] = 0.0; for (int r = 0; r <= last.rank - 3 && r < 13; ++r) p[i] += b[r]; }
      else p[i] = b[Move(mv[i]).rank - 3];
    }
  }
  double sum = 0.0;
  for (double x : p) sum += x;
  double v = s.side == kUs ? -1.0 : 0.0;
  for (std::size_t i = 0; i < mv.size(); ++i) {
    SearchState n = az_transition(s, mv[i]);
    normalize_forced_pass(n);
    int nx = xmax;
    if (s.side != kUs && s.opp_size == 1 && mv[i] == kPASS && s.last_move != kPASS)
      nx = std::min(xmax, last.rank - 3);
    const double cv = plain(n, nx);
    if (s.side == kUs) v = std::max(v, cv);
    else v += (sum > 0 ? p[i] / sum : 1.0 / mv.size()) * cv;
  }
  return v;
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
  const int games = argc > 1 ? std::atoi(argv[1]) : 300;
  const unsigned seed = argc > 2 ? (unsigned)std::atoi(argv[2]) : 1;
  const int rule = argc > 3 ? std::atoi(argv[3]) : 10;
  std::mt19937 rng(seed);
  int checked = 0, bad = 0, skipped = 0, move_bad = 0;
  double worst = 0.0;
  for (int gi = 0; gi < games; ++gi) {
    Game g;
    g.shuffle_deal(rng);
    while (!g.is_over()) {
      const int me = g.current_player();
      const int ours = g.get_player_hand_size(me), opp = g.get_player_hand_size(1 - me);
      if (ours + 2 * opp <= rule) {
        SearchState s;
        s.our_hand = g.player_hand(me);
        s.opp_size = (std::int8_t)opp;
        s.discard = g.discard_pile();
        s.last_move = (std::int16_t)encodeMove(g.last_move());
        s.side = kUs;
        normalize_forced_pass(s);
        if (s.side == kUs && hand_size(s.our_hand) > 0) {
          EndgameTree t;
          if (!t.build(s, 2000000, 1 << 30)) { ++skipped; }
          else {
            t.apply(std::vector<NetEval>(t.requests().size()));
            const double want = plain(s, 12);
            const double got = t.value();
            // The chosen move must be worth the best value too.
            SearchState n = az_transition(s, t.best_move());
            normalize_forced_pass(n);
            const double mv = plain(n, 12);
            ++checked;
            const double d = std::fabs(want - got);
            worst = std::max(worst, d);
            if (d > 1e-4) {
              if (bad < 5) std::printf("value mismatch: tree %.5f plain %.5f (ours %d opp %d)\n", got, want, ours, opp);
              ++bad;
            }
            if (std::fabs(mv - want) > 1e-4) {
              if (move_bad < 5) std::printf("move %d worth %.5f, best %.5f (ours %d opp %d)\n", t.best_move(), mv, want, ours, opp);
              ++move_bad;
            }
          }
        }
      }
      g.apply_move(heuristic(g, rng));
    }
  }
  std::printf("checked %d positions (skipped %d over caps): %d value mismatches, %d bad moves, worst %.2e\n",
              checked, skipped, bad, move_bad, worst);
  return bad || move_bad ? 1 : 0;
}
