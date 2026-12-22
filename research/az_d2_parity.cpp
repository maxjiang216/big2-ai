// Parity dump for the depth-2 search (C++ side of the web/mcts.js parity check).
//
//   make az_d2_parity && ./bin/az_d2_parity [positions=500] [seed=1] [sims=200] [trace=-1] [ucb_c=0]
//       [frontier=0] [fr_sd=1] [stop_k=0] [series=table.csv] > d2.jsonl
//   node web/test_d2_parity.mjs "$PWD/web" d2.jsonl
//
// Random positions (leads and answers to a single), searched with depth2 + blocks +
// broad, training off, against a made-up but fixed net (HashEval, as in
// test/test_az_search.cpp) that the JS test reproduces bit for bit. One JSON line
// per position: the state, the chosen move, root value, looks, and per root move its
// value, visits and whether it is terminal.

#include "az_search/az_search.h"
#include "az_search/evaluator.h"
#include "move.h"
#include "series.h"
#include "util.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace az_search;

namespace {

struct HashEval : Evaluator {
  static float unit(std::size_t h) {
    h ^= h >> 31; h *= 0x9E3779B97F4A7C15ull; h ^= h >> 29;
    return (float)(h % 100003) / 100003.0f;
  }
  static std::size_t line(const EvalFeatures &f) {
    std::size_t h = (std::size_t)f.opp_size * 31 + (std::size_t)f.our_size;
    for (int t : f.path_tokens) h = h * 1000003u + (std::size_t)t + 7;
    return h;
  }
  NetEval eval(const EvalFeatures &f) override {
    NetEval e;
    const std::size_t h = line(f);
    e.value = unit(h);
    for (int i = 0; i < AZ_OPP_HEAD_DIM; ++i) e.qa[i] = unit(h + 1);
    for (int i = 0; i < AZ_OPP_HEAD_DIM; ++i) e.behavior[i] = 4.0f * unit(h + 100 + (std::size_t)i);
    for (int i = 0; i < AZ_PLAYER_HEAD_DIM; ++i) e.policy[i] = 3.0f * unit(h + 1000 + (std::size_t)i);
    return e;
  }
};

SearchState random_position(std::mt19937 &rng) {
  std::vector<int> deck;
  for (int r = 0; r < 13; ++r)
    for (int c = 0; c < max_cards_in_deck_for_rank(r); ++c) deck.push_back(r);
  std::shuffle(deck.begin(), deck.end(), rng);
  SearchState s{};
  const int ours = 3 + (int)(rng() % 10), gone = (int)(rng() % 24);
  for (int i = 0; i < ours; ++i) ++s.our_hand[deck[i]];
  for (int i = 0; i < gone; ++i) ++s.discard[deck[ours + i]];
  s.opp_size = 2 + (int)(rng() % 9);
  s.side = kUs;
  s.last_move = kPASS;
  if (rng() % 2) {
    int r = (int)(rng() % 8);
    for (int i = 0; i < 13 && s.discard[r] == 0; ++i) r = (r + 1) % 13;
    if (s.discard[r] > 0) s.last_move = kSINGLE_START + r;
  }
  return s;
}

void print_counts(const char *key, const RankCounts &c) {
  std::printf("\"%s\":[", key);
  for (int r = 0; r < 13; ++r) std::printf("%s%d", r ? "," : "", c[r]);
  std::printf("]");
}

}  // namespace

int main(int argc, char **argv) {
  const int positions = argc > 1 ? std::atoi(argv[1]) : 500;
  const unsigned seed = argc > 2 ? (unsigned)std::atoi(argv[2]) : 1;
  const int sims = argc > 3 ? std::atoi(argv[3]) : 200;
  const int trace = argc > 4 ? std::atoi(argv[4]) : -1;  // print one position's looks to stderr
  const float ucb = argc > 5 ? (float)std::atof(argv[5]) : 0.0f;  // SearchConfig::ucb_c
  SeriesTable table;  // with one: random scores, searched as a series net does
  if (argc > 9 && !load_series_table(argv[9], table)) { std::fprintf(stderr, "no table %s\n", argv[9]); return 1; }
  std::mt19937 rng(seed);
  for (int done = 0; done < positions;) {
    SearchState root = random_position(rng);
    if (table.loaded) {
      root.my_pts = (std::int8_t)(rng() % kSeriesTarget);
      root.opp_pts = (std::int8_t)(rng() % kSeriesTarget);
      if (rng() % 4 == 0) root.opp_size = 1;
    }
    if (compute_legal_moves(root.our_hand, Move(root.last_move)).size() < 2 ||
        az_definitive_move(root, true, table.loaded)) continue;
    ++done;
    HashEval ev;
    SearchConfig cfg{1.5f, sims, 0, false};
    cfg.depth2 = cfg.blocks = cfg.broad = true;
    cfg.ucb_c = ucb;
    if (argc > 6) cfg.frontier = std::atoi(argv[6]);
    if (argc > 7) cfg.fr_sd = (float)std::atof(argv[7]);
    if (argc > 8) cfg.stop_k = (float)std::atof(argv[8]);
    if (table.loaded) cfg.series = &table;
    Search s(root, {}, cfg);
    // run() without its finalize(&ev): the web has no NN-valued forced extension.
    for (int n = 0; s.wants_more(n);) {
      const auto asked = s.select_looks();
      n += std::max(1, (int)asked.size());
      if (trace == done - 1) {
        std::fprintf(stderr, "B%d", (int)asked.size());
        for (const EvalFeatures &f : asked) {
          std::fprintf(stderr, " ");
          for (int t : f.path_tokens) std::fprintf(stderr, "%d.", t);
        }
        std::fprintf(stderr, "\n");
      }
      if (asked.empty()) continue;
      std::vector<NetEval> answers;
      for (const EvalFeatures &f : asked) answers.push_back(ev.eval(f));
      s.apply_looks(answers);
    }
    s.finalize(nullptr);
    std::printf("{");
    print_counts("hand", root.our_hand);
    std::printf(",");
    print_counts("discard", root.discard);
    std::printf(",\"my\":%d,\"their\":%d", root.my_pts, root.opp_pts);
    std::printf(",\"opp\":%d,\"last\":%d,\"best\":%d,\"value\":%.7f,\"looks\":%d,\"phase1\":%d,\"edges\":[",
                root.opp_size, root.last_move, s.best_move(), s.root_value(), s.looks(), s.phase1_looks());
    bool first = true;
    for (const Edge &e : s.root_node()->edges) {
      const Node *c = e.child;
      std::printf("%s[%d,%.7f,%ld,%d]", first ? "" : ",", e.move_id, c ? c->value : -1.0f, c ? c->N : 0L,
                  c && c->terminal ? 1 : 0);
      first = false;
    }
    std::printf("]}\n");
  }
  return 0;
}
