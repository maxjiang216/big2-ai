// Did a speed change alter the search? Plays whole games between two persistent search trees,
// as self-play does, against a made-up net (a hash of the position), and prints one digest of
// every position asked, move, visit share and root value, plus the CPU time. Equal digests
// before and after a change mean identical search output. Torch-free, one thread.
//   make search_digest && bin/search_digest GAMES LOOKS [stop_k frontier fr_sd]
#include "az_search/az_search.h"
#include "game.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <memory>

using namespace az_search;

static std::uint64_t mix(std::uint64_t h, std::uint64_t x) {
  h ^= x + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
  h *= 0xBF58476D1CE4E5B9ull;
  return h ^ (h >> 31);
}

struct FakeNet {
  std::array<float, 4096> normal;
  FakeNet() {
    std::mt19937 rng(1);
    std::normal_distribution<float> d;
    for (float &x : normal) x = d(rng);
  }
  void eval(const EvalFeatures &f, NetEval &e) const {
    std::uint64_t h = f.owner_to_move;
    for (int r = 0; r < 13; ++r) h = mix(h, f.hand[r] * 64 + f.opp_max[r] * 8 + f.trick[r]);
    h = mix(h, f.opp_size);
    auto next = [&] { return normal[(h = h * 6364136223846793005ull + 1442695040888963407ull) >> 52]; };
    auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    const float base = 0.25f * (float)(f.opp_size - f.our_size);
    e.value = sig(base + 0.4f * next());
    for (float &x : e.policy) x = 1.5f * next();
    for (float &x : e.behavior) x = 2.0f * next();
    for (float &x : e.qa) x = sig(base + 0.6f * next());
  }
};

static double cpu() {
  timespec t;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(int argc, char **argv) {
  const auto num = [&](int i, double d) { return argc > i ? std::atof(argv[i]) : d; };
  const int games = (int)num(1, 20), looks = (int)num(2, 1600);
  const FakeNet net;
  std::uint64_t digest = 0;
  long asked = 0, decisions = 0;
  double in_search = 0.0;
  for (int g = 0; g < games; ++g) {
    std::mt19937 rng(1000 + g);
    Game game;
    game.shuffle_deal(rng);
    game.set_first_player(0);
    std::vector<int> history;
    std::unique_ptr<Search> tree[2];
    while (!game.is_over()) {
      const int us = game.current_player();
      SearchState st;
      st.our_hand = game.player_hand(us);
      st.opp_size = game.get_player_hand_size(1 - us);
      st.discard = game.discard_pile();
      st.last_move = encodeMove(game.last_move());
      st.side = kUs;
      const auto legal = compute_legal_moves(game.player_hand(us), game.last_move());
      int move = legal[0];
      if (legal.size() > 1) {
        double t = cpu();
        if (!tree[us]) {
          SearchConfig c;
          c.sims = looks;
          c.seed = (unsigned)(g * 2 + us);
          c.depth2 = c.blocks = c.broad = true;
          c.stop_k = (float)num(3, 0);
          c.frontier = (int)num(4, 0);
          c.fr_sd = (float)num(5, 1);
          tree[us] = std::make_unique<Search>(st, history, c);
        } else {
          tree[us]->advance_root(st, history);
        }
        Search &s = *tree[us];
        std::vector<NetEval> answers;
        for (int done = 0; s.wants_more(done);) {
          const auto feats = s.select_looks();
          in_search += cpu() - t;
          done += std::max<int>(1, (int)feats.size());
          asked += (long)feats.size();
          answers.resize(feats.size());
          for (std::size_t i = 0; i < feats.size(); ++i) {
            for (int m : feats[i].path_tokens) digest = mix(digest, m);
            digest = mix(digest, 1000 + feats[i].own_tokens);
            net.eval(feats[i], answers[i]);
          }
          t = cpu();
          if (!feats.empty()) s.apply_looks(answers);
        }
        s.finalize();
        const auto visits = s.root_visits();
        in_search += cpu() - t;
        for (auto [m, n] : visits) digest = mix(mix(digest, m), n);
        digest = mix(digest, (std::uint64_t)(s.root_value() * 1e7));
        move = s.best_move();
        // Leave the main line now and then, so that trees are thrown away as well as reused.
        if (!visits.empty() && rng() % 4 == 0) move = visits[rng() % visits.size()].first;
        ++decisions;
      }
      digest = mix(digest, move);
      game.apply_move(move);
      history.push_back(move);
    }
  }
  std::printf("digest %016llx  decisions %ld  looks %ld  search CPU %.2f s  %.2f us/look\n",
              (unsigned long long)digest, decisions, asked, in_search, in_search * 1e6 / asked);
}
