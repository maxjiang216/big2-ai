// eval_az_match: paired-deal evaluation for az_search, BATCHED.
//
// Player A is always the seq (history-transformer) az_search net (--model-a).
// Player B is one of:
//   * another seq net          (--model-b PATH)
//   * the LEGACY two-net champion (--legacy-player-b PATH --legacy-opp-b PATH)
//     — the pre-memory nets driven through the same new search core, so old
//     vs new is a clean paired comparison
//   * a classic registry policy (--classic NAME [--classic-param P])
//
// Batching: all 2*deals games run concurrently in a single-threaded pool. Each
// round, every slot is pumped until it needs an NN leaf eval (az search) or
// makes a non-NN move (forced move / CPU-opponent move); pending evals are then
// flushed as batched forward passes and distributed. Every applied move is
// appended to the slot's history (the seq net's token prefix); each az decision
// refreshes that slot's KV prefix in its evaluator before its leaf evals.
//
// For each deal we play two games from the same shuffle with seats swapped, so
// card luck cancels. Reports A's overall win rate + Wilson CI, and the PRIMARY
// metric: A's vs B's sweep rate (winning both games of a deal).
//
//   make eval_az_match
//   ./bin/eval_az_match --model-a models/az_seq.pt \
//       --classic greedy --deals 1000 --sims 100 --device cuda

#include <algorithm>
#include "az_pi/pi_nn_eval.h"
#include "az_pimc/det_value.h"  // determinization-in-tree leaf-value override
#include "az_search/az_search.h"
#include "az_search/legacy_nn_eval.h"
#include "az_search/nn_eval.h"
#include "az_search/prof.h"
#include "eval_helpers.h"  // wilson_ci, format_elapsed
#include "game.h"
#include "move.h"
#include "player.h"
#include "player_factory_registry.h"
#include "series.h"
#include "util.h"

#include <torch/cuda.h>

#include <chrono>
#include <cstdio>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace az_search;

static const char *arg(int argc, char **argv, const char *key, const char *def) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], key) == 0) return argv[i + 1];
  return def;
}

static bool has_flag(int argc, char **argv, const char *key) {
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], key) == 0) return true;
  return false;
}

// `pts`: series points by seat; null for a side that plays every hand just to win it.
static SearchState mover_state(const Game &game, int mover, const int *pts) {
  SearchState s;
  s.our_hand = game.player_hand(mover);
  s.opp_size = game.get_player_hand_size(1 - mover);
  s.discard = game.discard_pile();
  s.last_move = encodeMove(game.last_move());
  s.side = kUs;
  if (pts) { s.my_pts = pts[mover]; s.opp_pts = pts[1 - mover]; }
  return s;
}

// Evaluator view binding a pooled NNEvaluator to one slot (used by finalize's
// forced extension, which evals synchronously against that slot's prefix).
struct SlotEval : Evaluator {
  NNEvaluator &nn;
  int slot;
  SlotEval(NNEvaluator &n, int s) : nn(n), slot(s) {}
  NetEval eval(const EvalFeatures &f) override {
    return nn.eval_batch({slot}, {f})[0];
  }
};

// Like SlotEval but overrides the leaf value with the determinized PI value
// (Design 1). Used on seat A's synchronous forced-extension evals when --det-pi.
struct DetSlotEval : Evaluator {
  NNEvaluator &nn;
  int slot;
  az_pi::PiEvaluator &pi;
  int det_n;
  std::mt19937 &rng;
  DetSlotEval(NNEvaluator &n, int s, az_pi::PiEvaluator &p, int dn,
              std::mt19937 &r)
      : nn(n), slot(s), pi(p), det_n(dn), rng(r) {}
  NetEval eval(const EvalFeatures &f) override {
    NetEval e = nn.eval_batch({slot}, {f})[0];
    e.value = az_pimc::determinized_values({f}, pi, det_n, rng)[0];
    return e;
  }
};

// One concurrent game. A occupies seat `seat_a`; the other seat is B (an az tree
// if B is az, else a CPU Player). Each az seat re-roots its tree from the true
// game state + move history per decision; the CPU seat is driven via the
// Player interface.
struct ESlot {
  int gidx = -1;  // 0..2*deals-1 ; deal = gidx/2, swap = gidx%2, seat_a = swap
  Game game;
  std::mt19937 rng;
  int seat_a = 0;
  std::unique_ptr<Search> tree[2];      // az search per az-controlled seat
  std::unique_ptr<Player> cpu;          // CPU opponent (B), null if B is az
  std::vector<int> history;             // every applied move (token prefix)
  bool prefix_dirty_a = true;           // history changed since last A encode
  bool prefix_dirty_b = true;           // ... last B encode (seq B only)
  int mover = 0;
  int sims_done = 0;
  bool active = false;
  bool searching = false;
  bool waiting = false;   // has an outstanding leaf eval
  int pending_seat = 0;
  bool result_ready = false;
  std::vector<NetEval> neval;           // answers, in the order asked
  bool ending = false;                  // sims done, waiting for the forced-line evals
  std::vector<EvalFeatures> forced;     // ... what was asked
  std::vector<EvalFeatures> ask;        // rows for the next flush (net of pending_seat)
  bool done = false;
  int winner = -1;
  int pts[2] = {0, 0};                  // --series-v: points by seat, hand number
  int hand_no = 0;
};

static az_prof::Counter c_total("TOTAL games loop"), c_advance("cpu: advance slots (all)"),
    c_final("finalize incl. its evals"), c_defin("cpu: az_definitive_move");

// Search effort per side, A then B. Atomic: several search threads add to it.
struct LookStats {
  std::atomic<long> decisions{0}, looks{0}, phase1{0}, over{0}, most{0};
};
static LookStats look_stats[2];

int main(int argc, char **argv) {
  az_prof::start();
  const std::string model_a = arg(argc, argv, "--model-a", "models/az_seq.pt");
  const std::string model_b = arg(argc, argv, "--model-b", "");
  const std::string legacy_player_b = arg(argc, argv, "--legacy-player-b", "");
  const std::string legacy_opp_b = arg(argc, argv, "--legacy-opp-b", "");
  const std::string classic = arg(argc, argv, "--classic", "");
  const double classic_param = std::atof(arg(argc, argv, "--classic-param", "0"));
  int deals = std::atoi(arg(argc, argv, "--deals", "200"));
  const int sims = std::atoi(arg(argc, argv, "--sims", "100"));
  // B's az search budget (cross-play of different-sims models); defaults to A's.
  const int sims_b = std::atoi(arg(argc, argv, "--sims-b", std::to_string(sims).c_str()));
  // Full depth-2 search (SearchConfig::depth2) for either side.
  const bool depth2_a = std::atoi(arg(argc, argv, "--depth2-a", "0"));
  const bool depth2_b = std::atoi(arg(argc, argv, "--depth2-b", "0"));
  const float skip_a = (float)std::atof(arg(argc, argv, "--skip-replies-a", "0.01"));
  const float skip_b = (float)std::atof(arg(argc, argv, "--skip-replies-b", "0.01"));
  // Replies to a move in one net row (SearchConfig::blocks).
  const bool blocks_a = std::atoi(arg(argc, argv, "--blocks-a", "0"));
  const bool blocks_b = std::atoi(arg(argc, argv, "--blocks-b", "0"));
  // Breadth in the second phase (SearchConfig::broad), which needs --blocks-a/-b 1.
  const bool broad_a = std::atoi(arg(argc, argv, "--broad-a", "0"));
  const bool broad_b = std::atoi(arg(argc, argv, "--broad-b", "0"));
  const std::string skip_moves = std::to_string(SearchConfig{}.skip_moves);
  const float skip_moves_a = (float)std::atof(arg(argc, argv, "--skip-moves-a", skip_moves.c_str()));
  const float skip_moves_b = (float)std::atof(arg(argc, argv, "--skip-moves-b", skip_moves.c_str()));
  // Second phase by line probability (SearchConfig::line_cut); --sims is then a cap.
  auto num = [&](const char *key, float def) {
    return (float)std::atof(arg(argc, argv, key, std::to_string(def).c_str()));
  };
  const float line_cut_a = num("--line-cut-a", 0.0f), line_cut_b = num("--line-cut-b", 0.0f);
  const float move_cut_a = num("--move-cut-a", SearchConfig{}.move_cut);
  const float move_cut_b = num("--move-cut-b", SearchConfig{}.move_cut);
  const float tie_a = num("--tie-margin-a", 0.0f), tie_b = num("--tie-margin-b", 0.0f);
  const float ucb_a = num("--ucb-a", 0.0f), ucb_b = num("--ucb-b", 0.0f);
  const float flip_a = num("--flip-a", 0.0f), flip_b = num("--flip-b", 0.0f);
  const int frontier_a = (int)num("--frontier-a", 0.0f), frontier_b = (int)num("--frontier-b", 0.0f);
  const float mid_err_a = num("--mid-err-a", 1.0f), mid_err_b = num("--mid-err-b", 1.0f);
  const float fr_sd_a = num("--fr-sd-a", 1.0f), fr_sd_b = num("--fr-sd-b", 1.0f);
  const float stop_k_a = num("--stop-k-a", 0.0f), stop_k_b = num("--stop-k-b", 0.0f);
  const int endgame_a = (int)num("--endgame-a", 0.0f), endgame_b = (int)num("--endgame-b", 0.0f);
  const bool endgame_opp1 = num("--endgame-opp1", 1.0f) != 0.0f;
  const int endgame_calls = (int)num("--endgame-calls", (float)SearchConfig{}.endgame_calls);
  const int flip_group_a = (int)num("--flip-group-a", 0.0f), flip_group_b = (int)num("--flip-group-b", 0.0f);
  const float gap_a = num("--gap-a", SearchConfig{}.contender_gap);
  const float gap_b = num("--gap-b", SearchConfig{}.contender_gap);
  const int block_min = std::atoi(arg(argc, argv, "--block-min", "1"));
  const int slots_n = std::atoi(arg(argc, argv, "--slots", "512"));
  const unsigned base_seed = (unsigned)std::strtoul(arg(argc, argv, "--seed", "42"), nullptr, 10);
  std::string device_str = arg(argc, argv, "--device", "cuda");
  const bool use_kv_cache = !has_flag(argc, argv, "--no-kv-cache");
  // Determinization-in-tree (Design 1): override seat A's leaf VALUE with the
  // determinized PI value (uniform belief). --det-pi PATH enables it.
  const std::string det_pi = arg(argc, argv, "--det-pi", "");
  const int det_n = std::atoi(arg(argc, argv, "--det-n", "16"));
  // --det-belief PATH: AR-belief sampling (scripted Big2NetII.sample_opp) instead
  // of uniform; --det-gamma uniform-floor mix.
  const std::string det_belief = arg(argc, argv, "--det-belief", "");
  const float det_gamma = (float)std::atof(arg(argc, argv, "--det-gamma", "0.1"));

  const bool b_is_seq = classic.empty() && !model_b.empty();
  const bool b_is_legacy =
      classic.empty() && !legacy_player_b.empty() && !legacy_opp_b.empty();
  const bool b_is_az = b_is_seq || b_is_legacy;
  // --batch-small 0: the old way, one GPU call per history refresh and forced-line eval.
  const bool batch_small =
      std::atoi(arg(argc, argv, "--batch-small", "1")) && b_is_seq && det_pi.empty();
  // Search threads. Only seq nets on both sides: the other players share state.
  const int threads =
      batch_small ? std::max(1, std::atoi(arg(argc, argv, "--threads", "8"))) : 1;
  if (classic.empty() && !b_is_az) {
    std::fprintf(stderr,
                 "need --classic NAME, --model-b, or --legacy-player-b/--legacy-opp-b\n");
    return 2;
  }
  // Speed settings (nn_eval.h). --trim 0 --fp16 0 --split 0 is the old behaviour.
  NNOptions::get().trim = std::atoi(arg(argc, argv, "--trim", "1"));
  NNOptions::get().fp16 = std::atoi(arg(argc, argv, "--fp16", "0"));
  NNOptions::get().fuser = std::atoi(arg(argc, argv, "--fuser", "1"));
  NNOptions::get().block_len = std::atoi(arg(argc, argv, "--block-len", "16"));
  NNOptions::get().block_at = std::atoi(arg(argc, argv, "--block-at", "512"));
  NNOptions::get().split_at = std::atoi(arg(argc, argv, "--split", "0"));
  torch::Device device = torch::kCPU;
  if (device_str == "cuda" || (device_str == "auto" && torch::cuda::is_available()))
    device = torch::kCUDA;

  // --positions FILE: counterfactual playouts. One position per line:
  //   first h0[13] h1[13] n hist[n] moveA moveB
  // (h0/h1 = the DEALT hands, rank counts). Game 2i replays hist then plays moveA,
  // game 2i+1 plays moveB; the rest is played out by both nets. "A" = the seat that
  // plays moveA/moveB, so --dump's "A won" is that seat's result. Needs --model-b.
  struct Pos { int first; std::array<int, 13> h[2]; std::vector<int> hist; int arm[2]; };
  std::vector<Pos> positions;
  if (const std::string pf = arg(argc, argv, "--positions", ""); !pf.empty()) {
    std::FILE *f = std::fopen(pf.c_str(), "r");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", pf.c_str()); return 2; }
    Pos p; int n;
    while (std::fscanf(f, "%d", &p.first) == 1) {
      for (int k = 0; k < 2; ++k) for (int r = 0; r < 13; ++r) std::fscanf(f, "%d", &p.h[k][r]);
      std::fscanf(f, "%d", &n); p.hist.assign(n, 0);
      for (int &m : p.hist) std::fscanf(f, "%d", &m);
      std::fscanf(f, "%d %d", &p.arm[0], &p.arm[1]);
      positions.push_back(p);
    }
    std::fclose(f);
    if (!b_is_seq) { std::fprintf(stderr, "--positions needs --model-b\n"); return 2; }
    std::printf("positions: %zu from %s\n", positions.size(), pf.c_str());
    deals = (int)positions.size();
  }
  // --series-v TABLE: every "game" is a whole series to 50 points (0-0 opener by the lowest
  // spade, then the last winner), both series of a pair on the same decks. --hand-a 1 /
  // --hand-b 1: that side plays each hand only to win it, as a single game.
  SeriesTable table;
  const std::string series_v = arg(argc, argv, "--series-v", "");
  const bool series = !series_v.empty();
  if (series && (!load_series_table(series_v, table) || !positions.empty() || !b_is_seq)) {
    std::fprintf(stderr, "--series-v: cannot load %s, or not with --model-b alone\n", series_v.c_str());
    return 2;
  }
  const bool hand_only[2] = {!series || std::atoi(arg(argc, argv, "--hand-a", "0")) != 0,
                             !series || std::atoi(arg(argc, argv, "--hand-b", "0")) != 0};
  struct HandStats { std::atomic<long> n{0}, a_won{0}, a_cards{0}, b_cards{0}, big_a{0}, big_b{0}; } hands;
  const int total = positions.empty() ? 2 * deals : 2 * (int)positions.size();
  const int pool = std::min(slots_n, total);

  NNEvaluator nnA(model_a, device, /*max_slots=*/pool, use_kv_cache);
  std::unique_ptr<az_pi::PiNNEvaluator> det_eval;
  std::unique_ptr<torch::jit::Module> det_belief_net;
  std::mt19937 det_rng(base_seed ^ 0xD37u);
  if (!det_pi.empty()) {
    det_eval = std::make_unique<az_pi::PiNNEvaluator>(det_pi, device,
                                                      /*pts_inputs=*/false);
    if (!det_belief.empty()) {
      det_belief_net =
          std::make_unique<torch::jit::Module>(torch::jit::load(det_belief, device));
      det_belief_net->eval();
    }
    std::printf("[det] seat A leaf value = determinized PI (%s, N=%d, belief=%s)\n",
                det_pi.c_str(), det_n,
                det_belief.empty() ? "uniform" : det_belief.c_str());
  }
  std::unique_ptr<NNEvaluator> nnB;
  std::unique_ptr<LegacyNNEvaluator> legB;
  std::shared_ptr<PlayerFactory> factory_b;
  std::string b_label;
  if (b_is_seq) {
    nnB = std::make_unique<NNEvaluator>(model_b, device, pool, use_kv_cache);
    b_label = "az:" + model_b;
  } else if (b_is_legacy) {
    legB = std::make_unique<LegacyNNEvaluator>(legacy_player_b, legacy_opp_b, device);
    b_label = "az-legacy:" + legacy_player_b;
  } else {
    factory_b = make_player_factory(classic, classic_param, base_seed + 1);
    if (!factory_b) return 1;
    b_label = "classic:" + classic;
  }

  std::printf("eval_az_match (batched): A=az:%s  vs  B=%s  (%d deals x2, sims=%d, slots=%d, %s)\n",
              model_a.c_str(), b_label.c_str(), deals, sims, pool,
              device == torch::kCUDA ? "cuda" : "cpu");

  std::vector<char> a_won(total, 0);  // result per game index
  std::vector<ESlot> slots(pool);
  std::vector<std::vector<int>> played(total);  // moves per game, for --dump
  int next_game = 0;

  // The next hand of a series: s.pts and the opener stand.
  auto deal_hand = [&](ESlot &s, int opener) {
    s.rng.seed((base_seed * 0x9E3779B9u + (unsigned)(s.gidx / 2)) ^ (0x85EBCA6Bu * (unsigned)(s.hand_no + 1)));
    s.game = Game();
    s.game.shuffle_deal(s.rng);
    if (opener < 0) opener = sample_first_player_3s(s.game.player_hand(0), s.game.player_hand(1), s.rng);
    s.game.set_first_player(opener);
    s.tree[0].reset(); s.tree[1].reset();
    s.history.clear();
    s.prefix_dirty_a = s.prefix_dirty_b = true;
    s.sims_done = 0;
    s.searching = s.waiting = s.ending = false;
  };

  auto start_game = [&](ESlot &s) -> bool {
    if (next_game >= total) return false;
    s.gidx = next_game++;
    const int deal = s.gidx / 2, swap = s.gidx % 2;
    s.seat_a = swap;  // A plays seat 0 in swap 0, seat 1 in swap 1
    // Same shuffle for both swaps -> paired. The seed is spread out first: with
    // base_seed + deal, nearby --seed values replayed almost the same deals.
    s.rng.seed(base_seed * 0x9E3779B9u + (unsigned)deal);
    s.game = Game();
    if (positions.empty()) s.game.shuffle_deal(s.rng);
    s.tree[0].reset(); s.tree[1].reset();
    s.cpu.reset();
    if (!b_is_az) {
      s.cpu = factory_b->create_player();
      s.cpu->accept_deal(s.game, 1 - s.seat_a);
    }
    s.history.clear();
    if (!positions.empty()) {
      const Pos &p = positions[deal];
      s.game = Game(p.h[0], p.h[1], std::array<int, 13>{}, Move(Move::Combination::kPass), p.first);
      for (int m : p.hist) { s.game.apply_move(m); s.history.push_back(m); }
      s.seat_a = s.game.current_player();
      const int m = p.arm[swap];
      const auto legal = s.game.get_legal_moves();
      if (std::find(legal.begin(), legal.end(), m) == legal.end()) {
        std::fprintf(stderr, "position %d: move %d not legal\n", deal, m);
        std::exit(3);
      }
      s.game.apply_move(m); s.history.push_back(m);
    }
    s.prefix_dirty_a = s.prefix_dirty_b = true;
    s.mover = 0; s.sims_done = 0;
    s.active = true; s.searching = false; s.waiting = false; s.done = false;
    if (series) { s.pts[0] = s.pts[1] = s.hand_no = 0; deal_hand(s, -1); }
    return true;
  };

  auto seat_is_az = [&](const ESlot &s, int seat) {
    return seat == s.seat_a || b_is_az;  // A always az; B az iff b_is_az
  };

  // Per-flush eval queues. A and seq-B rows carry the ESlot index as the KV
  // slot id; legacy-B rows are slot-free.
  struct Flush {
    std::vector<EvalFeatures> aF; std::vector<int> aS;
    std::vector<EvalFeatures> bF; std::vector<int> bS;
    std::vector<EvalFeatures> lF; std::vector<int> lS;
    bool empty() const { return aF.empty() && bF.empty() && lF.empty(); }
  };

  // Apply a real move everywhere it must land: game, history, CPU mirror.
  auto commit_move = [&](ESlot &s, int m, bool from_cpu) {
    s.game.apply_move(m);
    s.history.push_back(m);
    s.prefix_dirty_a = s.prefix_dirty_b = true;
    if (s.cpu && !from_cpu) s.cpu->accept_opponent_move(Move(m));
  };

  // Pump one slot until it yields (enqueued a leaf eval) or its work is done.
  auto advance = [&](ESlot &s, int idx, Flush &fl) -> void {
    for (;;) {
      if (!s.active) {
        if (threads > 1) return;  // refilled between parallel passes, in slot order
        if (!start_game(s)) return;
        continue;
      }
      if (s.waiting) {
        if (!s.result_ready) return;  // parked until the batch flush
        if (s.ending) {
          s.result_ready = false; s.waiting = false;
          s.tree[s.pending_seat]->finalize_with(s.forced, s.neval);
          commit_move(s, s.tree[s.pending_seat]->best_move(), /*from_cpu=*/false);
          s.searching = s.ending = false;
          continue;
        }
        s.tree[s.pending_seat]->apply_looks(s.neval);
        s.result_ready = false; s.waiting = false; s.sims_done += (int)s.neval.size();
        continue;
      }
      if (s.game.is_over()) {
        s.winner = s.game.get_winner();
        if (series) {
          const int left = s.game.get_player_hand_size(1 - s.winner);
          const bool a = s.winner == s.seat_a;
          ++hands.n; hands.a_won += a;
          (a ? hands.b_cards : hands.a_cards) += left;  // what the loser was left with
          (a ? hands.big_b : hands.big_a) += left >= 13;
          s.pts[s.winner] += points_for_cards(left);
          if (s.pts[s.winner] < kSeriesTarget) { ++s.hand_no; deal_hand(s, s.winner); continue; }
        }
        a_won[s.gidx] = (s.winner == s.seat_a) ? 1 : 0;
        played[s.gidx] = s.history;
        s.active = false;
        continue;  // start next game (or finish)
      }
      const int mover = s.game.current_player();
      if (!seat_is_az(s, mover)) {
        // CPU opponent: select_move() handles forced/tablebase moves AND updates
        // the player's own PartialGame, so it must drive every CPU-seat turn.
        Move mv = s.cpu->select_move();
        commit_move(s, encodeMove(mv), /*from_cpu=*/true);
        continue;
      }
      auto legal = s.game.get_legal_moves();
      if (legal.size() == 1) {  // az seat, forced move: skip the search
        commit_move(s, legal[0], /*from_cpu=*/false);
        continue;
      }
      // az decision at `mover`
      const bool useA = (mover == s.seat_a);
      const int seat_sims = useA ? sims : sims_b;
      if (!s.searching) {
        const SeriesTable *goal = hand_only[!useA] ? nullptr : &table;
        SearchState st = mover_state(s.game, mover, goal ? s.pts : nullptr);
        // Match the play path's root-skip: definitive (hand-emptying / opp-1
        // tablebase / forced-win) positions are played without search.
        az_prof::Timer t_def(c_defin);
        auto d = az_definitive_move(st, /*allow_forced_win=*/true, goal != nullptr);
        t_def.stop();
        if (d) {
          commit_move(s, *d, /*from_cpu=*/false);
          continue;
        }
        unsigned tseed = base_seed ^ (0x9E3779B9u * (unsigned)(s.gidx * 2 + mover)) ^ (0xC2B2AE35u * (unsigned)s.hand_no);
        if (!s.tree[mover])
          s.tree[mover] = std::make_unique<Search>(
              st, s.history, [&] {
                SearchConfig sc{1.5f, seat_sims, tseed, false};
                sc.series = goal;
                sc.depth2 = useA ? depth2_a : depth2_b;
                sc.skip_replies = useA ? skip_a : skip_b;
                sc.blocks = useA ? blocks_a : blocks_b;
                sc.block_min = block_min;
                sc.broad = useA ? broad_a : broad_b;
                sc.line_cut = useA ? line_cut_a : line_cut_b;
                sc.move_cut = useA ? move_cut_a : move_cut_b;
                sc.contender_gap = useA ? gap_a : gap_b;
                sc.skip_moves = useA ? skip_moves_a : skip_moves_b;
                sc.tie_margin = useA ? tie_a : tie_b;
                sc.ucb_c = useA ? ucb_a : ucb_b;
                sc.flip_spread = useA ? flip_a : flip_b;
                sc.frontier = useA ? frontier_a : frontier_b;
                sc.mid_err = useA ? mid_err_a : mid_err_b;
                sc.stop_k = useA ? stop_k_a : stop_k_b;
                sc.fr_sd = useA ? fr_sd_a : fr_sd_b;
                sc.flip_group = useA ? flip_group_a : flip_group_b;
                sc.endgame = useA ? endgame_a : endgame_b;
                sc.endgame_opp1 = endgame_opp1;
                sc.endgame_calls = endgame_calls;
                return sc;
              }());
        else
          s.tree[mover]->advance_root(st, s.history);
        s.mover = mover; s.sims_done = 0; s.searching = true;
        // Refresh the mover's KV prefix SYNCHRONOUSLY: finalize's forced
        // extension may eval against it before any batched flush happens
        // (zero-eval decisions on fully reused subtrees). Prefix encodes are
        // one per decision (cheap next to sims evals), so unbatched is fine.
        if (batch_small) {
          // refreshed at the flush, together with the other slots'
        } else if (useA) {
          if (s.prefix_dirty_a) {
            nnA.set_prefixes({idx}, {&s.history});
            s.prefix_dirty_a = false;
          }
        } else if (b_is_seq) {
          if (s.prefix_dirty_b) {
            nnB->set_prefixes({idx}, {&s.history});
            s.prefix_dirty_b = false;
          }
        }
      }
      bool pushed = false;
      while (s.tree[mover]->wants_more(s.sims_done)) {
        s.ask = s.tree[mover]->select_looks();
        if (s.ask.empty()) { ++s.sims_done; continue; }
        s.pending_seat = mover;
        s.waiting = true;
        s.neval.clear();
        if (!batch_small) {
          for (auto &f : s.ask) {
            if (useA) { fl.aF.push_back(std::move(f)); fl.aS.push_back(idx); }
            else if (b_is_seq) { fl.bF.push_back(std::move(f)); fl.bS.push_back(idx); }
            else { fl.lF.push_back(std::move(f)); fl.lS.push_back(idx); }
          }
          s.ask.clear();
        }
        pushed = true;
        break;
      }
      if (pushed) return;  // parked until the batch flush
      {
        LookStats &ls = look_stats[useA ? 0 : 1];
        const int p1 = s.tree[mover]->phase1_looks();
        ++ls.decisions;
        ls.looks += s.sims_done;
        ls.over += s.sims_done > seat_sims;
        ls.phase1 += p1 < 0 ? s.sims_done : p1;
        for (long m = ls.most; s.sims_done > m && !ls.most.compare_exchange_weak(m, s.sims_done);) {}
      }
      if (batch_small) {
        s.forced = s.tree[mover]->forced_requests();
        if (s.forced.empty()) {
          s.tree[mover]->finalize_with({}, {});
          commit_move(s, s.tree[mover]->best_move(), /*from_cpu=*/false);
          s.searching = false;
          continue;
        }
        s.ask = s.forced;
        s.pending_seat = mover;
        s.neval.clear();
        s.ending = s.waiting = true;
        return;
      }
      // sims complete -> commit the move. finalize(&ev) runs the NN-valued
      // forced-move extension (matches run()); the few forced leaves evaluate
      // synchronously against this slot's prefix (rare, un-batched is fine).
      az_prof::Timer t_fin(c_final);
      if (useA) {
        if (det_eval) {
          DetSlotEval ev(nnA, idx, *det_eval, det_n, det_rng);
          s.tree[mover]->finalize(&ev);
        } else {
          SlotEval ev(nnA, idx);
          s.tree[mover]->finalize(&ev);
        }
      } else if (b_is_seq) {
        SlotEval ev(*nnB, idx);
        s.tree[mover]->finalize(&ev);
      } else {
        s.tree[mover]->finalize(legB.get());
      }
      t_fin.stop();
      commit_move(s, s.tree[mover]->best_move(), /*from_cpu=*/false);
      s.searching = false;
    }
  };

  auto t0 = std::chrono::steady_clock::now();
  az_prof::Timer t_total(c_total);
  // Prime slots.
  for (auto &s : slots) start_game(s);

  for (;;) {
    Flush fl;
    bool any_active = false;
    az_prof::Timer t_adv(c_advance);
    for (int i = 0; i < pool; ++i)
      if (slots[i].active || next_game < total) any_active = true;
    if (threads > 1) {
      for (;;) {
#pragma omp parallel for schedule(dynamic, 8) num_threads(threads)
        for (int i = 0; i < pool; ++i) advance(slots[i], i, fl);
        bool refilled = false;
        for (int i = 0; i < pool && next_game < total; ++i)
          if (!slots[i].active) refilled |= start_game(slots[i]);
        if (!refilled) break;
      }
    } else {
      for (int i = 0; i < pool; ++i) advance(slots[i], i, fl);
    }
    if (batch_small) {
      std::vector<int> rs[2];
      std::vector<const std::vector<int> *> rh[2];
      for (int i = 0; i < pool; ++i) {
        ESlot &s = slots[i];
        if (s.ask.empty()) continue;
        const bool a = s.pending_seat == s.seat_a;
        bool &dirty = a ? s.prefix_dirty_a : s.prefix_dirty_b;
        if (dirty) { rs[!a].push_back(i); rh[!a].push_back(&s.history); dirty = false; }
        for (auto &f : s.ask) {
          (a ? fl.aF : fl.bF).push_back(std::move(f));
          (a ? fl.aS : fl.bS).push_back(i);
        }
        s.ask.clear();
      }
      nnA.set_prefixes(rs[0], rh[0]);
      nnB->set_prefixes(rs[1], rh[1]);
    }
    t_adv.stop();
    if (fl.empty()) {
      if (!any_active) break;       // all games finished
      bool still = false;
      for (int i = 0; i < pool; ++i) if (slots[i].active) still = true;
      if (!still && next_game >= total) break;
      continue;
    }
    if (!fl.aF.empty()) {
      auto r = nnA.eval_batch(fl.aS, fl.aF);
      if (det_eval) {  // override seat A's leaf values with determinized PI value
        std::vector<float> dv;
        if (det_belief_net) {
          // full history per leaf = that slot's game prefix + in-tree path tokens
          std::vector<std::vector<int>> fh(fl.aF.size());
          for (size_t i = 0; i < fl.aF.size(); ++i) {
            fh[i] = slots[fl.aS[i]].history;
            fh[i].insert(fh[i].end(), fl.aF[i].path_tokens.begin(),
                         fl.aF[i].path_tokens.end());
          }
          dv = az_pimc::determinized_values_ar(fl.aF, fh, *det_belief_net,
                                               *det_eval, det_n, det_gamma,
                                               det_rng, device);
        } else {
          dv = az_pimc::determinized_values(fl.aF, *det_eval, det_n, det_rng);
        }
        for (size_t i = 0; i < dv.size(); ++i) r[i].value = dv[i];
      }
      for (size_t i = 0; i < fl.aS.size(); ++i) {
        slots[fl.aS[i]].neval.push_back(r[i]);
        slots[fl.aS[i]].result_ready = true;
      }
    }
    if (!fl.bF.empty()) {
      auto r = nnB->eval_batch(fl.bS, fl.bF);
      for (size_t i = 0; i < fl.bS.size(); ++i) {
        slots[fl.bS[i]].neval.push_back(r[i]);
        slots[fl.bS[i]].result_ready = true;
      }
    }
    if (!fl.lF.empty()) {
      auto r = legB->eval_batch(fl.lF);
      for (size_t i = 0; i < fl.lS.size(); ++i) {
        slots[fl.lS[i]].neval.push_back(r[i]);
        slots[fl.lS[i]].result_ready = true;
      }
    }
  }
  auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
  t_total.stop();
  az_prof::report();
  // --dump FILE: one line per game (index, A won, moves), to compare two builds.
  for (int i = 0; i < 2; ++i) {
    const LookStats &l = look_stats[i];
    if (l.decisions)
      std::printf("looks %c: %.1f per decision (first phase %.1f), over budget %.1f%%, most %ld\n",
                  "AB"[i], (double)l.looks / l.decisions, (double)l.phase1 / l.decisions,
                  100.0 * l.over / l.decisions, (long)l.most);
  }
  if (const std::string dump = arg(argc, argv, "--dump", ""); !dump.empty()) {
    std::FILE *f = std::fopen(dump.c_str(), "w");
    for (int g = 0; g < total; ++g) {
      std::fprintf(f, "%d %d", g, (int)a_won[g]);
      for (int m : played[g]) std::fprintf(f, " %d", m);
      std::fprintf(f, "\n");
    }
    std::fclose(f);
  }

  if (series) {
    const long n = hands.n, w = hands.a_won, l = n - w;
    std::printf("hands: %ld (%.2f per series), A won %.4f; cards left when losing: A %.2f, B %.2f; "
                "13+ left: A %.3f, B %.3f of losses\n", n, (double)n / total, (double)w / n,
                (double)hands.a_cards / std::max(1L, l), (double)hands.b_cards / std::max(1L, w),
                (double)hands.big_a / std::max(1L, l), (double)hands.big_b / std::max(1L, w));
  }
  long a_wins = 0;
  long a_sweep = 0, b_sweep = 0, split = 0;
  for (int d = 0; d < deals; ++d) {
    const int w = a_won[2 * d] + a_won[2 * d + 1];
    a_wins += w;
    if (w == 2) ++a_sweep; else if (w == 0) ++b_sweep; else ++split;
  }
  const long games = total;
  const double p = (double)a_wins / (double)games;
  WilsonCI ci = wilson_ci(p, games);
  std::printf("A wins %ld / %ld = %.3f  (Wilson 95%% CI [%.3f, %.3f])  [%s]\n",
              a_wins, games, p, ci.lo, ci.hi, format_elapsed(ms).c_str());
  if (ci.lo > 0.5) std::printf("  overall: A significantly stronger (CI above 50%%).\n");
  else if (ci.hi < 0.5) std::printf("  overall: B significantly stronger (CI below 50%%).\n");
  else std::printf("  overall: not significant at 95%% (CI straddles 50%%).\n");

  const long decisive = a_sweep + b_sweep;
  std::printf("sweeps: A=%ld  B=%ld  split=%ld  (matches=%d)\n", a_sweep, b_sweep, split, deals);
  if (decisive > 0) {
    const double sp = (double)a_sweep / (double)decisive;
    WilsonCI sci = wilson_ci(sp, decisive);
    std::printf("  A sweep share %ld/%ld = %.3f  (Wilson 95%% CI [%.3f, %.3f])\n",
                a_sweep, decisive, sp, sci.lo, sci.hi);
    if (sci.lo > 0.5) std::printf("  A SWEEPS significantly more than B (95%%).\n");
    else if (sci.hi < 0.5) std::printf("  B sweeps significantly more than A (95%%).\n");
    else std::printf("  sweep ratio not significant at 95%%.\n");
  }
  if (endgame_a || endgame_b)
    std::printf("endgame: %ld decisions solved (%ld net calls), %ld fell back\n",
                az_search::g_eg_solved.load(), az_search::g_eg_calls.load(),
                az_search::g_eg_fallback.load());
  return 0;
}
