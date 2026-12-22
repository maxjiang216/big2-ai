// az_selfplay: self-play data generation for the az_search nets.
//
// Modes:
//   * gen0 bootstrap (no --model): self-play with policy/behavior targets
//     = the one-hot played move. Either uniform-random (default) or, with
//     --teacher NAME (e.g. typed_search, the strongest non-az player), driven by
//     a registry policy so the NN imitates a strong teacher from the start.
//   * gen N>=1 (--model): NN-guided MCTS self-play. NN leaf
//     evaluations are BATCHED ACROSS MANY CONCURRENT GAMES (the throughput win):
//     every game advances its current search by simulations, leaf requests are
//     pooled into player-net / opp-net batches, flushed, and distributed back.
//
// Samples are recorded per head only where the search would actually query that
// head's NN (classify_position / PosType) — we don't train a head on positions
// it resolves trivially:
//   * PLAYER policy (visit distribution): real decisions only.
//   * PLAYER value: real decisions AND opp-1 oracle positions (the move is
//     pinned but the leaf VALUE is still used); recorded as a value-only player
//     sample (empty visit list -> no policy gradient).
//   * PLAYER at proven-win leads: value, and every winning first move alike as the
//     policy: the search proves wins only at its root and asks the net in the tree.
//     Excluded at insta-win and forced-pass, which the search resolves itself.
//   * OPP behavior + value: every position the observer cannot resolve from public
//     info, INCLUDING the mover's forced passes and hand-emptying plays (it can't
//     see that they were forced). Only a publicly single-choice turn is skipped.
// Both value targets are backfilled from the game outcome: under the series
// objective the target is V(resulting series state) (series_value_after_win);
// without a series table it is the legacy 1/0 game win/loss. At real decisions
// the move played is sampled proportional to the root visit counts.
//
// --opp-model FROZEN: exploiter training. The --model net (the learner) plays FROZEN, which
// moves as in matches (best move, plain search with --opp-sims looks, no sampling). Seats
// alternate by game. Only rows the learner owns are written: its own decisions (policy, value)
// and what it sees of the frozen side's moves (behavior, q_a). So its value answers "how do I
// do against this opponent" and its behavior head models this opponent only.
//
// Output: three Parquet files matching the nn/dataset_seq.py schemas
// (az_player_genN.parquet, az_opp_genN.parquet, az_games_genN.parquet). The
// games file holds each game's full move-id sequence (the transformer tokens);
// sample rows carry (game_id, hist_idx) so training slices the prefix. The
// hist_idx convention (see nn/model_az_seq.py) counts ALL applied moves
// including forced passes / insta-wins — it is NOT the sample turn_idx.

#include "az_search/az_search.h"
#include "az_search/considered_moves.h"
#include "az_search/features.h"
#include "az_search/nn_eval.h"
#include "az_search/prof.h"
#include "nn_encode.h"  // encode_exact / encode_thermo (same as inference -> no drift)

#include "game.h"
#include "game_record.h"
#include "game_simulator.h"
#include "move.h"
#include "player_factory_registry.h"
#include "series.h"
#include "util.h"
#include "az_seq_record.h"  // shared sample extraction + parquet writers

#include <arrow/builder.h>
#include <arrow/io/api.h>
#include <arrow/table.h>
#include <parquet/arrow/writer.h>
#include <torch/cuda.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace az_search;
using namespace az_seq_record;

// Full depth-2 search, see SearchConfig::depth2.
static bool g_depth2 = false;
static int g_frontier = 0;  // SearchConfig::frontier
static float g_mid_err = 1.0f, g_stop_k = 0.0f, g_fr_sd = 1.0f;
static float g_tau = 0.0455f;
// depth2: the move played is sampled from value shares at this tau; the policy
// target keeps g_tau. 0: same as g_tau.
static float g_play_tau = 0.0f;
// --trace FILE: depth-2 root trace for stopping-rule analysis (scripts/stop_rules.py).
// One CSV row whenever the leader or phase changes, every 16 looks, and a final 'F' row.
static FILE *g_trace = nullptr;
static std::mutex g_trace_mu;
static int g_opp_sims = 0, g_opp_frontier = 0;  // --opp-model: the frozen side's search
static float g_skip = 0.01f;
static bool g_blocks = false;
static int g_block_min = 1;
static int g_threads = 0;  // search threads; 0: all the machine has, less one
static bool g_broad = false;
static float g_line_cut = 0.0f, g_move_cut = SearchConfig{}.move_cut, g_gap = SearchConfig{}.contender_gap;
static float g_skip_moves = SearchConfig{}.skip_moves;


static SearchState mover_state(const Game &game, int mover, const int pts[2]) {
  SearchState s;
  s.our_hand = game.player_hand(mover);
  s.opp_size = game.get_player_hand_size(1 - mover);
  s.discard = game.discard_pile();
  s.last_move = encodeMove(game.last_move());
  s.side = kUs;
  s.my_pts = pts[mover];
  s.opp_pts = pts[1 - mover];
  return s;
}


// ---------------------------------------------------------------------------
// gen0: uniform-random self-play (no search).
// ---------------------------------------------------------------------------
static void run_random_selfplay(int total_games, unsigned seed,
                                const SeriesTable *series,
                                std::vector<PlayerSample> &ps,
                                std::vector<OppSample> &os,
                                std::vector<GameRow> &gs) {
  std::mt19937 rng(seed);
  // bootstrap: games always start a fresh series, or stand alone without one
  const int p0 = series ? 0 : kSingleGamePts, pts[2] = {p0, p0};
  for (int g = 0; g < total_games; ++g) {
    Game game;
    game.shuffle_deal(rng);
    const std::size_t pf = ps.size(), of = os.size();
    int turn = 0;
    std::vector<int> history;
    const int first_player = game.current_player();
    while (true) {
      auto legal = advance_to_decision(game, g, turn, history, ps, os);
      if (legal.empty()) break;  // game ended
      const int mover = game.current_player();
      const int m = legal[std::uniform_int_distribution<int>(0, (int)legal.size() - 1)(rng)];
      record_decision(game, mover, m, {{m, 1}}, g, turn++, (int)history.size(), ps, os);
      game.apply_move(m);
      history.push_back(m);
    }
    if (game.is_over()) {
      const int lc = backfill_values(game, g, pts, series, pf, of, ps, os);
      gs.push_back({g, first_player, game.get_winner(), pts[0], pts[1], lc,
                    std::move(history)});
    }
  }
}

// ---------------------------------------------------------------------------
// gen0/gen1 teacher bootstrap: self-play by a registry policy (e.g. typed_search,
// the strongest non-az player). Each game is played by two teacher instances via
// GameSimulator; az samples are then extracted from the GameRecord turns under
// the same per-head filter as the search path, with the policy / behavior target
// being the move the teacher actually played (one-hot imitation). Games start
// from full deals (no start-state mixing). The teacher's own tablebase moves are
// recorded honestly per classify_position (value-only player at tablebase, etc.).
// ---------------------------------------------------------------------------
static void run_classic_selfplay(const std::string &policy, double param,
                                 int total_games, unsigned seed,
                                 const SeriesTable *series,
                                 std::vector<PlayerSample> &ps,
                                 std::vector<OppSample> &os,
                                 std::vector<GameRow> &gs) {
  auto factory = make_player_factory(policy, param, seed);
  const int p0 = series ? 0 : kSingleGamePts, pts[2] = {p0, p0};  // as above
  std::mt19937 rng(seed);
  for (int g = 0; g < total_games; ++g) {
    GameSimulator sim(factory->create_player(), factory->create_player(), rng);
    GameRecord rec = sim.run();
    const std::size_t pf = ps.size(), of = os.size();
    int turn = 0;
    // rec.turns() records EVERY applied move (forced ones included), so the
    // turn list index IS hist_idx and its move stream IS the token sequence.
    std::vector<int> history;
    history.reserve(rec.turns().size());
    for (const TurnRecord &tr : rec.turns()) {
      const Game &game = tr.game;        // full pre-move state at this turn
      const int mover = tr.current_player;
      auto legal = game.get_legal_moves();
      int fm = -1;
      const PosType t = classify_position(game, legal, fm);
      const int played = encodeMove(tr.move);  // what the teacher actually played
      const int hidx = (int)history.size();
      if (t == POS_REAL) {
        record_player_sample(game, mover, {{played, 1}}, g, turn, hidx, ps);  // one-hot
        record_opp_sample(game, mover, played, g, turn, hidx, os);
        ++turn;
      } else if (t == POS_OPP1) {
        record_player_sample(game, mover, {}, g, turn, hidx, ps);  // value-only
        record_opp_sample(game, mover, played, g, turn, hidx, os);
        ++turn;
      } else if (t == POS_FORCED_WIN) {
        record_player_sample(game, mover, winning_moves(game), g, turn, hidx, ps);
        record_opp_sample(game, mover, played, g, turn, hidx, os);
        ++turn;
      } else {  // POS_INSTA_WIN / POS_FORCED_PASS: hidden from the observer
        record_hidden_forced(game, mover, played, g, turn, hidx, os);
      }
      history.push_back(played);
    }
    const int lc = backfill_values(rec.game(), g, pts, series, pf, of, ps, os);
    const int first_player = rec.turns().empty() ? 0 : rec.turns().front().current_player;
    gs.push_back({g, first_player, rec.game().get_winner(), pts[0], pts[1], lc,
                  std::move(history)});
  }
}

// ---------------------------------------------------------------------------
// gen N>=1: batched NN-guided MCTS self-play, async producer/consumer.
//
// W CPU worker threads each own a DISJOINT block of slots and run all the search
// (select_leaf / apply_eval / advance_root) for them — per-slot state stays
// single-threaded. A single inference thread is the SOLE caller of nn.eval_*
// (so the shared TorchScript module is touched by exactly one thread), batching
// leaf requests across every worker's slots. A worker pumps each of its slots
// until it needs an NN eval, enqueues the request, and parks that slot; when all
// its slots are parked it sleeps until results arrive. The inference thread
// flushes when the queue reaches batch_target OR every active slot is parked
// (tail drain — avoids deadlock). The search DAG is GC'd on re-root (see
// az_search), so memory stays bounded. Each slot keeps ONE persistent tree per
// seat, re-rooted across turns.
//
// Determinism: each game's RNG and per-(game,seat) tree seeds derive only from
// (seed, game_id), but content is NOT bitwise-reproducible across multi-slot
// runs — batched NN inference is batch-composition-sensitive (different GEMM
// kernels/accumulation order per batch size), and async scheduling varies the
// composition, which can flip a tie-broken move. --slots 1 (always batch-of-1)
// is fully reproducible. The variation is benign for data generation.
// ---------------------------------------------------------------------------
// Per-game series start-state sampler. With probability natural_frac a start
// state is drawn from the chain's natural visit frequencies (matches the
// deployment distribution); otherwise evenly over reachable states (broad
// coverage, incl. rare late-series states). Reachable = {(0,0)} ∪ {1<=a<=49,
// 0<=b<=49} in leader perspective (a = leader points). Inactive (always (49,49))
// when no series table is loaded: a single game, the same as 49-49.
struct StartStateSampler {
  std::vector<std::pair<int, int>> states;  // reachable (a, b), leader-perspective
  std::vector<double> nat_cdf;              // cumulative natural_freq over `states`
  double nat_total = 0.0;
  float natural_frac = 0.5f;
  bool active = false;

  void build(const SeriesTable *series, float frac) {
    natural_frac = frac;
    active = (series != nullptr);
    if (!active) return;
    states.emplace_back(0, 0);
    for (int a = 1; a < kSeriesTarget; ++a)
      for (int b = 0; b < kSeriesTarget; ++b)
        states.emplace_back(a, b);
    nat_cdf.reserve(states.size());
    for (auto [a, b] : states) {
      nat_total += series->natural[a][b];
      nat_cdf.push_back(nat_total);
    }
  }

  // Returns leader-perspective (a, b). (49,49) when inactive. The even share goes round
  // all scores in turn, by game number, so each gets the same number of games.
  std::pair<int, int> sample(std::mt19937 &rng, long game, unsigned seed) const {
    if (!active) return {kSingleGamePts, kSingleGamePts};
    const double even = 1.0 - (double)natural_frac;
    const long turn = (long)std::floor(game * even);
    if (nat_total > 0.0 && (long)std::floor((game + 1) * even) == turn) {
      double r = std::uniform_real_distribution<double>(0.0, nat_total)(rng);
      auto it = std::lower_bound(nat_cdf.begin(), nat_cdf.end(), r);
      std::size_t idx = std::min<std::size_t>(it - nat_cdf.begin(), states.size() - 1);
      return states[idx];
    }
    return states[((std::size_t)turn * 1009 + seed) % states.size()];  // 1009: no common factor
  }
};

// --opp-model: the seat the learner has in a game. Seat 0 opens, so it alternates.
static int learner_seat(int game_id) { return game_id & 1; }

struct Slot {
  int game_id = -1;
  Game game;
  int pts[2] = {0, 0};              // seat-indexed series points at game start
  std::mt19937 rng;                 // per-game RNG (reseeded at game start)
  std::unique_ptr<Search> tree[2];  // persistent per-seat search trees
  std::vector<int> history;         // every applied move (token sequence)
  int first_player = 0;
  int mover = 0;
  int turn = 0;
  int sims_done = 0;
  int tr_looks = -1000, tr_leader = -2, tr_phase = -1;  // --trace: last row written
  std::size_t p_from = 0, o_from = 0;  // sample range start for this game
  bool active = false;
  bool searching = false;  // mid-search (true) vs needs a new decision setup
  bool waiting = false;    // has an outstanding NN eval request
  bool prefix_dirty = true;  // history changed since the last KV-prefix encode
  std::vector<EvalFeatures> pending;  // the looks awaiting eval
  std::atomic<bool> result_ready{false};  // inference -> worker handoff flag
  std::vector<NetEval> neval;  // inference writes the answers here, in order
};

// One queued leaf-eval request (features copied by value; the inference thread
// never touches a slot's Search tree). The FIRST request of a decision carries
// a snapshot of the slot's game history so the inference thread can refresh
// that slot's KV prefix before evaluating (no cross-thread history reads).
struct EvalReq {
  int slot;
  bool frozen;  // for the --opp-model net
  std::vector<EvalFeatures> feats;
  bool refresh_prefix = false;
  std::vector<int> prefix_snapshot;
};

static az_prof::Counter c_loop("TOTAL self-play loop"), c_idle("inference thread waiting"),
    c_wwait("workers waiting (summed)"), c_sel("workers select_leaf (summed)"),
    c_app("workers apply_eval (summed)"), c_dec("workers setup+complete (summed)"),
    c_batch("batches, whole"), c_small("batches under 256 rows"), c_write("write parquet");

static int g_hold = 32;  // --hold: new decisions the GPU thread gathers before serving them

static void run_search_selfplay(NNEvaluator &nn, NNEvaluator *frozen_nn,  // null: self-play
                                int total_games, int slots_n,
                                int sims, unsigned seed,
                                const SeriesTable *series, float natural_frac,
                                bool no_explore, int batch_rows,
                                std::vector<EdgeStat> *stats,  // null = don't collect
                                std::vector<PlayerSample> &ps,
                                std::vector<OppSample> &os,
                                std::vector<GameRow> &gs) {
  StartStateSampler sampler;
  sampler.build(series, natural_frac);
  const int hw = g_threads > 0 ? g_threads
                               : std::max(1, (int)std::thread::hardware_concurrency() - 1);
  const int n_workers = std::max(1, std::min(hw, slots_n));
  const int per = (slots_n + n_workers - 1) / n_workers;
  // Waiting for every slot makes the GPU and the workers take turns; a third of them keeps both
  // busy.
  const int batch_target =
      std::max(1, batch_rows ? std::min(slots_n, batch_rows) : std::min((slots_n + 2) / 3, 512));

  std::vector<std::pair<int, int>> ranges;  // disjoint slot ranges per worker
  for (int w = 0; w < n_workers; ++w) {
    int b = w * per, e = std::min(slots_n, (w + 1) * per);
    if (b < e) ranges.emplace_back(b, e);
  }
  const int n_threads = (int)ranges.size();

  std::vector<Slot> slots(slots_n);
  std::vector<std::vector<PlayerSample>> wps(n_threads);  // per-worker samples
  std::vector<std::vector<OppSample>> wos(n_threads);
  std::vector<std::vector<GameRow>> wgs(n_threads);  // per-worker game rows
  std::vector<std::vector<EdgeStat>> wst(n_threads);  // per-worker search stats

  std::mutex mtx;  // guards queue_; co-checked with active_slots / active_workers
  std::condition_variable cv_infer;
  std::deque<EvalReq> queue_;
  std::atomic<int> active_slots{0};
  std::atomic<int> active_workers{n_threads};
  std::atomic<long> started{0};

  std::mutex rmtx;  // worker wakeup
  std::condition_variable rcv;

  auto is_frozen = [&](const Slot &s) {
    return frozen_nn && s.mover != learner_seat(s.game_id);
  };

  auto worker_fn = [&](int wid, int rb, int re) {
    std::vector<PlayerSample> &lps = wps[wid];
    std::vector<OppSample> &los = wos[wid];
    std::vector<GameRow> &lgs = wgs[wid];

    auto start_game = [&](Slot &s) -> bool {
      long gid = started.fetch_add(1, std::memory_order_relaxed);
      if (gid >= total_games) return false;
      s.game_id = (int)gid;
      s.turn = 0;
      s.rng.seed((unsigned)(seed ^ (0x9E3779B9u * (unsigned)(gid + 1))));
      s.game.shuffle_deal(s.rng);
      // Sample the series start state. Leader (a points) is seat 0 for any
      // state != (0,0); at (0,0) the 3-of-spades rule picks the opener.
      auto [a, b] = sampler.sample(s.rng, gid, seed);
      if (a == 0 && b == 0) {
        s.game.set_first_player(sample_first_player_3s(
            s.game.player_hand(0), s.game.player_hand(1), s.rng));
        s.pts[0] = 0;
        s.pts[1] = 0;
      } else {
        s.game.set_first_player(0);  // seat 0 leads at a non-initial state
        s.pts[0] = a;
        s.pts[1] = b;
      }
      s.history.clear();
      s.first_player = s.game.current_player();
      s.prefix_dirty = true;
      s.p_from = lps.size();
      s.o_from = los.size();
      s.active = true;
      s.searching = false;
      s.waiting = false;
      active_slots.fetch_add(1, std::memory_order_relaxed);
      return true;
    };

    auto setup_decision = [&](Slot &s) -> bool {
      auto legal = advance_to_decision(s.game, s.game_id, s.turn, s.history, lps, los, series != nullptr);
      if (legal.empty()) return false;
      s.mover = s.game.current_player();
      SearchState st = mover_state(s.game, s.mover, s.pts);
      auto &tr = s.tree[s.mover];
      unsigned tseed =
          (unsigned)(seed ^ (0x9E3779B9u * (unsigned)(s.game_id * 2 + s.mover)));
      if (!tr) {
        SearchConfig sc{1.5f, sims, tseed, !no_explore};  // training=false => deterministic opp rep
        sc.series = series;
        sc.depth2 = g_depth2;
        sc.tau = g_tau;
        sc.skip_replies = g_skip;
        sc.blocks = g_blocks;
        sc.block_min = g_block_min;
        sc.broad = g_broad;
        sc.line_cut = g_line_cut;
        sc.move_cut = g_move_cut;
        sc.contender_gap = g_gap;
        sc.frontier = g_frontier;
        sc.mid_err = g_mid_err;
        sc.stop_k = g_stop_k;
        sc.fr_sd = g_fr_sd;
        sc.skip_moves = g_skip_moves;
        if (is_frozen(s)) {
          sc.sims = g_opp_sims;
          sc.training = false;
          sc.frontier = g_opp_frontier;
        }
        tr = std::make_unique<Search>(st, s.history, sc);
      } else {
        tr->advance_root(st, s.history);
      }
      s.sims_done = 0;
      s.searching = true;
      s.prefix_dirty = true;  // history grew since the last decision
      return true;
    };

    auto trace_row = [&](Slot &s, char kind, int chosen) {
      if (!g_trace) return;
      const Search &tr = *s.tree[s.mover];
      const az_search::Node *root = tr.root_node();
      if (root->terminal || root->forced_win_move != -1) return;
      const auto r = tr.root_snap();
      if (kind != 'F' && r.leader == s.tr_leader && (int)r.phase2 == s.tr_phase &&
          s.sims_done - s.tr_looks < 16)
        return;
      s.tr_looks = s.sims_done, s.tr_leader = r.leader, s.tr_phase = r.phase2;
      std::lock_guard<std::mutex> lk(g_trace_mu);
      std::fprintf(g_trace, "%d,%d,%d,%d,%d,%d,%d,%d,%c,%d,%d,%.5f,%.5f,%.5f,%d,%d,%d,%.4f,%.4f", s.game_id,
                   (int)s.history.size(), s.mover, az_search::hand_size(root->st.our_hand),
                   root->st.opp_size, (int)(root->st.last_move == kPASS), (int)root->edges.size(),
                   s.sims_done, kind, (int)r.phase2, r.leader, r.v_lead, r.v_second,
                   r.max_bound, r.n_fin, r.live, chosen, r.u_lead, r.s_lead);
      for (int i = 0; i < 4; ++i)
        std::fprintf(g_trace, ",%d,%.5f,%.4f,%.4f", r.o_move[i], r.o_v[i], r.o_u[i], r.o_s[i]);
      std::fputc('\n', g_trace);
    };

    auto complete_decision = [&](Slot &s) {
      Search &tr = *s.tree[s.mover];
      tr.finalize();
      // The policy target / sampling distribution is the MCTS visit counts, but
      // when those are degenerate (<2 visited moves — notably sims=1, where the
      // lone eval only expands the root and no child is visited) fall back to the
      // net's root PRIOR. Without this the move sampled is always kPASS and the
      // policy target is empty -> the player net collapses.
      auto visits = tr.root_visits();
      std::vector<std::pair<int, long>> prior;
      const std::vector<std::pair<int, long>> *dist = &visits;
      // Depth 2 shares come from values, so one surviving move is a decisive result,
      // not a degenerate one: keep it (only an empty distribution falls back).
      if (visits.empty() || (!g_depth2 && visits.size() < 2)) { prior = tr.root_prior(); dist = &prior; }
      // --no-explore: argmax (most-visited) move; hidden info + deal RNG already
      // spread the state distribution, so skip the visit-proportional sampling.
      int m;
      if (is_frozen(s)) {
        m = tr.best_move();
      } else if (no_explore) {
        m = dist->empty() ? kPASS : dist->front().first;
        long bestn = -1;
        for (auto &[mv, n] : *dist) if (n > bestn) { bestn = n; m = mv; }
      } else if (g_play_tau > 0.0f && dist == &visits) {
        const auto play = tr.root_visits(g_play_tau);  // sharper than the target
        m = sample_from_visits(play.empty() ? *dist : play, s.rng);
      } else {
        m = sample_from_visits(*dist, s.rng);
      }
      const az_search::Node *root = tr.root_node();
      if (stats && !is_frozen(s) && !root->terminal && root->forced_win_move == -1) {
        for (const auto &e : root->edges) {
          const bool seen = e.child && e.child->N > 0;
          wst[wid].push_back({s.game_id, (int)s.history.size(), s.mover,
                              az_search::hand_size(root->st.our_hand), root->st.opp_size,
                              root->st.last_move == kPASS, root->nn_value, root->value,
                              e.move_id, e.prior, seen ? (int)e.child->N : 0,
                              seen ? e.child->value : std::nanf(""),
                              e.child ? e.fused_pass
                                      : az_search::forces_pass(root->st, e.move_id),
                              e.move_id == m});
        }
      }
      trace_row(s, 'F', m);
      s.tr_looks = -1000, s.tr_leader = -2, s.tr_phase = -1;
      record_decision(s.game, s.mover, m, *dist, s.game_id, s.turn++,
                      (int)s.history.size(), lps, los);
      s.game.apply_move(m);  // trees persist; next setup_decision re-roots
      s.history.push_back(m);
      s.searching = false;
    };

    auto finalize_game = [&](Slot &s) {
      if (s.game.is_over()) {
        const int lc =
            backfill_values(s.game, s.game_id, s.pts, series, s.p_from, s.o_from, lps, los);
        lgs.push_back({s.game_id, s.first_player, s.game.get_winner(), s.pts[0],
                       s.pts[1], lc, s.history});
      }
      s.active = false;
      s.searching = false;
      s.tree[0].reset();
      s.tree[1].reset();
      { std::lock_guard<std::mutex> lk(mtx); active_slots.fetch_sub(1, std::memory_order_relaxed); }
      cv_infer.notify_one();  // active_slots dropped -> may enable a tail drain
    };

    auto enqueue = [&](Slot &s, int slot_idx) {
      {
        s.neval.resize(s.pending.size());  // no reallocation while the request is out
        std::lock_guard<std::mutex> lk(mtx);
        EvalReq r;
        r.slot = slot_idx;
        r.frozen = is_frozen(s);
        r.feats = std::move(s.pending);
        if (s.prefix_dirty) {
          r.refresh_prefix = true;
          r.prefix_snapshot = s.history;
          s.prefix_dirty = false;
        }
        queue_.push_back(std::move(r));
      }
      cv_infer.notify_one();
    };

    // Advance one slot as far as it can go; returns true while it is still
    // active (parked on an eval), false once its work is fully done.
    auto advance = [&](Slot &s, int slot_idx) -> bool {
      for (;;) {
        if (!s.active) {
          if (!start_game(s)) return false;  // no games left -> done
          continue;
        }
        if (s.waiting) {
          if (!s.result_ready.load(std::memory_order_acquire)) return true;
          { az_prof::Timer t(c_app); s.tree[s.mover]->apply_looks(s.neval); }
          s.result_ready.store(false, std::memory_order_relaxed);
          s.waiting = false;
          s.sims_done += (int)s.neval.size();
          trace_row(s, 'S', -1);
          std::vector<NetEval>().swap(s.neval);  // 4 KB each: do not keep the largest group
          continue;
        }
        if (!s.searching) {
          az_prof::Timer t_dec(c_dec);
          const bool more = setup_decision(s);
          t_dec.stop();
          if (!more) { finalize_game(s); continue; }
        }
        bool pushed = false;
        while (s.tree[s.mover]->wants_more(s.sims_done)) {
          az_prof::Timer t_sel(c_sel);
          s.pending = s.tree[s.mover]->select_looks();
          t_sel.stop();
          if (s.pending.empty()) { ++s.sims_done; continue; }
          s.waiting = true;
          enqueue(s, slot_idx);
          pushed = true;
          break;
        }
        if (pushed) continue;  // now parked; next iteration returns true
        { az_prof::Timer t(c_dec); complete_decision(s); }
        if (s.game.is_over()) finalize_game(s);
        continue;
      }
    };

    for (;;) {
      bool any_waiting = false;
      for (int i = rb; i < re; ++i)
        if (advance(slots[i], i)) any_waiting = true;
      if (!any_waiting) break;  // all of this worker's slots are done
      az_prof::Timer t_wait(c_wwait);
      std::unique_lock<std::mutex> lk(rmtx);
      rcv.wait(lk, [&] {
        for (int i = rb; i < re; ++i) {
          Slot &s = slots[i];
          if (s.waiting && s.result_ready.load(std::memory_order_acquire)) return true;
        }
        return false;
      });
    }

    { std::lock_guard<std::mutex> lk(mtx); active_workers.fetch_sub(1, std::memory_order_relaxed); }
    cv_infer.notify_one();  // let the inference thread exit once all workers done
  };

  auto infer_fn = [&]() {
    struct Rows {
      std::vector<EvalFeatures> feats; std::vector<int> fslot;
      std::vector<int> rslot; std::vector<std::vector<int>> rhist;
    } rows[2];  // [1]: for the --opp-model net
    // New decisions need two net calls of their own (history, then root), whatever the
    // number of games in them: at one or two per batch those took a third of the time. So
    // they wait here until there are enough, or for a few batches, while the others go on.
    std::vector<EvalReq> fresh;
    int fresh_age = 0;
    const int fresh_most = std::max(1, std::min(g_hold, slots_n / 8));
    std::vector<EvalReq> now;
    for (;;) {
      {
        az_prof::Timer t_idle(c_idle);
        std::unique_lock<std::mutex> lk(mtx);
        cv_infer.wait(lk, [&] {
          if (active_workers.load() == 0) return true;
          const long ready = (long)(queue_.size() + fresh.size());
          return ready > 0 && (ready >= batch_target || ready >= (long)active_slots.load());
        });
        t_idle.stop();
        if (queue_.empty() && fresh.empty()) {
          if (active_workers.load() == 0) break;
          continue;
        }
        for (auto &r : queue_) (r.refresh_prefix ? fresh : now).push_back(std::move(r));
        queue_.clear();
      }
      if (!fresh.empty() && ((int)fresh.size() >= fresh_most || ++fresh_age >= 16 ||
                             (int)now.size() < batch_target / 2)) {
        for (auto &r : fresh) now.push_back(std::move(r));
        fresh.clear();
        fresh_age = 0;
      }
      for (auto &r : now) {
        Rows &to = rows[r.frozen];
        if (r.refresh_prefix) {
          to.rslot.push_back(r.slot);
          to.rhist.push_back(std::move(r.prefix_snapshot));
        }
        for (auto &f : r.feats) {
          to.feats.push_back(std::move(f));
          to.fslot.push_back(r.slot);
        }
      }
      now.clear();
      for (int side = 0; side < 2; ++side) {
      auto &[feats, fslot, rslot, rhist] = rows[side];
      if (feats.empty() && rslot.empty()) continue;
      NNEvaluator &net = side ? *frozen_nn : nn;
      az_prof::Timer t_batch(c_batch, (long)feats.size());
      std::optional<az_prof::Timer> t_small;
      if (feats.size() < 256) t_small.emplace(c_small, (long)feats.size());
      // KV prefixes FIRST (one padded batch), then all leaf evals against them.
      if (!rslot.empty()) {
        std::vector<const std::vector<int> *> hp;
        hp.reserve(rhist.size());
        for (auto &h : rhist) hp.push_back(&h);
        net.set_prefixes(rslot, hp);
      }
      if (!feats.empty()) {
        std::vector<NetEval *> to(fslot.size());
        for (std::size_t i = 0; i < fslot.size(); ++i)  // a slot's rows are adjacent
          to[i] = i && fslot[i] == fslot[i - 1] ? to[i - 1] + 1 : slots[fslot[i]].neval.data();
        net.eval_into(fslot, feats, to);
        for (std::size_t i = 0; i < fslot.size(); ++i)
          if (i == 0 || fslot[i] != fslot[i - 1])
            slots[fslot[i]].result_ready.store(true, std::memory_order_release);
      }
      feats.clear(); fslot.clear(); rslot.clear(); rhist.clear();
      }
      { std::lock_guard<std::mutex> lk(rmtx); }  // serialize with worker waits
      rcv.notify_all();
    }
  };

  az_prof::Timer t_loop(c_loop);
  std::thread infer(infer_fn);
  std::vector<std::thread> workers;
  for (int w = 0; w < n_threads; ++w)
    workers.emplace_back(worker_fn, w, ranges[w].first, ranges[w].second);
  for (auto &t : workers) t.join();
  infer.join();
  t_loop.stop();

  for (int w = 0; w < n_threads; ++w) {
    if (frozen_nn) {
      // Only now: live games hold indexes into these vectors (p_from, o_from), so dropping
      // rows any earlier shifts them and leaves other games' rows without their result.
      auto &p = wps[w];
      auto &o = wos[w];
      p.erase(std::remove_if(p.begin(), p.end(), [](const PlayerSample &x) {
        return x.mover != learner_seat(x.game_id); }), p.end());
      o.erase(std::remove_if(o.begin(), o.end(), [](const OppSample &x) {
        return x.observer != learner_seat(x.game_id); }), o.end());
    }
    ps.insert(ps.end(), wps[w].begin(), wps[w].end());
    os.insert(os.end(), wos[w].begin(), wos[w].end());
    gs.insert(gs.end(), wgs[w].begin(), wgs[w].end());
    if (stats) stats->insert(stats->end(), wst[w].begin(), wst[w].end());
  }
}


// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------
static const char *arg(int argc, char **argv, const char *key, const char *def) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], key) == 0) return argv[i + 1];
  return def;
}

int main(int argc, char **argv) {
  az_prof::start();
  const std::string player_out = arg(argc, argv, "--player-out", "data/az_player.parquet");
  const std::string opp_out = arg(argc, argv, "--opp-out", "data/az_opp.parquet");
  const std::string games_out = arg(argc, argv, "--games-out", "data/az_games.parquet");
  // Per-decision search statistics (NN self-play only). Empty = not collected.
  const std::string stats_out = arg(argc, argv, "--stats-out", "");
  const std::string model = arg(argc, argv, "--model", "");
  bool use_kv_cache = true;  // --no-kv-cache: full-recompute debug/correctness mode
  bool no_explore = false;  // --no-explore: argmax moves + deterministic opp rep
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--no-kv-cache") == 0) use_kv_cache = false;
    if (std::strcmp(argv[i], "--no-explore") == 0) no_explore = true;
  }
  const int games = std::atoi(arg(argc, argv, "--games", "1000"));
  const int sims = std::atoi(arg(argc, argv, "--sims", "100"));
  const int slots = std::atoi(arg(argc, argv, "--slots", "256"));
  g_depth2 = std::atoi(arg(argc, argv, "--depth2", "0"));
  g_hold = std::atoi(arg(argc, argv, "--hold", "32"));
  g_frontier = std::atoi(arg(argc, argv, "--frontier", "0"));
  g_mid_err = (float)std::atof(arg(argc, argv, "--mid-err", "1"));
  g_stop_k = (float)std::atof(arg(argc, argv, "--stop-k", "0"));
  g_fr_sd = (float)std::atof(arg(argc, argv, "--fr-sd", "1"));
  g_tau = (float)std::atof(arg(argc, argv, "--tau", "0.0455"));
  g_play_tau = (float)std::atof(arg(argc, argv, "--play-tau", "0"));
  if (const std::string tf = arg(argc, argv, "--trace", ""); !tf.empty()) {
    g_trace = std::fopen(tf.c_str(), "w");
    if (!g_trace) { std::fprintf(stderr, "cannot write %s\n", tf.c_str()); return 1; }
    std::fprintf(g_trace, "game_id,hist_idx,seat,our_size,opp_size,lead,n_moves,looks,kind,"
                          "phase2,leader,v_lead,v_second,max_bound,n_fin,live,chosen,u_lead,s_lead,"
                          "o1m,o1v,o1u,o1s,o2m,o2v,o2u,o2s,o3m,o3v,o3u,o3s,o4m,o4v,o4u,o4s\n");
  }
  g_skip = (float)std::atof(arg(argc, argv, "--skip-replies", "0.01"));
  // --blocks 1: ask for many replies to a move together; needs a net with forward_group.
  g_blocks = std::atoi(arg(argc, argv, "--blocks", "0"));
  g_threads = std::atoi(arg(argc, argv, "--threads", "0"));
  g_block_min = std::atoi(arg(argc, argv, "--block-min", "1"));
  // --broad 1: the second phase opens all our moves after the likeliest replies, minus the
  // least likely --skip-moves of probability. Needs --depth2 1 --blocks 1.
  g_broad = std::atoi(arg(argc, argv, "--broad", "0"));
  // --line-cut P: the second phase follows every line the opponent plays with probability
  // P or more; --sims is then only a cap. See SearchConfig::line_cut.
  g_line_cut = (float)std::atof(arg(argc, argv, "--line-cut", "0"));
  g_move_cut = (float)std::atof(arg(argc, argv, "--move-cut", std::to_string(g_move_cut).c_str()));
  g_gap = (float)std::atof(arg(argc, argv, "--gap", std::to_string(g_gap).c_str()));
  g_skip_moves = (float)std::atof(arg(argc, argv, "--skip-moves", std::to_string(g_skip_moves).c_str()));
  // gen0 bootstrap teacher: a registry policy (e.g. typed_search) plays self-play
  // and the NN imitates it. Empty -> uniform-random gen0 (only relevant when no
  // --model is given).
  const std::string teacher = arg(argc, argv, "--teacher", "");
  const double teacher_param = std::atof(arg(argc, argv, "--teacher-param", "0"));
  const unsigned seed = (unsigned)std::strtoul(arg(argc, argv, "--seed", "0"), nullptr, 10);
  // Series objective: a V/natural-frequency table makes value targets the series
  // win probability (and lets NN selfplay sample start states). Absent => legacy
  // single-game win/loss objective at 49-49, where any win ends the series.
  const std::string series_v = arg(argc, argv, "--series-v", "");
  const float natural_frac = (float)std::atof(arg(argc, argv, "--natural-frac", "0.5"));
  SeriesTable series_table;
  const SeriesTable *series = nullptr;
  if (!series_v.empty()) {
    if (!load_series_table(series_v, series_table)) {
      std::fprintf(stderr, "[az_selfplay] failed to load series table %s\n",
                   series_v.c_str());
      return 1;
    }
    series = &series_table;
    std::printf("[az_selfplay] series objective: V table %s, natural-frac=%.2f\n",
                series_v.c_str(), natural_frac);
  }
  // Inference device: the NN forward dominates self-play wall time, so CUDA is a
  // big win (the batched-across-slots forward is exactly the GPU's strength).
  std::string device_str = arg(argc, argv, "--device", "cpu");
  if (device_str == "cuda" && !torch::cuda::is_available()) {
    std::printf("[az_selfplay] CUDA requested but unavailable; falling back to CPU\n");
    device_str = "cpu";
  }
  // Speed settings (nn_eval.h). --trim 0 --fp16 0 --split 0 is the old behaviour.
  NNOptions::get().trim = std::atoi(arg(argc, argv, "--trim", "1"));
  NNOptions::get().fp16 = std::atoi(arg(argc, argv, "--fp16", "0"));
  NNOptions::get().fuser = std::atoi(arg(argc, argv, "--fuser", "1"));
  NNOptions::get().block_len = std::atoi(arg(argc, argv, "--block-len", "16"));
  NNOptions::get().block_at = std::atoi(arg(argc, argv, "--block-at", "128"));
  NNOptions::get().split_at = std::atoi(arg(argc, argv, "--split", "0"));
  // Rows that wake the GPU thread (0: a third of the slots, at most 512).
  const int batch_target = std::atoi(arg(argc, argv, "--batch-target", "0"));
  torch::Device device(device_str == "cuda" ? torch::kCUDA : torch::kCPU);

  std::vector<PlayerSample> ps;
  std::vector<OppSample> os;
  std::vector<GameRow> gs;
  std::vector<EdgeStat> stats;

  const bool gen0 = model.empty();
  if (gen0 && !teacher.empty()) {
    std::printf("[az_selfplay] gen0 teacher self-play (%s, param=%.3g): %d games\n",
                teacher.c_str(), teacher_param, games);
    run_classic_selfplay(teacher, teacher_param, games, seed, series, ps, os, gs);
  } else if (gen0) {
    std::printf("[az_selfplay] gen0 random self-play: %d games\n", games);
    run_random_selfplay(games, seed, series, ps, os, gs);
  } else {
    std::printf("[az_selfplay] NN self-play: %d games, sims=%d, slots=%d, device=%s, kv=%s\n",
                games, sims, slots, device_str.c_str(), use_kv_cache ? "on" : "off");
    NNEvaluator nn(model, device, /*max_slots=*/slots, use_kv_cache);
    if (g_blocks && !nn.has_blocks())
      std::printf("[az_selfplay] net has no forward_group: one row per reply "
                  "(scripts/reexport_seq.py adds it)\n");
    std::unique_ptr<NNEvaluator> frozen;
    if (const std::string om = arg(argc, argv, "--opp-model", ""); !om.empty()) {
      frozen = std::make_unique<NNEvaluator>(om, device, /*max_slots=*/slots, use_kv_cache);
      g_opp_sims = std::atoi(arg(argc, argv, "--opp-sims", std::to_string(sims).c_str()));
      g_opp_frontier = std::atoi(arg(argc, argv, "--opp-frontier", "0"));
      std::printf("[az_selfplay] exploiter: against %s, %d looks\n", om.c_str(), g_opp_sims);
    }
    run_search_selfplay(nn, frozen.get(), games, slots, sims, seed, series, natural_frac,
                        no_explore, batch_target, stats_out.empty() ? nullptr : &stats, ps, os, gs);
  }

  if (*arg(argc, argv, "--opp-model", "")) {
    long won[2] = {0, 0}, n[2] = {0, 0};
    for (const auto &g : gs) {
      const int me = learner_seat(g.game_id), second = me != g.first_player;
      ++n[second];
      won[second] += g.winner == me;
    }
    std::printf("[az_selfplay] learner won %.4f of games (opening %.4f, second %.4f)\n",
                (double)(won[0] + won[1]) / std::max(1L, n[0] + n[1]),
                (double)won[0] / std::max(1L, n[0]), (double)won[1] / std::max(1L, n[1]));
  }
  std::printf("[az_selfplay] samples: player=%zu opp=%zu games=%zu -> %s, %s, %s\n",
              ps.size(), os.size(), gs.size(), player_out.c_str(), opp_out.c_str(),
              games_out.c_str());
  az_prof::Timer t_write(c_write);
  write_player_parquet(player_out, ps);
  write_opp_parquet(opp_out, os);
  write_games_parquet(games_out, gs);
  if (!stats_out.empty()) write_stats_parquet(stats_out, stats);
  t_write.stop();
  az_prof::report();
  if (g_trace) std::fclose(g_trace);
  return 0;
}
