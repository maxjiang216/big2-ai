// Unit tests for the az_search move-set audit (considered_moves.h).
// Verifies the player/opponent head index mappings round-trip and that the two
// collapsed/dropped groups (TS5, DS8) satisfy the structural properties the
// audit relies on.

#include "az_search/az_search.h"
#include "az_search/considered_moves.h"
#include "az_search/evaluator.h"
#include "move.h"
#include "util.h"

#include <algorithm>
#include <map>
#include <array>
#include <cassert>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <random>
#include <vector>
#include <utility>

namespace {

using namespace az_search;

// Minimal cards-per-rank hand needed to make every move in `ids` legal at once
// is sum_r max over the moves of MOVE_TO_CARDS[id][r]. If that exceeds 16 for
// every distinct pair, no 16-card hand can hold two of them simultaneously.
int min_hand_for_pair(int a, int b) {
  int total = 0;
  for (int r = 0; r < 13; ++r)
    total += std::max(MOVE_TO_CARDS[a][r], MOVE_TO_CARDS[b][r]);
  return total;
}

void test_head_dims() {
  // Opponent head (flat): identity range + TS5 + DS8 slots.
  assert(AZ_OPP_HEAD_DIM == kTRIPLESTRAIGHT5_START + 2);
  assert(AZ_OPP_HEAD_DIM == 458);
  // Player head (factored / hierarchical).
  assert(AZ_PLAYER_HEAD_DIM == 138);
}

void test_opp_index_mapping() {
  int ts5_count = 0, ds8_count = 0;
  for (int id = 0; id < LEGAL_MOVES_SIZE; ++id) {
    const int oi = az_opp_head_index(id);
    assert(oi >= 0 && oi < AZ_OPP_HEAD_DIM);
    if (id < kTS5RangeBegin) {
      assert(oi == id);
      assert(az_opp_move_for_index(oi) == id);
    } else if (id < kTS5RangeEnd) {
      ++ts5_count;
      assert(oi == kTS5Slot);
    } else {
      ++ds8_count;
      assert(oi == kOppDS8Slot);
    }
  }
  assert(ts5_count == 7);
  assert(ds8_count == 5);
  assert(az_opp_move_for_index(kTS5Slot) == kTS5CanonicalMove);
  assert(az_opp_move_for_index(kOppDS8Slot) == kDS8CanonicalMove);
}

void test_player_factored_head() {
  using C = Move::Combination;
  // Every id resolves to a valid family + in-range path-logit indices.
  for (int id = 0; id < LEGAL_MOVES_SIZE; ++id) {
    const int fam = player_family_id(id);
    assert(fam >= kFamPass && fam <= kFamTplStraight);
    const PathLogits p = player_path_logits(id);
    assert(p.n == 1 || p.n == 2);
    for (int k = 0; k < p.n; ++k)
      assert(p.idx[k] >= 0 && p.idx[k] < AZ_PLAYER_HEAD_DIM);
  }
  // Full house: triple rank -> shared fh_rank slot; pair -> distinct fh_aux slot.
  for (int id = kFULL_HOUSE_START; id < kBOMB_START; ++id) {
    const Move m = all_moves()[id];
    assert(m.combination == C::kFullHouse);
    assert(player_family_id(id) == kFamFullHouse);
    const PathLogits p = player_path_logits(id);
    assert(p.n == 2);
    assert(p.idx[0] == kPHfhRank + (m.rank - 3));
    assert(p.idx[1] == kPHfhAux + (m.auxiliary - 3));
  }
  // Bomb: every bomb shares the bomb_entry; bare vs kicker distinct; rank uniform.
  for (int id = kBOMB_START; id < kSTRAIGHT5_START; ++id) {
    const Move m = all_moves()[id];
    assert(player_family_id(id) == kFamBomb);
    const PathLogits p = player_path_logits(id);
    assert(p.n == 2 && p.idx[0] == kPHbombEntry);
    if (m.auxiliary == 0) assert(p.idx[1] == kPHbombBare);
    else assert(p.idx[1] == kPHbombKicker + (m.auxiliary - 3));
  }
  // Straights: families + high/low indices in range.
  for (int id = kSTRAIGHT5_START; id < kDOUBLESTRAIGHT2_START; ++id) {
    assert(player_family_id(id) == kFamSglStraight);
    const PathLogits p = player_path_logits(id);
    assert(p.idx[0] >= kPHsglHigh && p.idx[0] < kPHsglHigh + 10);
    assert(p.idx[1] >= kPHsglLow && p.idx[1] < kPHsglLow + 10);
  }
  for (int id = kDOUBLESTRAIGHT2_START; id < kTRIPLESTRAIGHT2_START; ++id) {
    assert(player_family_id(id) == kFamDblStraight);
    const PathLogits p = player_path_logits(id);
    assert(p.idx[0] >= kPHdblHigh && p.idx[0] < kPHdblHigh + 11);
    assert(p.idx[1] >= kPHdblLow && p.idx[1] < kPHdblLow + 11);
  }
  for (int id = kTRIPLESTRAIGHT2_START; id < kDOUBLESTRAIGHT8_START; ++id) {
    assert(player_family_id(id) == kFamTplStraight);
    const PathLogits p = player_path_logits(id);
    assert(p.idx[0] >= kPHtplHigh && p.idx[0] < kPHtplHigh + 10);
    assert(p.idx[1] >= kPHtplLow && p.idx[1] < kPHtplLow + 10);
  }
  // 2-wrap endpoints: "23456" (lowest S5, eng hi=6, lo=2) and "JQKA2" (eng hi=15).
  {
    const PathLogits p = player_path_logits(kSTRAIGHT5_START);
    assert(all_moves()[kSTRAIGHT5_START].rank == 6);
    assert(p.idx[0] == kPHsglHigh + 0 && p.idx[1] == kPHsglLow + 0);
  }
  {
    const int id = kSTRAIGHT6_START - 1;  // highest S5
    assert(all_moves()[id].rank == 15);
    const PathLogits p = player_path_logits(id);
    assert(p.idx[0] == kPHsglHigh + 9 && p.idx[1] == kPHsglLow + 9);
  }
}

void test_collapsed_groups_structural() {
  // DS8 is always a full 16-card hand -> auto-win, never a policy choice.
  for (int id = kDS8RangeBegin; id < kDS8RangeEnd; ++id) {
    assert(all_moves()[id].combination == Move::Combination::kDoubleStraight8);
    assert(MOVE_TO_CARDS[id][13] == 16);
  }
  // TS5 uses 15 cards (a real continuation, leaves 1 card).
  for (int id = kTS5RangeBegin; id < kTS5RangeEnd; ++id) {
    assert(all_moves()[id].combination == Move::Combination::kTripleStraight5);
    assert(MOVE_TO_CARDS[id][13] == 15);
  }

  // At-most-one property: no 16-card hand can hold two distinct TS5 (or two
  // distinct DS8) simultaneously, so rank never offers a choice within a hand.
  for (int a = kTS5RangeBegin; a < kTS5RangeEnd; ++a)
    for (int b = a + 1; b < kTS5RangeEnd; ++b)
      assert(min_hand_for_pair(a, b) > 16);
  for (int a = kDS8RangeBegin; a < kDS8RangeEnd; ++a)
    for (int b = a + 1; b < kDS8RangeEnd; ++b)
      assert(min_hand_for_pair(a, b) > 16);
}

// ---------------------------------------------------------------------------
// Search-core tests (with a deterministic stub evaluator — no LibTorch).
// ---------------------------------------------------------------------------

using namespace az_search;

// Stub evaluator: value from caller-supplied lambdas, uniform (zero) logits by
// default. Counts calls so tests can confirm the NN is/ isn't queried, and can
// capture every EvalFeatures (incl. path tokens) for token-stream assertions.
struct StubEval : Evaluator {
  std::function<float(const EvalFeatures &)> pv = [](const EvalFeatures &) {
    return 0.5f;
  };
  std::function<float(const EvalFeatures &)> ov = [](const EvalFeatures &) {
    return 0.5f;
  };
  int player_calls = 0, opp_calls = 0;
  std::array<float, AZ_PLAYER_HEAD_DIM> plogits{};  // factored player head logits
  bool capture = false;
  std::vector<EvalFeatures> captured;

  NetEval eval(const EvalFeatures &f) override {
    if (capture) captured.push_back(f);
    NetEval e;
    if (f.owner_to_move) {
      ++player_calls;
      e.value = pv(f);
      e.policy = plogits;
    } else {
      ++opp_calls;
      e.qa.fill(ov(f));  // per-move q_a; uniform here unless a test varies it
      e.behavior.fill(0.0f);
    }
    return e;
  }
};

static std::array<int, 13> counts(std::initializer_list<std::pair<int, int>> kv) {
  std::array<int, 13> a{};
  for (auto [r, c] : kv) a[r] = c;
  return a;
}

void test_transition() {
  // Our move removes our cards, adds to discard, flips side.
  SearchState s{counts({{0, 1}, {1, 1}}), 5, {}, kPASS, kUs};
  SearchState ns = az_transition(s, kSINGLE_START);  // play single '3' (rank idx 0)
  assert(ns.our_hand[0] == 0 && ns.discard[0] == 1);
  assert(ns.side == kOpp && ns.last_move == kSINGLE_START);
  assert(ns.opp_size == 5);

  // Opp move decrements opp_size + adds to discard, leaves our hand.
  SearchState so{counts({{5, 1}}), 4, {}, kSINGLE_START + 4, kOpp};
  SearchState nso = az_transition(so, kSINGLE_START + 6);  // opp plays a single
  assert(nso.opp_size == 3 && nso.discard[6] == 1);
  assert(nso.our_hand[5] == 1 && nso.side == kUs);

  // Pass flips side and clears the trick.
  SearchState p = az_transition(so, kPASS);
  assert(p.side == kUs && p.last_move == kPASS && p.opp_size == 4);
}

void test_forced_win() {
  // Lead position, our hand is a single card -> playing it empties our hand.
  SearchState root{counts({{12, 1}}), 8, {}, kPASS, kUs};  // single '2'
  Search search(root, {}, {1.5f, 64});
  StubEval ev;  // value 0.5 — but a forced win should override to 1.0
  search.run(ev);
  assert(search.best_move() == kSINGLE_START + 12);  // the single '2'
  assert(std::abs(search.root_value() - 1.0f) < 1e-6);
}

void test_search_invariants_and_determinism() {
  // Response position: opp led a single '3'; we hold 4 and 5 (both beat it).
  SearchState root{counts({{1, 1}, {2, 1}}), 6, counts({{0, 1}}), kSINGLE_START, kUs};
  StubEval ev;
  Search s1(root, {}, {1.5f, 300});
  s1.run(ev);
  int bm = s1.best_move();

  // best_move is legal from the root.
  auto legal = compute_legal_moves(root.our_hand, Move(root.last_move));
  assert(std::find(legal.begin(), legal.end(), bm) != legal.end());

  // Root value within [0,1]; root visited; some nodes built.
  assert(s1.root_value() >= 0.0f && s1.root_value() <= 1.0f);
  assert(s1.root_n() > 0 && s1.num_nodes() > 1);

  // Determinism: identical config + stub -> identical outcome.
  StubEval ev2;
  Search s2(root, {}, {1.5f, 300});
  s2.run(ev2);
  assert(s2.best_move() == bm);
  assert(std::abs(s2.root_value() - s1.root_value()) < 1e-6);
}

void test_expectimax_backup() {
  // Player root backs up the MAX over expanded children; an opp child backs up
  // the unbiased CONTROL-VARIATE average: Sum_a prior(a)*(expanded? child.value
  // : q_a), with NO renormalization by expanded mass.
  SearchState root{counts({{1, 1}, {2, 1}, {7, 1}}), 6, counts({{0, 1}}),
                   kSINGLE_START, kUs};
  StubEval ev;
  // Opp per-move q distinct from the player leaf value (0.5) so the unbiased and
  // (old) renormalized estimators differ while any child is still unexpanded.
  ev.ov = [](const EvalFeatures &f) { return f.opp_size >= 6 ? 0.3f : 0.7f; };
  Search s(root, {}, {1.5f, 500});
  s.run(ev);

  const Node *r = s.root_node();
  assert(r->st.side == kUs && r->expanded && !r->terminal);

  // Player node: value == max over expanded children.
  float mx = -1.0f;
  bool any = false;
  const Node *opp_child = nullptr;
  for (const auto &e : r->edges) {
    if (e.child && e.child->expanded) {
      mx = std::max(mx, e.child->value);
      any = true;
      if (e.child->st.side == kOpp && !e.child->terminal && !opp_child)
        opp_child = e.child;
    }
  }
  assert(any);
  assert(std::abs(r->value - mx) < 1e-5);

  // Opp node leaf value == prior-weighted mean of q_a (control-variate baseline).
  // Opp node backed-up value == Sum prior*(expanded? child.value : q_a).
  if (opp_child) {
    double leaf = 0.0, v = 0.0;
    bool any_unexpanded = false;
    double ren_wsum = 0.0, ren_w = 0.0;  // old renormalized-by-expanded estimator
    for (const auto &e : opp_child->edges) {
      leaf += (double)e.prior * (double)e.move_value;
      const bool exp = e.child && e.child->expanded;
      v += (double)e.prior * (double)(exp ? e.child->value : e.move_value);
      if (!exp) any_unexpanded = true;
      else { ren_wsum += e.prior * e.child->value; ren_w += e.prior; }
    }
    assert(std::abs(opp_child->nn_value - (float)leaf) < 1e-5);
    assert(std::abs(opp_child->value - (float)v) < 1e-5);
    // Bias-fix regression guard: while a child is unexpanded and its q differs
    // from the expanded mean, the unbiased value must NOT equal the renormalized
    // one (which is what the old, biased backup computed).
    if (any_unexpanded && ren_w > 0) {
      float renorm = (float)(ren_wsum / ren_w);
      if (std::abs(renorm - 0.3f) > 1e-3)  // q here is 0.3; only meaningful if differs
        assert(std::abs(opp_child->value - renorm) > 1e-6);
    }
  }
}

void test_tree_node_bound() {
  // Plain tree (no transpositions): each simulation resolves at most one new
  // node, so the live node count stays <= sims + 1.
  SearchState root{counts({{0, 1}, {1, 1}, {2, 1}}), 4, {}, kPASS, kUs};
  StubEval ev;
  Search s(root, {}, {1.5f, 200});
  s.run(ev);
  assert((long)s.num_nodes() <= 201);
}

void test_tablebase_oracle() {
  // opp-has-1-card, all-singles -> play the highest single.
  SearchState s{counts({{0, 1}, {5, 1}}), 1, {}, kPASS, kUs};  // singles 3 and 8
  auto m = az_definitive_move(s, /*allow_forced_win=*/false);
  assert(m && *m == encodeMove(Move(Move::Combination::kSingle, 8)));

  // Hand-emptying move is always definitive.
  SearchState e{counts({{12, 1}}), 6, {}, kPASS, kUs};  // single '2'
  auto me = az_definitive_move(e, false);
  assert(me && *me == kSINGLE_START + 12);
}

// Every proven win holds against real opponent hands: deal them cards consistent
// with what we see, let them play at random (passes included), follow the proof
// each turn, and we must go out with them holding at least the promised count.
void test_proven_wins_hold() {
  std::mt19937 rng(77);
  int proven = 0, answered = 0, games = 0;
  for (int i = 0; i < 20000 && proven < 400; ++i) {
    std::vector<int> deck;
    for (int r = 0; r < 13; ++r)
      for (int c = 0; c < max_cards_in_deck_for_rank(r); ++c) deck.push_back(r);
    std::shuffle(deck.begin(), deck.end(), rng);
    std::array<int, 13> ours{}, theirs{}, discard{};
    const int no = 1 + (int)(rng() % 8), nt = 2 + (int)(rng() % 9), nd = (int)(rng() % 20);
    std::size_t at = 0;
    for (int k = 0; k < no; ++k) ++ours[deck[at++]];
    for (int k = 0; k < nt; ++k) ++theirs[deck[at++]];
    for (int k = 0; k < nd; ++k) ++discard[deck[at++]];
    int last = kPASS;
    if (rng() % 2) {  // they have just led something
      auto leads = compute_legal_moves(theirs, kPASS);
      const int m = leads[rng() % leads.size()];
      if (MOVE_TO_CARDS[m][13] >= nt) continue;
      for (int r = 0; r < 13; ++r) { theirs[r] -= MOVE_TO_CARDS[m][r]; discard[r] += MOVE_TO_CARDS[m][r]; }
      last = m;
    }
    auto size = [](const std::array<int, 13> &h) { int n = 0; for (int c : h) n += c; return n; };
    const ForcedWin w = prove_forced_win(ours, discard, size(theirs), last, 1);
    if (w.move < 0) continue;
    ++proven;
    answered += last != kPASS;
    // Other hands they could hold: reshuffle the unseen cards.
    std::vector<int> unseen;
    for (int r = 0; r < 13; ++r)
      for (int c = 0; c < max_cards_in_deck_for_rank(r) - ours[r] - discard[r]; ++c) unseen.push_back(r);
    for (int g = 0; g < 20; ++g) {
      std::shuffle(unseen.begin(), unseen.end(), rng);
      std::array<int, 13> h = ours, t{}, d = discard;
      for (int k = 0; k < size(theirs); ++k) ++t[unseen[k]];
      int trick = last;
      for (;;) {
        const ForcedWin now = prove_forced_win(h, d, size(t), trick, 1);
        assert(now.move >= 0 && now.opp_left >= w.opp_left);  // the proof never lapses
        for (int r = 0; r < 13; ++r) { h[r] -= MOVE_TO_CARDS[now.move][r]; d[r] += MOVE_TO_CARDS[now.move][r]; }
        if (size(h) == 0) { assert(size(t) >= w.opp_left); break; }
        auto replies = compute_legal_moves(t, now.move);
        const int r = replies[rng() % replies.size()];
        for (int k = 0; k < 13; ++k) { t[k] -= MOVE_TO_CARDS[r][k]; d[k] += MOVE_TO_CARDS[r][k]; }
        assert(size(t) > 0);  // they never go out
        trick = r;  // kPASS: we lead
      }
      ++games;
    }
  }
  assert(proven >= 400 && answered >= 50 && games == 20 * proven);
}

void test_forced_win_extension() {
  // Lead, we hold single '2' + single '3'. The 2 is unbeatable only if the
  // opponent cannot bomb it: bury all three aces in the discard (no ace bomb)
  // and give the opponent just 2 cards (too few for a four-of-a-kind). Forced
  // line: play 2 (opp cannot respond), keep lead, play 3 -> empty.
  SearchState root{counts({{0, 1}, {12, 1}}), 2, counts({{11, 3}}), kPASS, kUs};
  int fm = -1;
  assert(az_is_forced_win(root, fm));

  StubEval ev;  // value 0.5 — the forced extension must override to 1.0
  Search s(root, {}, {1.5f, 64});
  s.run(ev);
  assert(std::abs(s.root_value() - 1.0f) < 1e-6);
  assert(s.best_move() == kSINGLE_START + 12);  // play the 2 first
}

void test_forced_move_expansion() {
  // Lead hand {3, 4, 5, 2}, opp has 2 cards. The single '2' is unbeatable (highest
  // single; opp can't hold a 4-bomb with 2 cards), but the hand is NOT a proven
  // win (opp may beat two of our low singles), so the proof does not fire. ({3, 4, 2}
  // is one: lead the 3 and answer whatever beats it with the 2.) With
  // sims=0 the search contributes nothing, so any value/move here comes purely
  // from the NN-valued forced-move expansion. The stub values the post-'2'
  // (size-3) position at 0.9, so the extension must raise the root to ~0.9 and
  // commit the single '2'.
  SearchState root{counts({{0, 1}, {1, 1}, {2, 1}, {12, 1}}), 2, {}, kPASS, kUs};
  StubEval ev;
  ev.pv = [](const EvalFeatures &f) { return f.our_size == 3 ? 0.9f : 0.3f; };
  Search s(root, {}, {1.5f, /*sims=*/0});
  s.run(ev);
  assert(std::abs(s.root_value() - 0.9f) < 1e-4);
  assert(s.best_move() == kSINGLE_START + 12);  // play the unbeatable single '2'

  // Negative control: at a RESPONSE position (we lack the initiative) the
  // extension must not fire — nothing to force.
  SearchState resp{counts({{0, 1}, {1, 1}, {2, 1}, {12, 1}}), 2, counts({{3, 1}}),
                   kSINGLE_START, kUs};
  StubEval ev2;
  ev2.pv = [](const EvalFeatures &) { return 0.9f; };
  Search s2(resp, {}, {1.5f, /*sims=*/0});
  s2.run(ev2);
  assert(s2.root_value() < 0.9f);  // unchanged from the unexpanded default
}

void test_player_composed_prior() {
  // The player edge priors are the masked softmax of COMPOSED logits (sum of the
  // factored-head path components per concrete move), summing to 1.
  SearchState root{counts({{0, 1}, {1, 1}, {2, 2}}), 6, {}, kPASS, kUs};
  StubEval ev;
  for (int i = 0; i < AZ_PLAYER_HEAD_DIM; ++i) ev.plogits[i] = 0.013f * i - 0.5f;
  Search s(root, {}, {1.5f, 1});  // one sim expands the root
  s.run(ev);
  const Node *r = s.root_node();
  assert(r->expanded && !r->edges.empty() && r->forced_win_move == -1);

  double maxl = -1e30;
  for (const auto &e : r->edges)
    maxl = std::max(maxl, (double)player_composed_logit(e.move_id, ev.plogits.data()));
  double Z = 0.0;
  for (const auto &e : r->edges)
    Z += std::exp((double)player_composed_logit(e.move_id, ev.plogits.data()) - maxl);
  double psum = 0.0;
  for (const auto &e : r->edges) {
    double expct =
        std::exp((double)player_composed_logit(e.move_id, ev.plogits.data()) - maxl) / Z;
    assert(std::abs((double)e.prior - expct) < 1e-5);
    psum += e.prior;
  }
  assert(std::abs(psum - 1.0) < 1e-4);
}

void test_hierarchical_groups_partition() {
  // Rich lead hand: singles, a pair, a triple -> several trick types -> groups.
  SearchState root{counts({{0, 1}, {1, 1}, {2, 2}, {5, 3}}), 7, {}, kPASS, kUs};
  StubEval ev;
  Search s(root, {}, {1.5f, 400});
  s.run(ev);
  const Node *r = s.root_node();
  assert(!r->terminal && r->expanded);

  // Player groups are a 3-level tree (family -> subgroup -> leaf edges) that
  // partitions the edges exactly once each, with prior_sum aggregating up.
  std::size_t covered = 0;
  std::vector<int> seen_fam;
  for (const auto &g : r->groups) {
    assert(g.idx.empty());  // player families hold subgroups, not direct edges
    assert(std::find(seen_fam.begin(), seen_fam.end(), g.key) == seen_fam.end());
    seen_fam.push_back(g.key);
    float fam_ps = 0.0f;
    std::vector<int> seen_sk;
    for (const auto &sg : g.sub) {
      assert(std::find(seen_sk.begin(), seen_sk.end(), sg.key) == seen_sk.end());
      seen_sk.push_back(sg.key);
      float sg_ps = 0.0f;
      for (int i : sg.idx) { ++covered; sg_ps += r->edges[i].prior; }
      assert(std::abs(sg_ps - sg.prior_sum) < 1e-4);
      fam_ps += sg.prior_sum;
    }
    assert(std::abs(fam_ps - g.prior_sum) < 1e-4);
  }
  assert(covered == r->edges.size());
  assert(r->groups.size() >= 2);  // singles + double + triple at least
}

void test_opp_node_grouping_wellformed() {
  // After we play from a lead, the resulting opp node should be expanded with a
  // valid (collapsed) behavior distribution summing to ~1.
  SearchState root{counts({{0, 1}, {1, 1}, {2, 1}, {7, 1}}), 6, {}, kPASS, kUs};
  StubEval ev;
  Search s(root, {}, {1.5f, 500});
  s.run(ev);
  const Node *opp = nullptr;
  for (const auto &e : s.root_node()->edges)
    if (e.child && e.child->expanded && e.child->st.side == kOpp &&
        !e.child->terminal) { opp = e.child; break; }
  if (opp) {
    assert(!opp->edges.empty());
    float psum = 0.0f;
    auto plausible = compute_possible_moves(opp->st.our_hand, opp->st.discard,
                                            opp->st.opp_size, Move(opp->st.last_move),
                                            /*exclude_bombs=*/false);
    for (const auto &e : opp->edges) {
      psum += e.prior;
      // Each collapsed-class representative is a genuine plausible opp move
      // (sampled from the class), never a fabricated/unsearched move.
      assert(std::find(plausible.begin(), plausible.end(), e.move_id) != plausible.end());
    }
    assert(std::abs(psum - 1.0f) < 1e-3);
    // Collapsing must not increase the edge count beyond the plausible set.
    assert(opp->edges.size() <= plausible.size());
  }
}

void test_leaf_path_tokens() {
  // Every captured leaf's path tokens, replayed from the root state through
  // az_transition, must land exactly on the leaf's feature state — the token
  // stream IS the move stream (forced fused passes appear explicitly).
  SearchState root{counts({{0, 1}, {1, 1}, {2, 2}, {5, 3}}), 7, {}, kPASS, kUs};
  StubEval ev;
  ev.capture = true;
  Search s(root, {}, {1.5f, 300});
  s.run(ev);
  assert(!ev.captured.empty());
  assert(ev.captured.front().path_tokens.empty());  // first eval is the root
  bool saw_player = false, saw_opp = false;
  for (const auto &f : ev.captured) {
    SearchState st = root;
    for (int tok : f.path_tokens) st = az_transition(st, tok);
    assert(st.our_hand == f.hand);
    assert(st.opp_size == f.opp_size);
    assert(hand_size(st.our_hand) == f.our_size);
    assert((st.side == kUs) == f.owner_to_move);
    assert(trick_counts(st.last_move) == f.trick);
    (f.owner_to_move ? saw_player : saw_opp) = true;
  }
  assert(saw_player && saw_opp);  // owner_to_move flips along real descents
}

void test_fused_pass_tokens() {
  // Lead with {3, 4, 5, 2}, opp holds 2 cards, all three aces discarded: after our
  // single '2' the opponent provably cannot respond (no higher single, no bomb
  // possible) -> the transition fuses the forced pass. The edge must be marked
  // fused and any deeper leaf's token stream must contain {single2, kPASS}.
  // (With fewer low cards the root is a proven win and is never searched.)
  SearchState root{counts({{0, 1}, {1, 1}, {2, 1}, {12, 1}}), 2, counts({{11, 3}}), kPASS, kUs};
  StubEval ev;
  ev.capture = true;
  Search s(root, {}, {1.5f, 64});
  s.run(ev);
  const Node *r = s.root_node();
  const Edge *two = nullptr;
  for (const auto &e : r->edges)
    if (e.move_id == kSINGLE_START + 12 && e.child) two = &e;
  assert(two && two->fused_pass);
  bool saw_fused_seq = false;
  for (const auto &f : ev.captured) {
    const auto &t = f.path_tokens;
    for (std::size_t i = 0; i + 1 < t.size(); ++i)
      if (t[i] == kSINGLE_START + 12 && t[i + 1] == kPASS) saw_fused_seq = true;
  }
  assert(saw_fused_seq);
}

void test_play_mode_is_seed_independent() {
  // In play/eval mode (training=false) the opponent representative is the
  // max-probability member — no sampling — so the result must not depend on the
  // seed. (Training mode draws weighted-random and may differ across seeds.)
  SearchState root{counts({{0, 1}, {1, 1}, {2, 1}, {7, 1}}), 6, {}, kPASS, kUs};
  StubEval ev1, ev2;
  Search a(root, {}, {1.5f, 400, /*seed=*/1u, /*training=*/false});
  Search b(root, {}, {1.5f, 400, /*seed=*/9999u, /*training=*/false});
  a.run(ev1);
  b.run(ev2);
  assert(a.best_move() == b.best_move());
  assert(std::abs(a.root_value() - b.root_value()) < 1e-6);
}

// Build the real-history suffix for following `e` from the root: the move plus
// the fused forced pass when the transition fused one.
static std::vector<int> edge_suffix(const Edge &e) {
  std::vector<int> h{e.move_id};
  if (e.fused_pass) h.push_back(kPASS);
  return h;
}

void test_advance_root_reuse() {
  SearchState root{counts({{0, 1}, {1, 1}, {2, 1}}), 4, {}, kPASS, kUs};
  StubEval ev;
  Search s(root, {}, {1.5f, 300});
  s.run(ev);

  // Follow a genuinely-visited edge via its move suffix: the child's visit
  // count must carry over (subtree reuse) and the siblings must be freed.
  const Node *r = s.root_node();
  const Edge *kept = nullptr;
  for (const auto &e : r->edges)
    if (e.child && e.child->N > 0) { kept = &e; break; }
  assert(kept);
  const SearchState visited = kept->child->st;
  const long visited_n = kept->child->N;

  const std::size_t before = s.num_nodes();
  const std::vector<int> suffix = edge_suffix(*kept);  // `kept` is gone after this
  s.advance_root(visited, suffix);
  assert(s.num_nodes() <= before);            // kept subtree reused; rest freed
  assert(s.root_n() == visited_n);            // prior visits preserved
  assert(s.history() == suffix);

  // A history that diverges from every resolved edge discards the whole tree:
  // only a fresh, unvisited root remains.
  SearchState fresh = visited;
  fresh.opp_size = 1;
  std::vector<int> bogus = s.history();
  bogus.push_back(kSINGLE_START + 9);  // a move no tree edge matches
  s.advance_root(fresh, bogus);
  assert(s.root_n() == 0);
  assert(s.num_nodes() == 1);
}

void test_advance_root_gc() {
  // Two distinct singles at lead -> two top-level children whose subtrees are
  // mutually unreachable (a played single can't return to the hand). Re-rooting
  // onto one must free the other (and its exclusive nodes), preserve the kept
  // subtree's visits, recycle freed slots, and leave the search deterministic.
  SearchState root{counts({{0, 1}, {5, 1}}), 8, {}, kPASS, kUs};

  auto run_and_advance = [&](unsigned seed) {
    StubEval ev;
    Search s(root, {}, {1.5f, 300, seed, /*training=*/true});
    s.run(ev);
    const std::size_t before = s.num_nodes();
    const Node *r = s.root_node();
    const Edge *kept = nullptr;
    for (const auto &e : r->edges)
      if (e.child && e.child->N > 0) { kept = &e; break; }
    assert(kept);
    const Node *keep = kept->child;
    const long target_n = keep->N;

    s.advance_root(keep->st, edge_suffix(*kept));
    assert(s.root_node() == keep);             // re-rooted onto the existing node
    assert(s.root_n() == target_n);            // kept subtree's visits preserved
    assert(s.num_nodes() < before);            // sibling subtree freed
    assert(s.free_count() > 0);                // freed slots available for reuse
    assert(s.root_value() >= 0.0f && s.root_value() <= 1.0f);

    s.run(ev);                                 // follow-up search still runs
    return s.best_move();
  };

  assert(run_and_advance(123u) == run_and_advance(123u));  // GC preserves determinism
}

// A game on its own is the 49-49 game of a series: any win or loss ends it.
void test_single_game_is_49_49() {
  const SearchState s{counts({{0, 2}, {5, 1}}), 3, {}, kPASS, kUs};
  assert(s.my_pts == 49 && s.opp_pts == 49);
  SeriesTable t;
  t.loaded = true;
  for (auto &row : t.v) row.fill(0.3f);
  for (int cards = 1; cards <= 16; ++cards)
    assert(series_value_after_win(t, s.my_pts, s.opp_pts, cards) == 1.0f);
  Search search(s, {}, SearchConfig{});
  const LeafRequest r = search.select_leaf();
  assert(r.needs_eval && r.feat.my_pts == 49 && r.feat.opp_pts == 49);
}

void test_series_values() {
  // Monotone synthetic V table (increasing in a, decreasing in b).
  SeriesTable tbl;
  for (int a = 0; a < kSeriesTarget; ++a)
    for (int b = 0; b < kSeriesTarget; ++b)
      tbl.v[a][b] = 0.4f + 0.004f * a - 0.003f * b;
  tbl.loaded = true;
  SearchConfig cfg{1.5f, 64, 0, true};
  cfg.series = &tbl;

  // Forced win: single '2' lead, opp holds 8 cards, scoring p=8. my_pts=10,
  // opp_pts=5 -> winner total 18 < 50 -> root value = V(18, 5).
  SearchState root{counts({{12, 1}}), 8, {}, kPASS, kUs};
  root.my_pts = 10;
  root.opp_pts = 5;
  Search search(root, {}, cfg);
  StubEval ev;
  search.run(ev);
  assert(std::abs(search.root_value() - series_value_after_win(tbl, 10, 5, 8)) <
         1e-5);
  assert(search.best_move() == kSINGLE_START + 12);

  // Series-ending win: opp holds 16 cards (p=50); my_pts=10 -> 60 >= 50 -> 1.0.
  SearchState root2{counts({{12, 1}}), 16, {}, kPASS, kUs};
  root2.my_pts = 10;
  Search s2(root2, {}, cfg);
  StubEval ev2;
  s2.run(ev2);
  assert(std::abs(s2.root_value() - 1.0f) < 1e-6);

  // Opp-wins terminal mirror: opp already emptied (opp_size 0); we hold 7 cards.
  // value(P we win series) = 1 - V_after_win(opp_pts=20, my_pts=5, 7 cards).
  SearchState lost{counts({{0, 4}, {1, 3}}), 0, {}, kPASS, kUs};
  lost.my_pts = 5;
  lost.opp_pts = 20;
  Search s3(lost, {}, cfg);
  float exp_loss = 1.0f - series_value_after_win(tbl, 20, 5, 7);
  assert(std::abs(s3.root_value() - exp_loss) < 1e-5);

  // Legacy path (null series table) keeps 1/0 terminal values.
  SearchState win_legacy{counts({{12, 1}}), 8, {}, kPASS, kUs};
  Search s4(win_legacy, {}, {1.5f, 64});
  StubEval ev4;
  s4.run(ev4);
  assert(std::abs(s4.root_value() - 1.0f) < 1e-6);
}

void test_opp1_series_pin() {
  // No-straight opp1 hand (pair of 5s + single K), opp has 1 card, lead.
  // az_definitive_move pins the series oracle's move (the pair, combos first).
  SearchState s{counts({{2, 2}, {10, 1}}), 1, {}, kPASS, kUs};
  auto m = az_definitive_move(s, /*allow_forced_win=*/false);
  assert(m && *m == opp1_series_move(s.our_hand));
  assert(Move(*m).combination == Move::Combination::kDouble);

  // A straight-holding opp1 hand is NOT pinned by the opp1 oracle (it falls
  // through to search). Hand 3-4-5-6-7 (a straight) plus an isolated J: the
  // straight is not hand-emptying (J left over) and there is no other definitive
  // move, so with allow_forced_win=false az_definitive_move returns none.
  SearchState st{counts({{0, 1}, {1, 1}, {2, 1}, {3, 1}, {4, 1}, {8, 1}}), 1,
                 {}, kPASS, kUs};
  assert(hand_has_straight_lead(st.our_hand));
  auto m2 = az_definitive_move(st, /*allow_forced_win=*/false);
  assert(!m2);
}

// A table that rises with our points and falls with theirs.
SeriesTable monotone_table() {
  SeriesTable t;
  for (int a = 0; a < kSeriesTarget; ++a)
    for (int b = 0; b < kSeriesTarget; ++b)
      t.v[a][b] = 0.05f + 0.9f * (float)(a + 60) / (float)(a + b + 115);
  t.loaded = true;
  return t;
}

// Series: a search may stop at a proven win only if it wins by the most possible.
void test_series_proven_win_is_the_best_win() {
  const SeriesTable t = monotone_table();
  std::mt19937 rng(5);
  int stopped = 0, held_back = 0;
  for (int i = 0; i < 6000; ++i) {
    std::vector<int> deck;
    for (int r = 0; r < 13; ++r)
      for (int k = 0; k < max_cards_in_deck_for_rank(r); ++k) deck.push_back(r);
    std::shuffle(deck.begin(), deck.end(), rng);
    SearchState s{};
    const int ours = 2 + i % 7, opp = 2 + (i / 7) % 8;
    for (int k = 0; k < ours; ++k) ++s.our_hand[deck[k]];
    for (int k = ours; k < (int)deck.size() - opp - i % 12; ++k) ++s.discard[deck[k]];
    s.opp_size = opp, s.last_move = kPASS, s.side = kUs;
    s.my_pts = 20, s.opp_pts = 25;
    SearchConfig single{1.5f, 16}, series{1.5f, 16};
    single.depth2 = series.depth2 = true;
    series.series = &t;
    Search a(s, {}, single), b(s, {}, series);
    a.finalize(nullptr);
    b.finalize(nullptr);
    const float most = series_value_after_win(t, 20, 25, opp);
    if (b.root_node()->forced_win_move != -1) {
      ++stopped;
      assert(b.root_value() == most);
      assert(a.root_node()->forced_win_move != -1);
    } else if (a.root_node()->forced_win_move != -1) {
      ++held_back;
    }
    const auto d = az_definitive_move(s, true, /*series=*/true);
    if (d) assert(b.root_node()->forced_win_move != -1);
  }
  assert(stopped > 100 && held_back > 20);
}

// Answers opponent nodes with fixed logits and per-move values.
struct OppEval : Evaluator {
  NetEval e;
  NetEval eval(const EvalFeatures &) override { return e; }
};

// The opponent holds 5 cards and can bomb 3333 bare (we then go out with AAA) or with a
// kicker (they go out). The two must not share one representative.
void test_terminal_bomb_is_its_own_edge() {
  auto discard = counts({{1, 2}, {2, 2}, {3, 2}, {4, 2}, {5, 2}, {6, 2}, {7, 2},
                         {8, 2}, {9, 4}, {10, 4}});
  SearchState root{counts({{11, 3}}), 5, discard, kDOUBLE_START + 10, kOpp};
  const int bare = encodeMove(Move(Move::Combination::kBomb, 3));
  for (bool training : {false, true})
    for (unsigned seed = 0; seed < 8; ++seed) {
      OppEval ev;
      ev.e.behavior.fill(-100.0f);
      ev.e.behavior[bare] = std::log(0.4f);
      for (int k = 1; k <= 3; ++k) ev.e.behavior[bare + k] = std::log(0.2f);
      for (int k = 0; k <= 3; ++k) {
        assert(Move(bare + k).combination == Move::Combination::kBomb);
        assert(MOVE_TO_CARDS[bare + k][0] == 4);
        assert(MOVE_TO_CARDS[bare + k][13] == (k ? 5 : 4));
      }
      Search s(root, {}, {1.5f, 200, seed, training});
      s.run(ev);
      assert(std::abs(s.root_value() - 0.4f) < 1e-4);
    }
}

// We hold a 3 under our own ace; the opponent has one card. A 2 beats us at once, a pass lets
// us go out. The net's value for the 2 is wrong on purpose and must never be used.
void test_opp_winning_reply_is_a_loss_before_any_visit() {
  SearchState root{counts({{0, 1}}), 1,
                   counts({{1, 3}, {2, 3}, {3, 3}, {4, 3}, {5, 3}, {6, 3}, {7, 3},
                           {8, 3}, {9, 3}, {10, 2}, {11, 1}}),
                   kSINGLE_START + 11, kOpp};
  OppEval ev;
  ev.e.behavior.fill(-100.0f);
  ev.e.behavior[kPASS] = std::log(0.75f);
  ev.e.behavior[kSINGLE_START + 12] = std::log(0.25f);
  ev.e.qa.fill(0.8f);
  ev.e.qa[kPASS] = 1.0f;
  for (int sims : {1, 2, 200}) {
    Search s(root, {}, {1.5f, sims, 0, true});
    s.run(ev);
    assert(std::abs(s.root_value() - 0.75f) < 1e-4);
  }
}

// Several long straights share one output. Together they get that output's probability once,
// however many of them the unseen cards allow.
void test_shared_slot_counts_once() {
  SearchState root{counts({{8, 4}, {9, 4}, {10, 4}, {11, 3}, {12, 1}}), 16, {}, kPASS, kOpp};
  OppEval ev;
  ev.e.behavior.fill(-100.0f);
  ev.e.behavior[kSINGLE_START] = ev.e.behavior[kTS5Slot] = 0.0f;
  Search s(root, {}, {1.5f, 1, 0, true});
  s.run(ev);
  float single = 0, straights = 0;
  for (const auto &e : s.root_node()->edges) {
    if (az_opp_head_index(e.move_id) == kTS5Slot) straights += e.prior;
    if (MOVE_TO_CARDS[e.move_id][13] == 1) single += e.prior;
  }
  assert(std::abs(single - 0.5f) < 1e-4 && std::abs(straights - 0.5f) < 1e-4);
}

// An unbeatable move is known to be one before the search has visited it.
void test_forces_pass() {
  SearchState st{counts({{0, 2}, {12, 1}}), 3, {}, kPASS, kUs};
  for (int r = 0; r < 12; ++r) st.discard[r] = r < 11 ? 3 : 2;  // no opponent bomb left
  st.discard[0] = 1;
  assert(forces_pass(st, kSINGLE_START + 12));
  assert(!forces_pass(st, kSINGLE_START));
  SearchState reply = st;
  reply.last_move = kSINGLE_START;
  assert(!forces_pass(reply, kPASS));
}

// Made-up but fixed answers that differ for every line, with uneven reply odds.
struct HashEval : Evaluator {
  int calls = 0;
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
    ++calls;
    NetEval e;
    const std::size_t h = line(f);
    e.value = unit(h);
    e.qa.fill(unit(h + 1));
    for (int i = 0; i < AZ_OPP_HEAD_DIM; ++i) e.behavior[i] = 4.0f * unit(h + 100 + (std::size_t)i);
    for (int i = 0; i < AZ_PLAYER_HEAD_DIM; ++i) e.policy[i] = 3.0f * unit(h + 1000 + (std::size_t)i);
    return e;
  }
};

EvalFeatures line_features(const SearchState &s, std::vector<int> path) {
  EvalFeatures f{};
  f.opp_size = s.opp_size;
  f.our_size = hand_size(s.our_hand);
  f.owner_to_move = s.side == kUs;
  f.path_tokens = std::move(path);
  return f;
}

// P(reply) and each reply, written separately from the search.
std::vector<std::pair<int, double>> reply_odds(const SearchState &s, const NetEval &e) {
  auto poss = compute_possible_moves(s.our_hand, s.discard, s.opp_size, Move(s.last_move), false);
  std::array<int, AZ_OPP_HEAD_DIM> sharing{};
  for (int m : poss) ++sharing[az_opp_head_index(m)];
  double sum = 0.0;
  std::vector<std::pair<int, double>> out;
  for (int m : poss) {
    const int k = az_opp_head_index(m);
    out.push_back({m, std::exp((double)e.behavior[k]) / sharing[k]});
    sum += out.back().second;
  }
  for (auto &o : out) o.second /= sum;
  return out;
}

double leaf_value(const SearchState &s, const std::vector<int> &path, HashEval &ev) {
  if (hand_size(s.our_hand) == 0) return 1.0;
  if (s.opp_size == 0) return 0.0;
  int fm;
  if (s.side == kUs && az_is_forced_win(s, fm)) return 1.0;  // proven: no net needed
  const NetEval e = ev.eval(line_features(s, path));
  if (s.side == kUs) return e.value;
  double v = 0.0;
  for (auto [m, p] : reply_odds(s, e))
    v += p * (MOVE_TO_CARDS[m][13] == s.opp_size ? 0.0 : (double)e.qa[0]);
  return v;
}

double two_ply_value(const SearchState &root, int move, HashEval &ev) {
  const SearchState raw = az_transition(root, move);
  SearchState s = raw;
  normalize_forced_pass(s);
  std::vector<int> path{move};
  if (s.side != raw.side) path.push_back(kPASS);
  if (s.side == kUs || hand_size(s.our_hand) == 0) return leaf_value(s, path, ev);
  double v = 0.0;
  for (auto [m, p] : reply_odds(s, ev.eval(line_features(s, path)))) {
    const SearchState raw2 = az_transition(s, m);
    SearchState s2 = raw2;
    normalize_forced_pass(s2);
    std::vector<int> path2 = path;
    path2.push_back(m);
    if (s2.side != raw2.side) path2.push_back(kPASS);
    v += p * leaf_value(s2, path2, ev);
  }
  return v;
}

// Random positions: leads and answers to a single.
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

// ucb_c: the second phase may finish paused moves; the move played is still finished.
void test_ucb_phase2() {
  std::mt19937 rng(17);
  long done_plain = 0, done_ucb = 0;
  int checked = 0;
  for (int i = 0; i < 80; ++i) {
    const SearchState root = random_position(rng);
    if (compute_legal_moves(root.our_hand, Move(root.last_move)).size() < 2 ||
        az_definitive_move(root, true)) continue;
    for (float c : {0.0f, 0.1f}) {
      HashEval ev;
      SearchConfig cfg{1.5f, 300, 0, false};
      cfg.depth2 = cfg.blocks = cfg.broad = true;
      cfg.ucb_c = c;
      Search s(root, {}, cfg);
      s.run(ev);
      if (s.root_node()->forced_win_move != -1) break;
      int finished = 0;
      const Edge *played = nullptr;
      for (const Edge &e : s.root_node()->edges) {
        if (s.is_finished(e)) ++finished;
        if (e.move_id == s.best_move()) played = &e;
      }
      assert(played && s.is_finished(*played));
      (c > 0.0f ? done_ucb : done_plain) += finished;
      if (c > 0.0f) ++checked;
    }
  }
  assert(checked > 30 && done_ucb > done_plain);
}

// root_visits(tau): a sharper tau keeps the order and gives the top move more.
void test_root_visits_tau() {
  std::mt19937 rng(13);
  int checked = 0;
  for (int i = 0; i < 60; ++i) {
    const SearchState root = random_position(rng);
    if (compute_legal_moves(root.our_hand, Move(root.last_move)).size() < 2 ||
        az_definitive_move(root, true)) continue;
    HashEval ev;
    SearchConfig cfg{1.5f, 200, 0, false};
    cfg.depth2 = cfg.blocks = cfg.broad = true;
    Search s(root, {}, cfg);
    s.run(ev);
    const auto wide = s.root_visits(), same = s.root_visits(cfg.tau), sharp = s.root_visits(0.015f);
    assert(wide == same);
    if (wide.size() < 2) continue;
    auto top_share = [](const std::vector<std::pair<int, long>> &v) {
      long sum = 0, top = 0;
      for (auto &[m, c] : v) { sum += c; top = std::max(top, c); }
      return (double)top / (double)sum;
    };
    assert(top_share(sharp) >= top_share(wide) - 1e-9);
    ++checked;
  }
  assert(checked > 20);
}

// tie_margin: among finished root moves within the margin of the best, the likeliest.
void test_tie_margin() {
  std::mt19937 rng(11);
  int checked = 0, changed = 0;
  for (int i = 0; i < 100; ++i) {
    const SearchState root = random_position(rng);
    if (compute_legal_moves(root.our_hand, Move(root.last_move)).size() < 2 ||
        az_definitive_move(root, true)) continue;
    for (float margin : {0.0f, 0.05f}) {
      HashEval ev;
      SearchConfig cfg{1.5f, 200, 0, false};
      cfg.depth2 = cfg.blocks = cfg.broad = true;
      cfg.tie_margin = margin;
      Search s(root, {}, cfg);
      s.run(ev);
      if (s.root_node()->forced_win_move != -1) break;
      float best = -1.0f;
      for (const Edge &e : s.root_node()->edges)
        if (s.is_finished(e)) best = std::max(best, e.child->value);
      const Edge *want = nullptr;
      for (const Edge &e : s.root_node()->edges)
        if (s.is_finished(e) && e.child->value >= best - margin &&
            (!want || (margin > 0.0f ? e.prior > want->prior
                                     : e.child->value > want->child->value ||
                                       (e.child->value == want->child->value && e.prior > want->prior))))
          want = &e;
      if (!want) break;
      assert(s.best_move() == want->move_id);
      ++checked;
      if (margin > 0.0f && want->child->value < best) ++changed;
    }
  }
  assert(checked > 50 && changed > 0);
}

// The first phase must find the move that checking every reply finds, for less work.
void test_depth2_matches_brute_force(bool blocks) {
  std::mt19937 rng(5);
  int tested = 0;
  long pruned = 0, full = 0, skipped = 0;
  while (tested < 300) {
    const SearchState root = random_position(rng);
    const auto legal = compute_legal_moves(root.our_hand, Move(root.last_move));
    if (legal.size() < 2 || az_definitive_move(root, true)) continue;
    ++tested;
    HashEval slow, fast;
    double best = -1.0;
    int best_move = -1;
    std::map<int, double> value_of;
    for (int m : legal) {
      const double v = value_of[m] = two_ply_value(root, m, slow);
      if (v > best) { best = v; best_move = m; }
    }
    SearchConfig cfg{1.5f, 1, 0, rng() % 2 == 0};  // budget 1: the first phase only
    cfg.depth2 = true;
    cfg.skip_replies = 0.0f;
    cfg.blocks = blocks;
    Search s(root, {}, cfg);
    s.run(fast);
    assert(std::abs(s.root_value() - best) < 1e-4);
    assert(std::abs(value_of.at(s.best_move()) - best) < 1e-4);  // ties: proven wins
    best_move = s.best_move();
    // Skipping 5% of the replies saves looks and moves no value by more than 5%.
    HashEval lazy;
    cfg.skip_replies = 0.05f;
    Search t(root, {}, cfg);
    t.run(lazy);
    assert(std::abs(t.root_value() - best) <= 0.05 + 1e-4);
    skipped += lazy.calls;
    pruned += fast.calls;
    full += slow.calls;
    // The leader has the largest share, and every move keeps one.
    const auto shares = s.root_visits();
    long top = 0, mine = 0;
    for (auto [m, n] : shares) { top = std::max(top, n); if (m == best_move) mine = n; }
    assert(mine == top);
  }
  assert(pruned < full && skipped < pruned);
}

// When the budget runs out with moves still paused, the policy's top share must still be
// the finished move a match plays (audit 2, finding 3: paused modes outranked it).
void test_depth2_paused_never_outranks_leader() {
  std::mt19937 rng(21);
  int tested = 0;
  for (int i = 0; i < 1500; ++i) {
    const SearchState root = random_position(rng);
    if (compute_legal_moves(root.our_hand, Move(root.last_move)).size() < 2 ||
        az_definitive_move(root, true)) continue;
    HashEval ev;
    SearchConfig cfg{1.5f, 200, 0, true};
    cfg.depth2 = cfg.blocks = cfg.broad = true;
    Search s(root, {}, cfg);
    s.run(ev);
    for (float tau : {0.0f, 0.015f}) {
      long top = 0, mine = 0;
      for (auto [m, n] : s.root_visits(tau)) { top = std::max(top, n); if (m == s.best_move()) mine = n; }
      assert(mine == top);
    }
    ++tested;
  }
  assert(tested > 500);
}

// Frontier allocation: stays in budget, keeps values exact expectimax backups, and reaches
// deeper than the replies to root moves; it also survives a re-root.
void test_depth2_frontier(float mid_err) {
  std::mt19937 rng(33);
  int tested = 0, deep = 0;
  for (int i = 0; i < 200; ++i) {
    const SearchState root = random_position(rng);
    if (compute_legal_moves(root.our_hand, Move(root.last_move)).size() < 2 ||
        az_definitive_move(root, true)) continue;
    HashEval ev;
    SearchConfig cfg{1.5f, 400, 0, true};
    cfg.depth2 = cfg.blocks = cfg.broad = true;
    cfg.frontier = 1;
    cfg.mid_err = mid_err;
    Search s(root, {}, cfg);
    s.run(ev);
    if (s.phase1_looks() >= 0 && s.phase1_looks() < 400) assert(ev.calls <= 400 + 32);  // a paused move waking may run over
    long top = 0, mine = 0;
    for (auto [m, n] : s.root_visits()) { top = std::max(top, n); if (m == s.best_move()) mine = n; }
    assert(mine == top);
    std::function<int(const Node *)> depth = [&](const Node *n) {
      int d = 0;
      for (const Edge &e : n->edges) if (e.child && e.child->expanded) d = std::max(d, 1 + depth(e.child));
      return d;
    };
    deep += depth(s.root_node()) >= 4;
    ++tested;
  }
  assert(tested > 50 && deep > tested / 4);
}

// stop_k: stops early on some positions, and then the leader is far ahead of the rest.
void test_depth2_stop_k() {
  std::mt19937 rng(44);
  int tested = 0, early = 0;
  for (int i = 0; i < 200; ++i) {
    const SearchState root = random_position(rng);
    if (compute_legal_moves(root.our_hand, Move(root.last_move)).size() < 2 ||
        az_definitive_move(root, true)) continue;
    HashEval ev;
    SearchConfig cfg{1.5f, 800, 0, true};
    cfg.depth2 = cfg.blocks = cfg.broad = true;
    cfg.stop_k = 1.5f;
    Search s(root, {}, cfg);
    s.run(ev);
    ++tested;
    if (s.looks() < 800 && s.phase1_looks() >= 0 && s.phase1_looks() < 800) {
      ++early;
      const Edge *lead = nullptr;
      for (const Edge &e : s.root_node()->edges) if (e.move_id == s.best_move()) lead = &e;
      assert(lead && s.is_finished(*lead));
      for (const Edge &e : s.root_node()->edges)
        if (&e != lead && e.child && e.child->expanded && s.is_finished(e))
          assert(e.child->value < lead->child->value);
    }
  }
  assert(tested > 50 && early > 0);
}

// The second phase fills the budget exactly, and the tree survives a real move.
void test_depth2_budget_and_reuse(bool blocks, bool broad = false) {
  std::mt19937 rng(9);
  int reused = 0, refreshed = 0;
  for (int i = 0; i < 100; ++i) {
    const SearchState root = random_position(rng);
    if (compute_legal_moves(root.our_hand, Move(root.last_move)).size() < 2 ||
        az_definitive_move(root, true)) continue;
    HashEval ev;
    SearchConfig cfg{1.5f, 400, 0, true};
    cfg.depth2 = true;
    cfg.blocks = blocks;
    cfg.broad = broad;
    Search s(root, {}, cfg);
    s.run(ev);
    assert(s.looks() >= ev.calls);
    {  // the policy's top share is the move a match plays (paused moves capped)
      long top = 0, mine = 0;
      for (auto [m, n] : s.root_visits()) { top = std::max(top, n); if (m == s.best_move()) mine = n; }
      assert(mine == top);
    }
    if (s.phase1_looks() >= 0 && s.phase1_looks() < 400)
      assert(ev.calls <= 400 + (broad ? 60 : 0));  // the last group may run over
    const int mv = s.best_move();
    const Node *child = nullptr;
    for (const Edge &e : s.root_node()->edges) if (e.move_id == mv) child = e.child;
    if (!child || child->terminal || child->st.side == kUs) continue;
    for (const Edge &e : child->edges) {
      if (!e.child || e.child->terminal || e.child->st.side != kUs || e.child->edges.size() < 2) continue;
      const SearchState next = e.child->st;
      const std::size_t nodes = s.num_nodes();
      std::vector<int> hist{mv, e.move_id};
      if (e.fused_pass) hist.push_back(kPASS);
      s.advance_root(next, hist);
      assert(s.num_nodes() < nodes);
      if (broad && !s.root_node()->edges.empty()) {  // looking again keeps what hangs below
        auto below = [&] {
          std::vector<std::pair<int, int>> v;
          for (const Edge &c : s.root_node()->edges)
            if (c.child) for (const Edge &x : c.child->edges) if (x.child) v.push_back({c.move_id, x.move_id});
          std::sort(v.begin(), v.end());
          return v;
        };
        const auto had = below();
        bool missing = false;
        for (const Edge &c : s.root_node()->edges) missing |= c.child && c.child->no_replies;
        const auto asked = s.select_looks();
        HashEval again;
        std::vector<NetEval> answers;
        for (const EvalFeatures &f : asked) answers.push_back(again.eval(f));
        if (!asked.empty()) s.apply_looks(answers);
        const auto has = below();
        if (missing) assert(std::includes(has.begin(), has.end(), had.begin(), had.end()));
        refreshed += missing && !had.empty();
      }
      HashEval ev2;
      s.run(ev2);
      const Node *r = s.root_node();
      for (const Edge &c : r->edges)
        if (c.child && c.child->expanded && c.child->st.side == kOpp && !c.child->terminal) {
          double p = 0.0;
          for (const Edge &x : c.child->edges) p += x.prior;
          assert(std::abs(p - 1.0) < 1e-3);  // nothing lost by unmerging
          assert(!c.child->no_replies);
          assert(c.child->edges.size() ==
                 compute_possible_moves(c.child->st.our_hand, c.child->st.discard, c.child->st.opp_size,
                                        Move(c.child->st.last_move), false).size());
        }
      ++reused;
      break;
    }
  }
  assert(reused > 20 && (refreshed > 5) == broad);
}

// What is asked for together hangs from one position: the lines agree except for each
// one's own last move and the pass it may force. Only the heads of the side to move may
// be read. With `broad`, all our likely moves below the root are asked for at once.
void test_group_requests(bool broad) {
  std::mt19937 rng(21);
  int groups = 0, passes = 0, opened = 0;
  for (int i = 0; i < 200; ++i) {
    const SearchState root = random_position(rng);
    if (compute_legal_moves(root.our_hand, Move(root.last_move)).size() < 2 ||
        az_definitive_move(root, true)) continue;
    HashEval ev;
    SearchConfig cfg{1.5f, broad ? 300 : 1, 0, false};
    cfg.depth2 = cfg.blocks = true;
    cfg.broad = broad;
    cfg.skip_moves = 0.0f;
    Search s(root, {}, cfg);
    for (int n = 0; s.wants_more(n);) {
      const auto asked = s.select_looks();
      n += std::max(1, (int)asked.size());
      assert(s.looks() == n);
      if (asked.empty()) continue;
      auto shared = [](const EvalFeatures &f) {
        return std::vector<int>(f.path_tokens.begin(), f.path_tokens.end() - f.own_tokens);
      };
      std::vector<NetEval> answers;
      for (const EvalFeatures &f : asked) {
        assert(asked.size() == 1 || f.own_tokens > 0);
        assert(shared(f) == shared(asked[0]));
        if (f.own_tokens == 2) { assert(f.path_tokens.back() == kPASS); ++passes; }
        answers.push_back(ev.eval(f));
        if (!f.own_tokens) continue;
        if (f.owner_to_move) { answers.back().qa.fill(NAN); answers.back().behavior.fill(NAN); }
        else { answers.back().value = NAN; answers.back().policy.fill(NAN); }
      }
      groups += asked.size() > 1;
      s.apply_looks(answers);
      assert(s.root_value() >= 0.0f && s.root_value() <= 1.0f);
    }
    // Every node is worth what its children say, and opened ones have all of them.
    std::function<void(const Node *)> check = [&](const Node *n) {
      if (!n->expanded || n->terminal) return;
      double avg = 0.0, best = -1.0;
      for (const Edge &e : n->edges) {
        const bool seen = e.child && e.child->expanded;
        if (n->opened) assert(seen);
        avg += e.prior * (seen ? e.child->value : e.move_value);
        if (seen) best = std::max(best, (double)e.child->value);
        if (e.child) check(e.child);
      }
      opened += n->opened;
      if (n == s.root_node()) return;
      const double want = n->st.side == kOpp ? avg : best >= 0.0 ? best : n->nn_value;
      assert(std::abs(n->value - want) < 1e-4);
    };
    check(s.root_node());
  }
  assert(groups > 100 && passes > 0 && (opened > 1000) == broad);
}

// line_cut: once the search settles, every line of enough probability below the moves
// still in the running has been looked at, with all our likely moves, and values add up.
void test_line_cut() {
  std::mt19937 rng(31);
  int settled = 0, lines = 0, deep = 0;
  for (int i = 0; i < 200; ++i) {
    const SearchState root = random_position(rng);
    if (compute_legal_moves(root.our_hand, Move(root.last_move)).size() < 2 ||
        az_definitive_move(root, true)) continue;
    HashEval ev;
    SearchConfig cfg{1.5f, 20000, 0, false};
    cfg.depth2 = cfg.blocks = true;
    cfg.line_cut = 0.05f;
    cfg.skip_replies = 0.0f;
    cfg.move_cut = 0.1f;
    Search s(root, {}, cfg);
    s.run(ev);
    if (s.looks() >= cfg.sims) continue;
    ++settled;
    const Node *r = s.root_node();
    std::vector<const Node *> close;
    for (const Edge &e : r->edges) {
      if (!e.child || !e.child->expanded || e.child->value < r->value - cfg.contender_gap) continue;
      bool paused = false;  // by the first phase: not followed
      if (!e.child->terminal && e.child->st.side == kOpp)
        for (const Edge &x : e.child->edges)
          paused |= !(x.child && x.child->expanded) && MOVE_TO_CARDS[x.move_id][13] != e.child->st.opp_size;
      if (!paused) close.push_back(e.child);
    }
    std::function<void(const Node *, double, int, bool)> check = [&](const Node *n, double w, int d, bool full) {
      if (n->terminal) return;
      assert(n->expanded);
      double avg = 0.0, best = -1.0;
      float top = 0.0f;
      for (const Edge &e : n->edges) top = std::max(top, e.prior);
      for (const Edge &e : n->edges) {
        const bool seen = e.child && e.child->expanded, us = n->st.side == kUs;
        const double next = us ? w : w * e.prior;
        const bool must = full && (us ? e.prior >= std::min(cfg.move_cut, top) : next >= cfg.line_cut) &&
                          (us || MOVE_TO_CARDS[e.move_id][13] != n->st.opp_size);
        if (must) { assert(seen); ++lines; deep += d >= 4; }
        avg += e.prior * (seen ? e.child->value : e.move_value);
        if (seen) best = std::max(best, (double)e.child->value);
        if (seen) check(e.child, next, d + 1, must);
      }
      const double want = n->st.side == kOpp ? avg : best >= 0.0 ? best : n->nn_value;
      assert(std::abs(n->value - want) < 1e-4);
    };
    for (const Node *c : close) check(c, 1.0, 1, close.size() > 1);
  }
  assert(settled > 50 && lines > 1000 && deep > 100);
}

}  // namespace

void run_az_search_tests() {
  test_tie_margin();
  test_root_visits_tau();
  test_ucb_phase2();
  for (bool blocks : {false, true}) {
    test_depth2_matches_brute_force(blocks);
    test_depth2_budget_and_reuse(blocks);
  }
  test_depth2_budget_and_reuse(true, true);
  test_depth2_paused_never_outranks_leader();
  test_depth2_frontier(1.0f);
  test_depth2_frontier(2.0f);
  test_depth2_stop_k();
  test_group_requests(false);
  test_group_requests(true);
  test_line_cut();
  test_head_dims();
  test_opp_index_mapping();
  test_player_factored_head();
  test_collapsed_groups_structural();
  test_transition();
  test_forced_win();
  test_search_invariants_and_determinism();
  test_expectimax_backup();
  test_tree_node_bound();
  test_tablebase_oracle();
  test_forced_win_extension();
    test_proven_wins_hold();
  test_forced_move_expansion();
  test_player_composed_prior();
  test_hierarchical_groups_partition();
  test_opp_node_grouping_wellformed();
  test_leaf_path_tokens();
  test_fused_pass_tokens();
  test_play_mode_is_seed_independent();
  test_advance_root_reuse();
  test_advance_root_gc();
  test_series_values();
  test_single_game_is_49_49();
  test_opp1_series_pin();
  test_series_proven_win_is_the_best_win();
  test_terminal_bomb_is_its_own_edge();
  test_opp_winning_reply_is_a_loss_before_any_visit();
  test_shared_slot_counts_once();
  test_forces_pass();
}
