#include "az_search.h"

#include "considered_moves.h"
#include "features.h"
#include "opp1_solver.h"
#include "series.h"
#include "typed_search/move_grouping.h"

#include <algorithm>
#include <cmath>
#include <map>

namespace az_search {

int hand_size(const std::array<int, 13> &h) {
  int s = 0;
  for (int c : h) s += c;
  return s;
}

// ---------------------------------------------------------------------------
// Transition + key
// ---------------------------------------------------------------------------

SearchState az_transition(const SearchState &s, int move_id) {
  SearchState ns = s;
  const int mover = s.side;
  if (move_id == kPASS) {
    // Trick ends; the player who played the last move (the other side) wins it
    // and leads the next trick. Hands/discard unchanged.
    ns.side = 1 - mover;
    ns.last_move = kPASS;
    return ns;
  }
  const auto &cost = MOVE_TO_CARDS[move_id];
  for (int r = 0; r < 13; ++r) ns.discard[r] += cost[r];
  if (mover == kUs)
    for (int r = 0; r < 13; ++r) ns.our_hand[r] -= cost[r];
  else
    ns.opp_size -= cost[13];
  ns.last_move = move_id;
  ns.side = 1 - mover;
  return ns;
}

// If the side to move at a response position has no legal non-pass play, the
// pass is forced (not a decision) — collapse it into the post-pass lead node for
// the trick winner. Loops in the (rare) chained case.
void normalize_forced_pass(SearchState &s) {
  for (;;) {
    if (s.last_move == kPASS) return;            // lead position: must play
    if (hand_size(s.our_hand) == 0 || s.opp_size == 0) return;  // terminal

    bool has_play;
    const Move last(s.last_move);
    if (s.side == kUs) {
      auto legal = compute_legal_moves(s.our_hand, last);
      has_play = std::any_of(legal.begin(), legal.end(),
                             [](int m) { return m != kPASS; });
    } else {
      auto poss = compute_possible_moves(s.our_hand, s.discard, s.opp_size, last,
                                         /*exclude_bombs=*/false);
      has_play = std::any_of(poss.begin(), poss.end(),
                             [](int m) { return m != kPASS; });
    }
    if (has_play) return;
    // Forced pass: trick winner (other side) leads.
    s.side = 1 - s.side;
    s.last_move = kPASS;
  }
}

bool forces_pass(const SearchState &s, int move_id) {
  const SearchState raw = az_transition(s, move_id);
  SearchState cs = raw;
  normalize_forced_pass(cs);
  return cs.side != raw.side;
}

// ---------------------------------------------------------------------------
// Tablebase / forced-win oracle (mirrors core tablebase_peek, on SearchState).
// ---------------------------------------------------------------------------

// opp-has-1-card endgame line (lead position only). Returns a move id or none.
// Series-optimal greedy shed (series.h:opp1_series_move), valid only when the
// hand has no legal straight lead — straight-holding hands fall through to
// ordinary search. (The old straight-prefix tablebase optimised for winning,
// not for minimising our remaining cards when losing, so it is no longer used.)
// A series takes a line (leading or answering) only if it dominates every other;
// otherwise the search decides, with the margin in its values.
static std::optional<int> opp1_move(const SearchState &s, bool series) {
  if (s.opp_size != 1) return std::nullopt;
  if (series) {
    const auto om = opp_max_counts(s.our_hand, s.discard);
    opp1::Belief possible{};
    for (int r = 0; r < 13; ++r) possible[r] = om[r] > 0 ? 1.0 : 0.0;
    const int m = opp1::solve_dominant(s.our_hand, s.last_move, possible);
    if (m < 0) return std::nullopt;
    return m;
  }
  if (s.last_move != kPASS) return std::nullopt;
  if (hand_has_straight_lead(s.our_hand)) return std::nullopt;
  return opp1_series_move(s.our_hand);
}

ForcedWin az_proven_win(const SearchState &s, int beatable) {
  if (s.side != kUs) return {};  // proves only our own wins
  return prove_forced_win(s.our_hand, s.discard, s.opp_size, s.last_move, beatable);
}

bool az_is_forced_win(const SearchState &s, int &first_move) {
  const ForcedWin w = az_proven_win(s);
  if (w.move < 0) return false;
  first_move = w.move;
  return true;
}

std::optional<int> az_definitive_move(const SearchState &s, bool allow_forced_win,
                                      bool series) {
  const int our_size = hand_size(s.our_hand);
  // Hand-emptying move wins outright.
  for (int mid : compute_legal_moves(s.our_hand, Move(s.last_move)))
    if (mid != kPASS && MOVE_TO_CARDS[mid][13] == our_size) return mid;
  if (auto m = opp1_move(s, series)) return m;
  if (allow_forced_win) {
    const ForcedWin w = az_proven_win(s, series ? 0 : 1);  // as in Search
    if (w.move >= 0) return w.move;
  }
  return std::nullopt;
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

Search::Search(const SearchState &root_state, std::vector<int> history,
               const SearchConfig &cfg)
    : cfg_(cfg), rng_(cfg.seed), history_(std::move(history)) {
  if (cfg_.series) {
    // Series: stop only at a win where they can do nothing but pass (they keep every card,
    // so no line wins by more). No early stop either: its spread is for values from 0 to 1.
    cfg_.proof_beatable = 0;
    cfg_.stop_k = 0.0f;
    cfg_.frontier = 0;
    double win = 0, loss = 0;
    for (int k = 1; k <= 16; ++k) {
      win += series_value_after_win(*cfg_.series, root_state.my_pts, root_state.opp_pts, k) / 16;
      loss += (1.0 - series_value_after_win(*cfg_.series, root_state.opp_pts, root_state.my_pts, k)) / 16;
    }
    stake_ = std::max(0.02f, (float)(win - loss));  // points do not change within a game
  }
  root_ = alloc_node(root_state);
  finalize_terminal(root_);
}

// Reuse a freed slot when available (the deque never relocates, so addresses
// stay stable for any still-live pointers); otherwise grow the arena.
Node *Search::alloc_node(const SearchState &s) {
  Node *n;
  if (!free_list_.empty()) {
    n = free_list_.back();
    free_list_.pop_back();
    *n = Node{};
  } else {
    arena_.push_back(Node{});
    n = &arena_.back();
  }
  n->st = s;
  ++live_nodes_;
  return n;
}

float Search::win_value(const SearchState &s) const {
  if (!cfg_.series) return 1.0f;
  // Root player wins; opponent is the loser holding s.opp_size cards.
  return series_value_after_win(*cfg_.series, s.my_pts, s.opp_pts, s.opp_size);
}

float Search::loss_value(const SearchState &s) const {
  if (!cfg_.series) return 0.0f;
  // Opponent wins; root player is the loser holding hand_size(our_hand) cards.
  // P(root wins series) = 1 - P(opponent wins series after their win).
  return 1.0f - series_value_after_win(*cfg_.series, s.opp_pts, s.my_pts,
                                       hand_size(s.our_hand));
}

void Search::finalize_terminal(Node *n) {
  if (hand_size(n->st.our_hand) == 0) {
    n->terminal = true; n->expanded = true;
    n->nn_value = n->value = win_value(n->st);
  } else if (n->st.opp_size == 0) {
    n->terminal = true; n->expanded = true;
    n->nn_value = n->value = loss_value(n->st);
  } else if (n->st.side == kUs) {
    // A proven win (prove_forced_win) needs no net and no search, wherever it is
    // in the tree. Its value is the win with the fewest cards they can keep.
    const int k = hand_size(n->st.our_hand) <= cfg_.proof_hand ? cfg_.proof_beatable : 0;
    const ForcedWin w = az_proven_win(n->st, k);
    if (w.move >= 0) {
      SearchState end = n->st;
      end.opp_size = (std::int8_t)w.opp_left;  // what they can be held to
      n->terminal = true; n->expanded = true; n->forced_win_move = w.move;
      n->nn_value = n->value = win_value(end);
    }
  }
}

void Search::expand_player(Node *n, const float *logits) {
  const int our_size = hand_size(n->st.our_hand);
  auto legal = compute_legal_moves(n->st.our_hand, Move(n->st.last_move));

  // Auto-win: any move that empties our hand wins outright (subsumes DS8, which
  // is never a policy choice). Prefer the largest such move, lowest id.
  int win = -1, win_cards = -1;
  for (int m : legal) {
    if (m == kPASS) continue;
    int c = MOVE_TO_CARDS[m][13];
    if (c == our_size && c > win_cards) { win = m; win_cards = c; }
  }
  if (win != -1) {
    n->terminal = true; n->forced_win_move = win;
    // All hand-emptying moves leave the opponent at the same opp_size, so the
    // series value is identical regardless of which one we pick.
    n->nn_value = n->value = win_value(n->st);
    return;
  }

  // Tablebase (opp-has-1-card) in-tree fix: pin the move without searching the
  // choice, but still evaluate the resulting leaf so a value propagates up.
  // (Cheap lookup; the general forced-win search is reserved for the root.)
  if (auto tb = opp1_move(n->st, cfg_.series != nullptr)) {
    n->edges.push_back(Edge{*tb, 1.0f, nullptr});
    return;
  }

  // Factored / hierarchical policy prior: each concrete legal move's logit is
  // the SUM of its path components (family -> rank/high -> aux/low, see
  // considered_moves.h); softmax over the legal concrete set. This masked
  // softmax over composed logits is mathematically the nested softmax
  // P(family)*P(rank|family)*P(aux|family,rank). One edge per concrete move.
  float maxl = -1e30f;
  for (int m : legal) maxl = std::max(maxl, player_composed_logit(m, logits));
  float sum = 0.0f;
  n->edges.reserve(legal.size());
  for (int m : legal) {
    float e = std::exp(player_composed_logit(m, logits) - maxl);
    n->edges.push_back(Edge{m, e, nullptr});
    sum += e;
  }
  if (sum > 0.0f)
    for (auto &e : n->edges) e.prior /= sum;
}

void Search::expand_opp(Node *n, const float *move_value, const float *logits,
                        bool keep_replies) {
  auto poss = compute_possible_moves(n->st.our_hand, n->st.discard, n->st.opp_size,
                                     Move(n->st.last_move), /*exclude_bombs=*/false);
  // Behavior priors over the plausible set (masked softmax via the opp head). Training counts
  // each output once, so moves sharing one (the long straights) split its probability.
  std::array<int, AZ_OPP_HEAD_DIM> sharing{};
  for (int m : poss) ++sharing[az_opp_head_index(m)];
  std::vector<float> probs;
  probs.reserve(poss.size());
  float maxl = -1e30f;
  for (int m : poss) maxl = std::max(maxl, logits[az_opp_head_index(m)]);
  float sum = 0.0f;
  for (int m : poss) {
    const int k = az_opp_head_index(m);
    float e = std::exp(logits[k] - maxl) / (float)sharing[k];
    probs.push_back(e);
    sum += e;
  }
  if (sum > 0)
    for (float &p : probs) p /= sum;

  if (cfg_.depth2 && keep_replies) {
    n->replies.reserve(poss.size());
    for (std::size_t i = 0; i < poss.size(); ++i)
      n->replies.push_back({poss[i], probs[i],
                            MOVE_TO_CARDS[poss[i]][13] == n->st.opp_size
                                ? loss_value(n->st)
                                : move_value[az_opp_head_index(poss[i])]});
  }
  if (n->no_replies) {  // looked at before: only the replies were missing
    n->no_replies = false;
    unmerge(n);
    return;
  }
  n->no_replies = cfg_.depth2 && !keep_replies;

  // Collapse response-equivalent opponent moves (full houses by triple rank,
  // bombs by rank and whether they end the game, in-range same-type merges) into one edge each. The whole
  // class is treated as a single move with the summed class probability; the
  // representative is chosen ONCE and fixed for the rest of the search — we only
  // ever search that member and forget the others (a later turn that plays a
  // different member starts fresh). Training self-play draws the representative
  // weighted-random by the within-class probs (exploration); evaluation/play
  // takes the max-probability member (deterministic, strongest line).
  auto classes = typed_search::group_opp_moves(n->st.our_hand, poss, probs, n->st.opp_size,
                                                /*split_sizes=*/cfg_.series != nullptr);
  n->edges.reserve(classes.size());
  for (const auto &c : classes) {
    if (c.moves.empty()) continue;
    float psum = 0.0f;
    for (float p : c.probs) psum += p;
    int rep = c.moves[0];
    if (cfg_.training && psum > 0.0f) {
      std::uniform_real_distribution<float> dist(0.0f, psum);
      const float r = dist(rng_);
      float acc = 0.0f;
      for (std::size_t i = 0; i < c.moves.size(); ++i) {
        acc += c.probs[i];
        if (r <= acc) { rep = c.moves[i]; break; }
      }
    } else if (!cfg_.training) {
      float best_p = -1.0f;
      for (std::size_t i = 0; i < c.moves.size(); ++i)
        if (c.probs[i] > best_p) { best_p = c.probs[i]; rep = c.moves[i]; }
    }
    n->edges.push_back(Edge{rep, psum, nullptr});
  }
  // Per-edge value baseline q_a from the opp net's per-move value head, and the
  // node's leaf value as the prior-weighted mean Sum_a prior(a)*q_a (the
  // control-variate baseline — matches the priors, which is what makes the
  // partial-expansion backup unbiased). Priors already sum to 1 over edges.
  double v = 0.0;
  for (auto &e : n->edges) {
    // Spending their last card wins the game: no estimate needed.
    e.move_value = MOVE_TO_CARDS[e.move_id][13] == n->st.opp_size
                       ? loss_value(n->st)
                       : move_value[az_opp_head_index(e.move_id)];
    v += (double)e.prior * (double)e.move_value;
  }
  n->nn_value = n->value = n->edges.empty() ? 0.5f : (float)v;
}

// Group key for hierarchical selection: trick type, with full houses / bombs
// also split by rank so the within-group choice is the auxiliary card.
static int group_key(int move_id) {
  const Move m(move_id);
  const int combo = static_cast<int>(m.combination);
  if (m.combination == Move::Combination::kFullHouse ||
      m.combination == Move::Combination::kBomb)
    return combo * 32 + m.rank;
  return combo;
}

void Search::build_groups(Node *n) {
  n->groups.clear();
  if (n->st.side != kUs) {
    // Opponent node: flat 2-level grouping by trick type (FH/bombs by rank).
    for (int i = 0; i < (int)n->edges.size(); ++i) {
      const int k = group_key(n->edges[i].move_id);
      EdgeGroup *g = nullptr;
      for (auto &eg : n->groups)
        if (eg.key == k) { g = &eg; break; }
      if (!g) { n->groups.push_back(EdgeGroup{k, {}, {}, 0.0f}); g = &n->groups.back(); }
      g->idx.push_back(i);
      g->prior_sum += n->edges[i].prior;
    }
    return;
  }
  // Player node: factored 3-level tree — Level-1 family, Level-2 subgroup
  // (primary axis: rank / straight high / bomb kicker), Level-3 leaf edges.
  for (int i = 0; i < (int)n->edges.size(); ++i) {
    const int fam = player_family_id(n->edges[i].move_id);
    const int sk = player_subgroup_key(n->edges[i].move_id);
    EdgeGroup *g = nullptr;
    for (auto &eg : n->groups)
      if (eg.key == fam) { g = &eg; break; }
    if (!g) { n->groups.push_back(EdgeGroup{fam, {}, {}, 0.0f}); g = &n->groups.back(); }
    g->prior_sum += n->edges[i].prior;
    EdgeGroup *sg = nullptr;
    for (auto &s : g->sub)
      if (s.key == sk) { sg = &s; break; }
    if (!sg) { g->sub.push_back(EdgeGroup{sk, {}, {}, 0.0f}); sg = &g->sub.back(); }
    sg->prior_sum += n->edges[i].prior;
    sg->idx.push_back(i);
  }
}

// Visit count an edge contributes (0 until its child is created).
static inline long edge_n(const Edge &e) { return e.child ? e.child->N : 0; }

// Opponent node: flat 2-level most-undersampled selection (prob/(visits+1)),
// over response-equivalence classes built by group_opp_moves.
static Edge *select_opp(Node *n) {
  const EdgeGroup *bg = nullptr;
  double bg_score = -1e30;
  for (const auto &g : n->groups) {
    long Ng = 0;
    for (int i : g.idx) Ng += edge_n(n->edges[i]);
    double score = (double)g.prior_sum / (double)(Ng + 1);
    if (score > bg_score) { bg_score = score; bg = &g; }
  }
  Edge *best = nullptr;
  double best_score = -1e30;
  for (int i : bg->idx) {
    Edge &e = n->edges[i];
    double score = (double)e.prior / (double)(edge_n(e) + 1);
    if (score > best_score) { best_score = score; best = &e; }
  }
  return best;
}

// Player node: hierarchical PUCT down the factored tree (family -> subgroup ->
// edge). Each level uses the CONDITIONAL prior (child prior_sum / parent
// prior_sum) and that level's summed visits, so e.g. the aux distribution within
// a full-house rank is a proper softmax over the aux logits that sums to 1.
static Edge *select_player(Node *n, double c_puct) {
  auto childQ = [&](const Edge &e) -> double {
    return (e.child && e.child->expanded) ? (double)e.child->value
                                          : (double)n->value;
  };
  // Level 1: family.
  long Ntot = 0;
  for (const auto &e : n->edges) Ntot += edge_n(e);
  const double sqTot = std::sqrt((double)Ntot + 1.0);
  const EdgeGroup *bg = nullptr;
  double bgs = -1e30;
  for (const auto &g : n->groups) {
    long Ng = 0;
    double Qg = -1.0;
    for (const auto &sg : g.sub)
      for (int i : sg.idx) { Ng += edge_n(n->edges[i]); Qg = std::max(Qg, childQ(n->edges[i])); }
    double score = Qg + c_puct * (double)g.prior_sum * sqTot / (1.0 + (double)Ng);
    if (score > bgs) { bgs = score; bg = &g; }
  }
  // Level 2: subgroup (conditional prior within the family).
  long Ng = 0;
  for (const auto &sg : bg->sub)
    for (int i : sg.idx) Ng += edge_n(n->edges[i]);
  const double sqG = std::sqrt((double)Ng + 1.0);
  const double invBg = bg->prior_sum > 0.0f ? 1.0 / (double)bg->prior_sum : 0.0;
  const EdgeGroup *bsg = nullptr;
  double bsgs = -1e30;
  for (const auto &sg : bg->sub) {
    long Ns = 0;
    double Qs = -1.0;
    for (int i : sg.idx) { Ns += edge_n(n->edges[i]); Qs = std::max(Qs, childQ(n->edges[i])); }
    double pcond = (double)sg.prior_sum * invBg;
    double score = Qs + c_puct * pcond * sqG / (1.0 + (double)Ns);
    if (score > bsgs) { bsgs = score; bsg = &sg; }
  }
  // Level 3: leaf edge (conditional prior within the subgroup).
  long Ns = 0;
  for (int i : bsg->idx) Ns += edge_n(n->edges[i]);
  const double sqS = std::sqrt((double)Ns + 1.0);
  const double invSg = bsg->prior_sum > 0.0f ? 1.0 / (double)bsg->prior_sum : 0.0;
  Edge *best = nullptr;
  double bes = -1e30;
  for (int i : bsg->idx) {
    Edge &e = n->edges[i];
    double pcond = (double)e.prior * invSg;
    double score = childQ(e) + c_puct * pcond * sqS / (1.0 + (double)edge_n(e));
    if (score > bes) { bes = score; best = &e; }
  }
  return best;
}

Edge *Search::select_edge(Node *n) {
  if (n->edges.empty()) return nullptr;
  if (n->groups.empty()) build_groups(n);  // first selection here: many nodes never get one
  return (n->st.side == kUs) ? select_player(n, cfg_.c_puct) : select_opp(n);
}

Node *Search::resolve_child(Node *parent, Edge &e) {
  if (e.child) return e.child;
  const SearchState raw = az_transition(parent->st, e.move_id);
  SearchState cs = raw;
  normalize_forced_pass(cs);
  // A fused forced pass flips the side back to the mover (who now leads); a
  // lead can never be a forced pass, so at most one fuse per transition.
  e.fused_pass = (cs.side != raw.side);
  Node *c = alloc_node(cs);
  finalize_terminal(c);
  e.child = c;
  parent->known = 0;
  return c;
}

// ---------------------------------------------------------------------------
// Full depth 2 at the root
// ---------------------------------------------------------------------------

// Split merged replies back into one edge each. The searched representative keeps
// its subtree.
void Search::unmerge(Node *n) {
  if (n->st.side == kUs || n->replies.empty()) return;  // nothing to do, and nothing changed
  changed(n);
  std::vector<Edge> edges;
  edges.reserve(n->replies.size());
  for (const Reply &r : n->replies) {
    Edge e{r.move_id, r.prior};
    e.move_value = r.move_value;
    for (Edge &old : n->edges)
      if (old.move_id == r.move_id) { e.child = old.child; e.fused_pass = old.fused_pass; }
    edges.push_back(e);
  }
  std::stable_sort(edges.begin(), edges.end(),
                   [](const Edge &a, const Edge &b) { return a.prior > b.prior; });
  n->edges = std::move(edges);
  std::vector<Reply>().swap(n->replies);  // clear() would keep the memory
  std::vector<EdgeGroup>().swap(n->groups);  // of the merged edges; rebuilt when needed
  recompute_value(n);
}

int Search::skipped_from(const Node *n) const {
  int tail = (int)n->edges.size();
  for (double p = 0.0; tail > 1; --tail)
    if ((p += n->edges[tail - 1].prior) > cfg_.skip_replies) break;
  return tail;
}

// Best case of an expanded opponent node: unchecked replies all count as wins.
Search::Bound Search::reply_bound(const Node *n) const {
  if (n->known & 1) return {n->bound_best, n->bound_next};
  const double win = win_value(n->st);
  double v = 0.0;
  int next = -1;
  const int tail = skipped_from(n);
  for (int i = 0; i < (int)n->edges.size(); ++i) {
    const Edge &e = n->edges[i];
    if (e.child && e.child->expanded) v += (double)e.prior * e.child->value;
    else if (i >= tail || MOVE_TO_CARDS[e.move_id][13] == n->st.opp_size)
      v += (double)e.prior * e.move_value;
    else {
      v += (double)e.prior * win;
      if (next == -1) next = i;  // edges are sorted, so this is the likeliest one
    }
  }
  n->known |= 1, n->bound_best = (float)v, n->bound_next = next;
  return {(float)v, next};
}

bool Search::finished(const Edge &e) const {
  if (!e.child || !e.child->expanded) return false;
  if (e.child->terminal || e.child->st.side == kUs) return true;  // win, or a forced pass
  return reply_bound(e.child).next_reply == -1;
}

Edge *Search::next_unchecked(int &reply, float *bar) {
  reply = -1;
  float best = -1.0f;
  std::vector<std::pair<Edge *, Bound>> open;
  for (Edge &e : root_->edges) {
    if (!e.child || !e.child->expanded) { open.push_back({&e, {2.0f, -1}}); continue; }
    if (!e.child->terminal && e.child->st.side != kUs) {
      unmerge(e.child);
      const Bound b = reply_bound(e.child);
      if (b.next_reply != -1) { open.push_back({&e, b}); continue; }
    }
    best = std::max(best, e.child->value);
  }
  if (bar) *bar = best;
  // Likeliest move first, so that the bar is high early.
  Edge *pick = nullptr;
  for (auto &[e, b] : open)
    if (b.best_case > best && (!pick || e->prior > pick->prior)) { pick = e; reply = b.next_reply; }
  return pick;
}

// Second phase: four best finished moves share the first half of what is left of the
// budget, the best two the second half. Priors play no part.
Edge *Search::select_ucb(bool finished_only) {
  contender_looks_.resize(root_->edges.size());  // zeros, the first time
  long total = 0;
  for (int n : contender_looks_) total += n;
  const double lg = std::log((double)total + 1.0);
  Edge *pick = nullptr;
  double best = -1e9;
  for (Edge &e : root_->edges) {
    if (!e.child || !e.child->expanded || e.child->terminal) continue;
    if (finished_only && !finished(e)) continue;
    const int n = contender_looks_[&e - root_->edges.data()];
    const double u = (double)e.child->value + cfg_.ucb_c * std::sqrt(lg / (1.0 + n));
    if (u > best) { best = u; pick = &e; }
  }
  return pick;
}

Edge *Search::select_contender() {
  if (cfg_.ucb_c > 0.0f) return select_ucb(true);
  std::vector<Edge *> top;
  for (Edge &e : root_->edges)
    if (finished(e) && !e.child->terminal) top.push_back(&e);
  if (top.empty()) return nullptr;
  std::stable_sort(top.begin(), top.end(), [](const Edge *a, const Edge *b) {
    return a->child->value > b->child->value;
  });
  const bool late = 2 * looks_ > cfg_.sims + phase1_looks_;
  top.resize(std::min<std::size_t>(top.size(), late ? 2 : 4));
  contender_looks_.resize(root_->edges.size());  // zeros, the first time
  return *std::min_element(top.begin(), top.end(), [this](const Edge *a, const Edge *b) {
    return contender_looks_[a - root_->edges.data()] < contender_looks_[b - root_->edges.data()];
  });
}

static std::vector<Edge *> likely_edges(Node *n, float skip);

// Mirrors where the next look below `top` would be asked: for a paused move its
// likeliest unchecked reply, otherwise ask_broad()'s path. 0: nothing to ask there.
double Search::next_reach(const Edge &top) {
  Node *n = top.child;
  if (!finished(top)) {
    const int r = reply_bound(n).next_reply;
    return r >= 0 ? (double)n->edges[r].prior : 0.0;
  }
  double w = 1.0;
  for (;;) {
    if (n->terminal || !n->expanded) return 0.0;
    Edge *next = nullptr;
    if (n->st.side == kUs) {
      if (!n->opened)
        for (Edge *e : likely_edges(n, cfg_.skip_moves))
          if (!e->child || !e->child->expanded) return w;
      for (Edge &e : n->edges)
        if (e.child && e.child->expanded && (!next || e.child->value > next->child->value))
          next = &e;
    } else {
      auto es = likely_edges(n, cfg_.skip_replies);
      es.erase(std::remove_if(es.begin(), es.end(), [&](const Edge *e) {  // value is known
                 return MOVE_TO_CARDS[e->move_id][13] == n->st.opp_size; }), es.end());
      double m = 0.0;
      next = pick_reply(es, m);
      if (next) w *= m;
      if (next && (!next->child || !next->child->expanded)) return w;
    }
    if (!next) return 0.0;
    n = next->child;
  }
}

Edge *Search::pick_reply(const std::vector<Edge *> &es, double &w) const {
  auto by_looks = [](const std::vector<Edge *> &v) {
    Edge *next = nullptr;
    double best = -1.0;
    for (Edge *e : v)
      if (const double q = (double)e->prior / (double)(edge_n(*e) + 1); q > best) {
        best = q;
        next = e;
      }
    return next;
  };
  if (!cfg_.flip_group) {
    Edge *next = by_looks(es);
    w = next ? (double)next->prior : 0.0;
    return next;
  }
  auto key = [](int move_id) {
    const Move m(move_id);
    const int band = m.rank <= 7 ? 0 : m.rank <= 11 ? 1 : 2;  // rank is the face: 3-7, 8-J, Q-2
    return static_cast<int>(m.combination) * 4 + band;
  };
  std::vector<std::pair<int, std::vector<Edge *>>> groups;
  for (Edge *e : es) {
    const int k = key(e->move_id);
    auto it = std::find_if(groups.begin(), groups.end(), [k](auto &g) { return g.first == k; });
    if (it == groups.end()) { groups.push_back({k, {}}); it = groups.end() - 1; }
    it->second.push_back(e);
  }
  const std::vector<Edge *> *pick = nullptr;
  double best = -1.0, mass_pick = 0.0;
  for (auto &[k, g] : groups) {
    double mass = 0.0;
    long looks = 0;
    for (Edge *e : g) { mass += e->prior; looks += edge_n(*e); }
    if (const double q = mass / (double)(looks + 1); q > best) {
      best = q;
      pick = &g;
      mass_pick = mass;
    }
  }
  w = mass_pick;
  return pick ? by_looks(*pick) : nullptr;
}

Edge *Search::select_flip() {
  contender_looks_.resize(root_->edges.size());  // zeros, the first time
  float v1 = -1.0f, v2 = -1.0f;  // best and second-best root values, finished or not
  for (const Edge &e : root_->edges) {
    if (!e.child || !e.child->expanded) continue;
    const float v = e.child->value;
    if (v > v1) { v2 = v1; v1 = v; } else if (v > v2) v2 = v;
  }
  if (v2 < 0.0f) return nullptr;
  const double s = cfg_.flip_spread;
  Edge *pick = nullptr;
  double best = 0.0;
  bool leader_seen = false;
  for (Edge &e : root_->edges) {
    if (!e.child || !e.child->expanded || e.child->terminal) continue;
    const float v = e.child->value;
    const bool leader = !leader_seen && v == v1;
    if (leader) leader_seen = true;
    const double gap = leader ? (double)(v1 - v2) : (double)(v1 - v);
    const double r = next_reach(e);
    if (r <= 0.0) continue;
    const double score = r * s * std::exp(-gap / (r * s));
    if (score > best) { best = score; pick = &e; }
  }
  return pick;
}

bool Search::confident() const {
  const Edge *lead = nullptr;
  for (const auto &e : root_->edges)
    if (finished(e) && (!lead || e.child->value > lead->child->value)) lead = &e;
  if (!lead) return false;
  const double k = cfg_.stop_k;
  const double lo = lead->child->value - k * uncertainty(lead->child).sd;
  for (const auto &e : root_->edges) {
    if (&e == lead) continue;
    double hi;
    if (!e.child || !e.child->expanded) return false;
    if (finished(e)) hi = e.child->value + k * uncertainty(e.child).sd;
    else hi = reply_bound(e.child).best_case;
    if (hi >= lo) return false;
  }
  return true;
}

bool Search::wants_more(int looks) {
  if (eg_state_ == 0) eg_state_ = try_endgame() ? (eg_.requests().empty() ? 3 : 2) : 1;
  if (eg_state_ == 2 || eg_state_ == 4) return true;
  if (eg_state_ == 3) return false;
  if (settled_) return false;
  if (cfg_.stop_k > 0.0f && cfg_.depth2 && phase1_looks_ >= 0 && looks < cfg_.sims &&
      looks - stop_checked_ >= 16) {
    stop_checked_ = looks;
    if (confident()) { settled_ = true; return false; }
  }
  if (looks < cfg_.sims) return true;
  // Moves that wake up late in the second phase do not extend the budget.
  if (!cfg_.depth2 || root_->terminal || phase1_looks_ >= 0) return false;
  if (!root_->expanded) return true;
  int reply;
  return next_unchecked(reply) != nullptr;
}

EvalFeatures Search::features(const Node *n, std::vector<int> path) const {
  EvalFeatures f{};
  f.hand = n->st.our_hand;
  f.opp_max = opp_max_counts(n->st.our_hand, n->st.discard);
  f.trick = trick_counts(n->st.last_move);
  f.opp_size = n->st.opp_size;
  f.our_size = hand_size(n->st.our_hand);
  f.owner_to_move = (n->st.side == kUs);
  f.my_pts = n->st.my_pts;  // owner is always the root player
  f.opp_pts = n->st.opp_pts;
  f.path_tokens = std::move(path);
  return f;
}

void Search::ask(Edge &e, std::vector<EvalFeatures> &out) {
  const bool fresh = !e.child;
  Node *c = resolve_child(path_.back(), e);
  if (c->expanded && !c->no_replies) {  // the game is over there, or proven: nothing to ask
    // A child born finished (a proven win) gets no answer and so no backup: count
    // it now, or the values above it stay stale.
    if (fresh)
      for (auto it = path_.rbegin(); it != path_.rend(); ++it) recompute_value(*it);
    return;
  }
  std::vector<int> path = path_tokens_;
  path.push_back(e.move_id);
  if (e.fused_pass) path.push_back(kPASS);
  out.push_back(features(c, std::move(path)));
  out.back().own_tokens = e.fused_pass ? 2 : 1;
  batch_.push_back(c);
  if (cfg_.line_cut > 0.0f) batch_paths_.push_back(path_);
}

void Search::step_into(const Edge &e) {
  path_.push_back(e.child);
  path_tokens_.push_back(e.move_id);
  if (e.fused_pass) path_tokens_.push_back(kPASS);
}

// Edges by probability, without the least likely ones that together have at most `skip`.
static std::vector<Edge *> likely_edges(Node *n, float skip) {
  std::vector<Edge *> es;
  es.reserve(n->edges.size());
  for (Edge &e : n->edges) es.push_back(&e);
  std::stable_sort(es.begin(), es.end(),
                   [](const Edge *a, const Edge *b) { return a->prior > b->prior; });
  for (double p = 0.0; es.size() > 1; es.pop_back())
    if ((p += es.back()->prior) > skip) break;
  return es;
}

void Search::ask_broad(std::vector<EvalFeatures> &out, Edge *top) {
  if (!top) top = select_contender();
  if (!top) return;
  step_into(*top);
  for (;;) {
    Node *n = path_.back();
    if (n->terminal) break;
    Edge *next = nullptr;
    if (n->st.side == kUs) {
      if (!n->opened) {
        n->opened = true;
        for (Edge *e : likely_edges(n, cfg_.skip_moves))
          if (!e->child || !e->child->expanded) ask(*e, out);
        if (!out.empty()) break;
      }
      for (Edge &e : n->edges)
        if (e.child && e.child->expanded && (!next || e.child->value > next->child->value))
          next = &e;
    } else {
      auto es = likely_edges(n, cfg_.skip_replies);
      es.erase(std::remove_if(es.begin(), es.end(), [&](const Edge *e) {  // value is known
                 return MOVE_TO_CARDS[e->move_id][13] == n->st.opp_size; }), es.end());
      double w = 0.0;
      next = pick_reply(es, w);
      if (next && (!next->child || !next->child->expanded)) {
        for (Edge *e : es)
          if ((int)out.size() < cfg_.reply_group && (!e->child || !e->child->expanded)) ask(*e, out);
        if (!out.empty()) break;
      }
    }
    if (!next) break;
    step_into(*next);
  }
  contender_looks_[top - root_->edges.data()] += std::max(1, (int)out.size());
}

double Search::leaf_err(float v, bool mid) const {
  const double e = std::sqrt(std::max(0.0, (double)v * (1.0 - (double)v)));
  return mid ? e * cfg_.mid_err : e;
}

// Chance that a value `gap` below the best ends above it, both with room `sd_a`, `sd_b`.
static double overtake(double gap, double sd_a, double sd_b, double scale) {
  const double s = scale * std::sqrt(sd_a * sd_a + sd_b * sd_b) + 1e-3;
  return 0.5 * std::erfc(gap / (s * std::sqrt(2.0)));
}

// Post-order: a subtree's best (relative) score of a position to ask, and its room to move
// (as Search::uncertainty's sd), cached in the node. Values change only along the line
// that was looked at, so only nodes on that line (and all after a re-root) are redone.
// fr_next: the edge toward that position; -2 at our node means "open it".
Search::Front Search::front_eval(Node *n) {
  Front f;
  if (!n || n->terminal || n->forced_win_move != -1 || !n->expanded) return f;
  if (n->fr_epoch == fr_epoch_) {
    f.score = n->fr_score, f.sd = n->fr_sd;
    f.next = n->fr_next >= 0 ? &n->edges[n->fr_next] : nullptr;
    return f;
  }
  int next = -1;
  const bool mid = n->st.last_move != kPASS;  // someone must follow
  if (n->st.side == kUs) {
    bool open = n->opened;
    if (open && !n->open_done) {  // once every answer is in, it stays so
      for (Edge *e : likely_edges(n, cfg_.skip_moves))
        if (!e->child || !e->child->expanded) { open = false; break; }
      n->open_done = open;
    }
    if (!open) {
      f.score = f.sd = leaf_err(n->nn_value, mid);
      next = -2;
    } else {
      const int m = (int)n->edges.size();
      // One stack of scores for all levels of the recursion; ours are kids[base + i].
      static thread_local std::vector<Front> kids;
      const std::size_t base = kids.size();
      kids.resize(base + m);
      int best = -1;
      for (int i = 0; i < m; ++i) {
        const Edge &e = n->edges[i];
        if (!e.child || !e.child->expanded) continue;
        const Front k = front_eval(e.child);  // may move the stack
        kids[base + i] = k;
        if (best < 0 || e.child->value > n->edges[best].child->value) best = i;
      }
      if (best >= 0) {
        const double vb = n->edges[best].child->value, sdb = kids[base + best].sd;
        f.sd = sdb;
        for (int i = 0; i < m; ++i) {
          const Edge &e = n->edges[i];
          if (!e.child || !e.child->expanded) continue;
          // The best move's own error counts fully; a rival's by its chance to overtake.
          const double rel = i == best ? 1.0 : overtake(vb - e.child->value, kids[base + i].sd, sdb, cfg_.fr_sd);
          if (const double s = rel * kids[base + i].score; s > f.score) { f.score = s; next = i; }
        }
      }
      kids.resize(base);
    }
  } else {
    double var = 0.0;
    const int tail = skipped_from(n);  // edges are sorted by prior here
    for (int i = 0; i < (int)n->edges.size(); ++i) {
      const Edge &e = n->edges[i];
      double sc = 0.0, sd;
      if (MOVE_TO_CARDS[e.move_id][13] == n->st.opp_size) sd = 0.0;  // they go out: known
      else if (e.child && e.child->expanded) {
        const Front k = front_eval(e.child);
        sd = k.sd;
        sc = k.score;
      } else {
        // Whether a trick stays open only matters with a factor for it.
        const bool open = cfg_.mid_err != 1.0f && e.move_id != kPASS &&
                          !(e.child ? e.fused_pass : forces_pass(n->st, e.move_id));
        sd = leaf_err(e.move_value, open);
        sc = e.child && e.child->terminal ? 0.0 : sd;
      }
      var += (double)e.prior * e.prior * sd * sd;
      if (i < tail && e.prior * sc > f.score) { f.score = e.prior * sc; next = i; }
    }
    f.sd = std::sqrt(var);
  }
  n->fr_epoch = fr_epoch_, n->fr_score = f.score, n->fr_sd = f.sd, n->fr_next = next;
  f.next = next >= 0 ? &n->edges[next] : nullptr;
  return f;
}

bool Search::ask_frontier(std::vector<EvalFeatures> &out) {
  std::vector<std::pair<Edge *, Front>> kids;
  const Edge *lead = nullptr;
  for (Edge &e : root_->edges) {
    if (!e.child || !e.child->expanded) continue;
    if (cfg_.frontier >= 3 && !finished(e)) continue;  // 3: paused moves wait, as in the plain path
    kids.push_back({&e, front_eval(e.child)});
    if (finished(e) && (!lead || e.child->value > lead->child->value)) lead = &e;
  }
  if (!lead) return false;
  double lead_sd = 0.0, v2 = -1.0, sd2 = 0.0;
  for (auto &[e, k] : kids) {
    if (e == lead) lead_sd = k.sd;
    else if (e->child->value > v2) { v2 = e->child->value; sd2 = k.sd; }
  }
  if (v2 < 0.0) return false;  // one move: nothing to decide
  Edge *top = nullptr;
  double best = 0.0;
  for (auto &[e, k] : kids) {
    const double rel = e == lead ? overtake(lead->child->value - v2, lead_sd, sd2, cfg_.fr_sd)
                                 : overtake(lead->child->value - e->child->value, k.sd, lead_sd, cfg_.fr_sd);
    if (rel * k.score > best) { best = rel * k.score; top = e; }
  }
  if (!top) return false;
  step_into(*top);
  for (;;) {
    Node *n = path_.back();
    n->fr_epoch = -1;  // on the line: its value (or what hangs below) changes
    if (n->st.side == kUs && n->fr_next == -2) {  // open it
      n->opened = true;  // likeliest first; past the budget the rest wait (still "not open")
      for (Edge *e : likely_edges(n, cfg_.skip_moves))
        if ((!e->child || !e->child->expanded) && (out.empty() || looks_ + (int)out.size() < cfg_.sims))
          ask(*e, out);
      break;
    }
    if (n->fr_next < 0) break;
    Edge *next = &n->edges[n->fr_next];
    if (n->st.side != kUs && (!next->child || !next->child->expanded)) {
      // the chosen reply, then the likeliest other unasked ones of this node with it
      ask(*next, out);
      const int tail = skipped_from(n);
      for (int i = 0; i < tail && (int)out.size() < cfg_.reply_group && looks_ + (int)out.size() < cfg_.sims; ++i) {
        Edge &e = n->edges[i];
        if (&e != next && (!e.child || !e.child->expanded) && MOVE_TO_CARDS[e.move_id][13] != n->st.opp_size)
          ask(e, out);
      }
      break;
    }
    step_into(*next);
  }
  for (Node *n : path_) n->fr_epoch = -1;
  contender_looks_.resize(root_->edges.size());
  contender_looks_[top - root_->edges.data()] += std::max(1, (int)out.size());
  return true;
}

void Search::step_back() {
  const std::size_t before = path_tokens_.size();
  const Node *child = path_.back();
  path_.pop_back();
  bool fused = false;
  for (const Edge &e : path_.back()->edges) if (e.child == child) fused = e.fused_pass;
  path_tokens_.resize(before - (fused ? 2 : 1));
}

void Search::walk_lines(double weight, double cut, std::vector<EvalFeatures> &out) {
  Node *n = path_.back();
  if (n->terminal || !n->expanded) return;
  const bool ours = n->st.side == kUs;
  float top = 0.0f;
  if (ours) for (const Edge &e : n->edges) top = std::max(top, e.prior);
  std::vector<Edge *> deeper;  // asked after this node's own group, which must be adjacent
  for (Edge &e : n->edges) {
    if (ours ? e.prior < std::min(cfg_.move_cut, top) : weight * e.prior < cut) continue;
    if (!ours && MOVE_TO_CARDS[e.move_id][13] == n->st.opp_size) continue;  // value is known
    if (e.child && e.child->expanded) deeper.push_back(&e);
    else if (looks_ + (int)out.size() < cfg_.sims) ask(e, out);
  }
  if (ours) n->opened = true;
  for (Edge *e : deeper) {
    step_into(*e);
    walk_lines(ours ? weight : weight * e->prior, cut, out);
    step_back();
  }
}

void Search::ask_lines(std::vector<EvalFeatures> &out) {
  for (; stage_ < 3; ++stage_) {
    float best = -1.0f;
    for (const Edge &e : root_->edges)
      if (finished(e)) best = std::max(best, e.child->value);
    std::vector<Edge *> close;
    for (Edge &e : root_->edges)
      if (finished(e) && e.child->value >= best - cfg_.contender_gap * stake_) close.push_back(&e);
    if (close.size() < 2) return;
    for (Edge *e : close) {
      step_into(*e);
      walk_lines(1.0, cfg_.line_cut * (float)(4 >> stage_), out);
      step_back();
    }
    if (!out.empty()) return;
  }
}

std::vector<EvalFeatures> Search::select_looks() {
  std::vector<EvalFeatures> out;
  batch_.clear();
  batch_paths_.clear();
  if (eg_state_ == 2) {
    eg_state_ = 4;
    return eg_.requests();
  }
  if (cfg_.depth2 && cfg_.blocks && root_->expanded && !root_->terminal) {
    path_.assign(1, root_);
    path_tokens_.clear();
    for (Edge &e : root_->edges)
      if (unseen(e)) ask(e, out);
    int reply;
    float bar;
    if (out.empty()) {
      if (Edge *mv = next_unchecked(reply, &bar); mv && reply >= 0) {
        step_into(*mv);
        Node *n = mv->child;
        const int tail = skipped_from(n);
        const double win = win_value(n->st);
        double expected = reply_bound(n).best_case;  // the bound after these looks
        for (int i = 0; i < tail; ++i) {
          if (expected <= bar && (int)out.size() >= cfg_.block_min) break;
          Edge &e = n->edges[i];
          if ((e.child && e.child->expanded) || MOVE_TO_CARDS[e.move_id][13] == n->st.opp_size)
            continue;
          ask(e, out);
          // A reply proven a win for us adds nothing to look at; others are guessed
          // at the net's own value for them.
          const double now = e.child->expanded ? e.child->value : e.move_value;
          expected -= (double)e.prior * (win - now);
        }
      } else if (!mv && cfg_.line_cut > 0.0f) {
        if (phase1_looks_ < 0) phase1_looks_ = looks_;
        ask_lines(out);
        if (out.empty()) {
          settled_ = true;
          ++looks_;
          return out;
        }
      } else if (!mv && cfg_.broad) {
        if (phase1_looks_ < 0) phase1_looks_ = looks_;
        // UCB or flip may pick a paused move: look at its unchecked replies first.
        if (cfg_.frontier) {
          const bool found = ask_frontier(out);
          if (!out.empty()) {
            looks_ += (int)out.size();
            return out;
          }
          if (found || cfg_.frontier == 1) {  // only proven wins were asked; or 1: stop
            settled_ = !found;
            ++looks_;
            backup();
            return out;
          }
          path_.assign(1, root_);  // 2: nothing worth asking by frontier; use the plain path
          path_tokens_.clear();
        }
        Edge *u = cfg_.flip_spread > 0.0f ? select_flip()
                : cfg_.ucb_c > 0.0f       ? select_ucb(false) : nullptr;
        if (u && !finished(*u)) {
          step_into(*u);
          Node *n = u->child;
          const int tail = skipped_from(n);
          for (int i = 0; i < tail && (int)out.size() < cfg_.reply_group; ++i) {
            Edge &e = n->edges[i];
            if ((e.child && e.child->expanded) || MOVE_TO_CARDS[e.move_id][13] == n->st.opp_size)
              continue;
            ask(e, out);
          }
          contender_looks_[u - root_->edges.data()] += std::max(1, (int)out.size());
          if (out.empty()) {  // every reply was born finished: values above are fresh
            ++looks_;
            return out;
          }
          looks_ += (int)out.size();
          return out;
        }
        ask_broad(out, cfg_.flip_spread > 0.0f ? u : nullptr);
        if (out.empty()) {  // the line ended in a finished game, or there is none to follow
          ++looks_;
          backup();
          return out;
        }
      }
    }
    if (!out.empty()) {
      looks_ += (int)out.size();
      return out;
    }
  }
  LeafRequest req = select_leaf();
  if (req.needs_eval) out.push_back(std::move(req.feat));
  return out;
}

void Search::apply_looks(const std::vector<NetEval> &answers) {
  if (eg_state_ == 4) {
    eg_.apply(answers);
    eg_state_ = 3;
    return;
  }
  if (batch_.empty()) { apply_eval(answers.at(0)); return; }
  for (std::size_t i = 0; i < batch_.size(); ++i) {
    const Node *parent = batch_paths_.empty() ? path_.back() : batch_paths_[i].back();
    expand(batch_[i], answers.at(i), parent == root_);
    batch_[i]->N += 1;
  }
  if (batch_paths_.empty()) {
    for (Node *n : path_) n->N += (long)batch_.size() - 1;
    backup();  // counts the remaining one
  } else {  // many parents: each of their lines, deepest positions first
    std::vector<std::pair<std::size_t, Node *>> todo;
    for (const auto &path : batch_paths_)
      for (std::size_t d = 0; d < path.size(); ++d) {
        path[d]->N += 1;
        todo.push_back({d, path[d]});
      }
    std::sort(todo.begin(), todo.end(), [](const auto &a, const auto &b) {
      return a.first != b.first ? a.first > b.first : std::less<Node *>()(a.second, b.second); });
    todo.erase(std::unique(todo.begin(), todo.end()), todo.end());
    for (auto &[d, n] : todo) recompute_value(n);
    batch_paths_.clear();
  }
  batch_.clear();
}

LeafRequest Search::select_leaf() {
  path_.clear();
  path_tokens_.clear();
  ++looks_;
  int forced_reply = -1;
  Node *cur = root_;
  for (;;) {
    path_.push_back(cur);
    if (cur->terminal) { backup(); return {}; }
    if (!cur->expanded) {
      pending_ = cur;
      LeafRequest req;
      req.needs_eval = true;
      req.feat = features(cur, path_tokens_);
      return req;
    }
    Edge *e = nullptr;
    if (cfg_.depth2 && cur == root_) {
      e = next_unchecked(forced_reply);
      if (!e) {
        if (phase1_looks_ < 0) phase1_looks_ = looks_ - 1;
        e = select_contender();
        if (e) ++contender_looks_[e - root_->edges.data()];
      }
    } else if (forced_reply >= 0) {
      e = &cur->edges[forced_reply];
      forced_reply = -1;
    } else {
      e = select_edge(cur);
    }
    if (!e) { backup(); return {}; }  // expanded but no edges (shouldn't happen)
    cur = resolve_child(cur, *e);
    path_tokens_.push_back(e->move_id);
    if (e->fused_pass) path_tokens_.push_back(kPASS);
  }
}

void Search::recompute_value(Node *n) {
  changed(n);
  if (n->terminal || !n->expanded) return;
  if (n->st.side == kUs) {
    float best = -1.0f;
    bool any = false;
    for (const auto &e : n->edges)
      if (e.child && e.child->expanded) { best = std::max(best, e.child->value); any = true; }
    if (cfg_.depth2 && n == root_) {  // half-checked moves do not set the value
      float done = -1.0f;
      for (const auto &e : n->edges)
        if (finished(e)) done = std::max(done, e.child->value);
      if (done >= 0.0f) best = done;
    }
    n->value = any ? best : n->nn_value;
  } else {
    // Opponent (chance) node — control-variate backup. NO renormalization: each
    // unexpanded child keeps its NN per-move value q_a; expanded children use
    // their searched value. Priors sum to 1, so this stays an unbiased estimate
    // of Sum_a prior(a)*V_true(a) (renormalizing by expanded mass would bias it).
    if (n->edges.empty()) { n->value = n->nn_value; return; }
    double v = 0.0;
    for (const auto &e : n->edges)
      v += (double)e.prior *
           (double)((e.child && e.child->expanded) ? e.child->value : e.move_value);
    n->value = (float)v;
  }
}

void Search::backup() {
  for (Node *n : path_) n->N += 1;
  for (int i = (int)path_.size() - 1; i >= 0; --i) recompute_value(path_[i]);
}

void Search::expand(Node *n, const NetEval &e, bool keep_replies) {
  changed(n);
  n->expanded = true;
  if (n->st.side == kUs) {
    n->nn_value = e.value;
    n->value = e.value;
    expand_player(n, e.policy.data());  // may override (auto-win / tablebase fix)
  } else {
    expand_opp(n, e.qa.data(), e.behavior.data(), keep_replies);  // derives nn_value/value
  }
}

void Search::apply_eval(const NetEval &e) {
  expand(pending_, e, !cfg_.blocks || path_.size() <= 2);
  backup();
  pending_ = nullptr;
}

void Search::run(Evaluator &ev) {
  for (int s = 0; wants_more(s);) {
    const auto asked = select_looks();
    s += std::max(1, (int)asked.size());
    if (asked.empty()) continue;
    std::vector<NetEval> answers;
    for (const EvalFeatures &f : asked) answers.push_back(ev.eval(f));
    apply_looks(answers);
  }
  finalize(&ev);
}

// Post-search forced-win proof: at the (lead) root, if we can prove a win,
// override the searched value to 1.0 and commit the winning first move. This
// runs after the simulation budget is spent and needs no evaluator.
void Search::apply_root_forced_win() {
  if (root_->terminal) return;
  const ForcedWin w = az_proven_win(root_->st, cfg_.proof_beatable);
  if (w.move >= 0) {
    root_->forced_win_move = w.move;
    SearchState end = root_->st;
    end.opp_size = (std::int8_t)w.opp_left;  // what they can be held to
    root_->value = win_value(end);
  }
}

namespace {

// Opponent's possible per-rank holdings (public deduction), as a HandBits
// thermometer. INVARIANT down a forced line: each of our moves removes a card
// from our hand and adds it to the discard, leaving max_in_deck - hand - discard
// unchanged; and the opponent only ever passes. So build it once at the root.
HandBits opp_possible_bits(const std::array<int, 13> &hand,
                           const std::array<int, 13> &discard) {
  HandBits b{};
  for (int r = 0; r < 13; ++r) {
    int om = max_cards_in_deck_for_rank(r) - hand[r] - discard[r];
    if (om <= 0) continue;
    b.at1 |= static_cast<uint16_t>(1u << r);
    if (om >= 2) b.at2 |= static_cast<uint16_t>(1u << r);
    if (om >= 3) b.at3 |= static_cast<uint16_t>(1u << r);
    if (om >= 4) b.at4 |= static_cast<uint16_t>(1u << r);
  }
  return b;
}

constexpr int kForcedDepthCap = 4;

// Max value reachable from this (our-initiative) position by playing only moves
// the opponent provably cannot beat — the max over THIS node's NN value and the
// values of every forced-reachable descendant (1.0 on any hand-emptying line).
// `opp_bits` / `opp_size` are constant down the line (see opp_possible_bits).
// `toks` is the path-token vector root -> this position: each forced step
// appends {move, kPASS} (the opponent provably must pass), so the history-
// conditioned net sees the exact hypothetical line.
float forced_subtree_value(const std::array<int, 13> &hand,
                           const std::array<int, 13> &discard,
                           const HandBits &opp_bits, int opp_size,
                           Evaluator &ev, int depth, std::vector<int> &toks,
                           float win_val, int my_pts, int opp_pts) {
  if (hand_size(hand) == 0) return win_val;
  EvalFeatures f;
  f.hand = hand;
  f.opp_max = opp_max_counts(hand, discard);
  f.trick = trick_counts(kPASS);
  f.opp_size = opp_size;
  f.our_size = hand_size(hand);
  f.owner_to_move = true;
  f.my_pts = my_pts;
  f.opp_pts = opp_pts;
  f.path_tokens = toks;
  float best = ev.eval(f).value;  // option: stop here, trust this position
  if (best >= win_val || depth <= 0) return best;

  auto legal = compute_legal_moves(hand, Move(kPASS));
  for (int m : legal) {
    if (m == kPASS) continue;
    if (opponent_can_respond(m, opp_bits, opp_size)) continue;  // beatable, skip
    std::array<int, 13> nh = hand, nd = discard;
    const auto &cost = MOVE_TO_CARDS[m];
    for (int r = 0; r < 13; ++r) { nh[r] -= cost[r]; nd[r] += cost[r]; }
    if (hand_size(nh) == 0) return win_val;
    toks.push_back(m);
    toks.push_back(kPASS);
    best = std::max(best, forced_subtree_value(nh, nd, opp_bits, opp_size, ev,
                                               depth - 1, toks, win_val,
                                               my_pts, opp_pts));
    toks.pop_back();
    toks.pop_back();
    if (best >= win_val) return best;
  }
  return best;
}

}  // namespace

// NN-valued forced-move extension at the (lead) root: if playing an unbeatable
// move leads to a position (or forced descendant) the net values above the
// searched root value, raise the root value and commit that move. Per the
// max-over-all-nodes rule, a forced child is judged by the best stopping point
// in its forced subtree, so we never over-commit to a full forced sequence.
void Search::forced_expand_root(Evaluator &ev) {
  if (root_->terminal || root_->forced_win_move != -1) return;  // win proof wins
  if (root_->st.last_move != kPASS) return;  // only with the initiative

  const HandBits ob =
      opp_possible_bits(root_->st.our_hand, root_->st.discard);
  const int osz = root_->st.opp_size;
  // Opponent only passes down a held-lead line, so opp_size and thus the win
  // value are frozen; win_val is the ceiling for every forced line here.
  const float win_val = win_value(root_->st);
  const int mp = root_->st.my_pts, op = root_->st.opp_pts;

  float best = root_->value;  // floor: never downgrade the searched value
  int best_move = -1;
  std::vector<int> toks;
  for (int m : compute_legal_moves(root_->st.our_hand, Move(kPASS))) {
    if (m == kPASS) continue;
    if (opponent_can_respond(m, ob, osz)) continue;
    std::array<int, 13> nh = root_->st.our_hand, nd = root_->st.discard;
    const auto &cost = MOVE_TO_CARDS[m];
    for (int r = 0; r < 13; ++r) { nh[r] -= cost[r]; nd[r] += cost[r]; }
    float v;
    if (hand_size(nh) == 0) {
      v = win_val;
    } else {
      toks.assign({m, kPASS});
      v = forced_subtree_value(nh, nd, ob, osz, ev, kForcedDepthCap - 1, toks,
                               win_val, mp, op);
    }
    if (v > best) { best = v; best_move = m; }
    if (best >= win_val) break;
  }
  root_->value = best;
  if (best_move != -1) root_->forced_win_move = best_move;
}

void Search::finalize(Evaluator *ev) {
  apply_root_forced_win();          // eval-free forced-WIN proof (both paths)
  if (ev && !cfg_.depth2) forced_expand_root(*ev);  // NN-valued extension (play/eval path only)
}

std::vector<EvalFeatures> Search::forced_requests() {
  struct Recorder : Evaluator {
    std::vector<EvalFeatures> seen;
    NetEval eval(const EvalFeatures &f) override {
      seen.push_back(f);
      NetEval e;
      e.value = -1.0f;  // below every real value, so it never ends the walk early
      return e;
    }
  } rec;
  const float value = root_->value;
  const int forced = root_->forced_win_move;
  apply_root_forced_win();
  if (!cfg_.depth2) forced_expand_root(rec);
  root_->value = value;
  root_->forced_win_move = forced;
  return std::move(rec.seen);
}

void Search::finalize_with(const std::vector<EvalFeatures> &asked,
                           const std::vector<NetEval> &answers) {
  struct Replay : Evaluator {
    std::map<std::vector<int>, const NetEval *> by_path;
    NetEval eval(const EvalFeatures &f) override { return *by_path.at(f.path_tokens); }
  } rep;
  for (std::size_t i = 0; i < asked.size(); ++i)
    rep.by_path[asked[i].path_tokens] = &answers[i];
  finalize(&rep);
}

void Search::advance_root(const SearchState &true_next,
                          const std::vector<int> &new_history) {
  pending_ = nullptr;
  batch_.clear();
  batch_paths_.clear();
  path_.clear();
  stage_ = 0;
  settled_ = false;
  stop_checked_ = 0;
  ++fr_epoch_;  // cached frontier scores: the root (and so relevance, unmerging) changed
  looks_ = 0;
  phase1_looks_ = -1;
  eg_state_ = 0;

  // Walk the real-game move suffix down the tree. Phase 1: match only (no
  // mutation), so any divergence can fall back to a clean full reset.
  Node *cur = root_;
  Edge *into_kept = nullptr;  // the edge whose child becomes the new root
  bool ok = new_history.size() > history_.size() &&
            std::equal(history_.begin(), history_.end(), new_history.begin());
  std::size_t i = history_.size();
  while (ok && i < new_history.size()) {
    Edge *found = nullptr;
    for (auto &e : cur->edges)
      if (e.move_id == new_history[i] && e.child) { found = &e; break; }
    if (!found) { ok = false; break; }
    ++i;
    if (found->fused_pass) {
      // The edge's transition fused a forced pass; the real history must agree.
      if (i < new_history.size() && new_history[i] == kPASS) ++i;
      else { ok = false; break; }
    }
    cur = found->child;
    into_kept = found;
  }

  Node *old_root = root_;
  if (ok && i == new_history.size()) {
    // Full match: detach the kept subtree, free the rest, re-root. Refresh the
    // root state from the real game (discard/trick aux are state, not key).
    into_kept->child = nullptr;
    root_ = cur;
    root_->st = true_next;
    release(old_root);
  } else {
    // Divergence (opp representative mismatch, unexpanded line, ...): the
    // history-conditioned tree cannot be partially reused — start fresh.
    root_ = alloc_node(true_next);
    finalize_terminal(root_);
    release(old_root);
  }
  history_ = new_history;
  contender_looks_.clear();
  if (cfg_.depth2) {
    for (Edge &e : root_->edges)
      if (e.child && e.child->expanded && !e.child->terminal) unmerge(e.child);
    recompute_value(root_);
  }
}

// Free a detached subtree (plain tree: every node has exactly one parent).
// Worklist, not recursion; freed slots return to the free list for reuse.
void Search::release(Node *start) {
  std::vector<Node *> stack{start};
  while (!stack.empty()) {
    Node *cur = stack.back();
    stack.pop_back();
    for (auto &e : cur->edges)
      if (e.child) stack.push_back(e.child);
    *cur = Node{};  // give the move lists back now, not when the slot is reused
    free_list_.push_back(cur);
    --live_nodes_;
  }
}

int Search::best_move() const {
  if (eg_state_ == 3) return eg_.best_move();
  if (root_->forced_win_move != -1) return root_->forced_win_move;
  if (cfg_.depth2) {
    const Edge *top = nullptr;
    for (const auto &e : root_->edges)
      if (finished(e) && (!top || e.child->value > top->child->value ||
                          (e.child->value == top->child->value && e.prior > top->prior)))
        top = &e;
    if (top && cfg_.tie_margin > 0.0f) {
      const float floor = top->child->value - cfg_.tie_margin * stake_;
      for (const auto &e : root_->edges)
        if (finished(e) && e.child->value >= floor && e.prior > top->prior) top = &e;
    }
    if (top) return top->move_id;
  }
  int best = -1;
  long best_n = -1;
  float best_prior = -1.0f;
  for (const auto &e : root_->edges) {
    const long cn = e.child ? e.child->N : 0;
    if (cn > best_n || (cn == best_n && e.prior > best_prior)) {
      best_n = cn; best_prior = e.prior; best = e.move_id;
    }
  }
  return best;
}

Search::RootSnap Search::root_snap() const {
  RootSnap r;
  r.phase2 = phase1_looks_ >= 0;
  r.leader = best_move();
  for (const auto &e : root_->edges)
    if (e.move_id == r.leader && e.child && e.child->expanded) r.v_lead = e.child->value;
  for (const auto &e : root_->edges) {
    if (finished(e)) {
      ++r.n_fin;
      if (e.move_id != r.leader) r.v_second = std::max(r.v_second, e.child->value);
      continue;
    }
    const float b = (!e.child || !e.child->expanded) ? 2.0f : reply_bound(e.child).best_case;
    r.max_bound = std::max(r.max_bound, b);
    if (b > r.v_lead) ++r.live;
  }
  std::vector<const Edge *> others;
  for (const auto &e : root_->edges) {
    if (!finished(e)) continue;
    if (e.move_id == r.leader) {
      const Spread u = uncertainty(e.child);
      r.u_lead = u.lin, r.s_lead = u.sd;
    }
    else others.push_back(&e);
  }
  std::sort(others.begin(), others.end(),
            [](const Edge *a, const Edge *b) { return a->child->value > b->child->value; });
  for (std::size_t i = 0; i < others.size() && i < 4; ++i) {
    r.o_move[i] = others[i]->move_id;
    r.o_v[i] = others[i]->child->value;
    const Spread u = uncertainty(others[i]->child);
    r.o_u[i] = u.lin, r.o_s[i] = u.sd;
  }
  return r;
}

static float leaf_spread(float v) { return std::sqrt(std::max(0.0f, v * (1.0f - v))); }

Search::Spread Search::uncertainty(const Node *n) const {
  if (!n || !n->expanded) return {0.5f, 0.5f};  // not even looked at: the widest
  if (n->terminal || n->forced_win_move != -1) return {0.0f, 0.0f};
  if (n->known & 2) return {n->spread_lin, n->spread_sd};
  const auto keep = [n](Spread s) {
    n->known |= 2, n->spread_lin = s.lin, n->spread_sd = s.sd;
    return s;
  };
  if (n->st.side == kUs) {
    const Node *best = nullptr;
    for (const auto &e : n->edges)
      if (e.child && e.child->expanded && (!best || e.child->value > best->value)) best = e.child;
    if (best) return keep(uncertainty(best));
    const float s = leaf_spread(n->nn_value);
    return keep({s, s});
  }
  double lin = 0.0, var = 0.0;
  for (const auto &e : n->edges) {
    float l, d;
    if (e.child && e.child->expanded) {
      const Spread c = uncertainty(e.child);
      l = c.lin, d = c.sd;
    } else if (MOVE_TO_CARDS[e.move_id][13] == n->st.opp_size) {
      l = d = 0.0f;  // they go out: a known loss
    } else {
      l = d = leaf_spread(e.move_value);
    }
    lin += (double)e.prior * l;
    var += (double)e.prior * e.prior * d * d;
  }
  return keep({(float)lin, (float)std::sqrt(var)});
}

std::vector<std::pair<int, long>> Search::root_visits(float tau) const {
  std::vector<std::pair<int, long>> out;
  if (tau <= 0.0f) tau = cfg_.tau;
  tau *= stake_;  // a hand that moves the series less: the same preference among its moves
  if (root_->forced_win_move != -1) {
    out.emplace_back(root_->forced_win_move, 1);
    return out;
  }
  if (cfg_.depth2) {
    // Shares by value. A paused move counts with its estimate so far, which is at
    // most its best case, so it stays below the leader but is not wiped out.
    // A paused move is also capped at the finished leader: when the budget runs out
    // before its replies are checked, it must not outrank the move a match would play.
    float lead = 2.0f;
    for (const auto &e : root_->edges)
      if (finished(e)) lead = lead > 1.5f ? e.child->value : std::max(lead, e.child->value);
    std::vector<std::pair<int, float>> vals;
    float top = -1.0f;
    for (const auto &e : root_->edges) {
      if (!e.child || !e.child->expanded) continue;
      float v = e.child->value;
      if (!finished(e)) v = std::min({v, reply_bound(e.child).best_case, lead});
      vals.emplace_back(e.move_id, v);
      top = std::max(top, v);
    }
    for (auto &[m, v] : vals)
      if (const long c = std::lround(100000.0 * std::exp((v - top) / tau)); c > 0)
        out.emplace_back(m, c);
    return out;
  }
  for (const auto &e : root_->edges) {
    const long cn = e.child ? e.child->N : 0;
    if (cn > 0) out.emplace_back(e.move_id, cn);
  }
  return out;
}

std::vector<std::pair<int, long>> Search::root_prior() const {
  std::vector<std::pair<int, long>> out;
  if (root_->forced_win_move != -1) {
    out.emplace_back(root_->forced_win_move, 1);
    return out;
  }
  constexpr long kScale = 100000;  // pseudo-counts; collate renormalizes by sum
  for (const auto &e : root_->edges) {
    const long c = std::lround((double)e.prior * kScale);
    if (c > 0) out.emplace_back(e.move_id, c);
  }
  if (out.empty() && !root_->edges.empty()) {  // all priors rounded to 0 -> argmax
    const Edge *best = &root_->edges.front();
    for (const auto &e : root_->edges)
      if (e.prior > best->prior) best = &e;
    out.emplace_back(best->move_id, 1);
  }
  return out;
}

}  // namespace az_search

// ---------------------------------------------------------------------------
// Exact single-game endgame
// ---------------------------------------------------------------------------

namespace az_search {

std::atomic<long> g_eg_solved{0}, g_eg_fallback{0}, g_eg_calls{0};

bool Search::try_endgame() {
  if (cfg_.endgame <= 0 || cfg_.series || root_->terminal) return false;
  const SearchState &st = root_->st;
  if (hand_size(st.our_hand) + 2 * st.opp_size > cfg_.endgame) return false;
  if (!eg_.build(st, cfg_.endgame_nodes, cfg_.endgame_calls, cfg_.endgame_opp1)) {
    ++g_eg_fallback;
    return false;
  }
  ++g_eg_solved;
  g_eg_calls += (long)eg_.requests().size();
  if (eg_.requests().empty()) eg_.apply({});
  return true;
}

namespace {

const SeriesTable kNoSeries{};

// Chance of each rank for the opponent's last card: in proportion to the cards it
// could hold, at most rank `xmax` (it passed on our single of that rank).
opp1::Belief opp1_belief(const SearchState &st, int xmax) {
  const auto om = opp_max_counts(st.our_hand, st.discard);
  opp1::Belief b{};
  for (int pass = 0; pass < 2; ++pass) {
    double tot = 0.0;
    for (int r = 0; r < 13; ++r) {
      b[r] = (pass == 1 || r <= xmax) ? std::max(0, om[r]) : 0.0;
      tot += b[r];
    }
    if (tot > 0.0) {
      for (double &x : b) x /= tot;
      return b;
    }
  }
  return b;
}

float opp1_lead_value(const SearchState &st, const opp1::Belief &b) {
  double best = 0.0;
  for (const auto &p : opp1::enumerate_plans(st.our_hand))
    best = std::max(best, opp1::ev(p, b, kNoSeries, st.my_pts, st.opp_pts));
  return (float)best;
}

EvalFeatures eg_features(const SearchState &st, const std::vector<int> &path) {
  EvalFeatures f{};
  f.hand = st.our_hand;
  f.opp_max = opp_max_counts(st.our_hand, st.discard);
  f.trick = trick_counts(st.last_move);
  f.opp_size = st.opp_size;
  f.our_size = hand_size(st.our_hand);
  f.owner_to_move = (st.side == kUs);
  f.my_pts = st.my_pts;
  f.opp_pts = st.opp_pts;
  f.path_tokens = path;
  return f;
}

}  // namespace

bool EndgameTree::build(const SearchState &root, long node_cap, int call_cap, bool use_opp1) {
  use_opp1_ = use_opp1;
  nodes_.clear();
  req_nodes_.clear();
  req_feats_.clear();
  visits_ = 0;
  node_cap_ = node_cap;
  over_ = false;
  root_move_ = -1;
  nodes_.push_back(EgNode{});
  nodes_[0].st = root;
  visit(0, true);
  if (over_) return false;
  std::vector<int> path;
  collect(0, path);
  return (int)req_nodes_.size() <= call_cap;
}

void EndgameTree::visit(int idx, bool root) {
  if (++visits_ > 10 * node_cap_) { over_ = true; return; }
  const SearchState st = nodes_[idx].st;
  const int xmax = nodes_[idx].xmax;
  auto set = [&](float v) { nodes_[idx].known = true; nodes_[idx].value = v; };
  if (hand_size(st.our_hand) == 0) return set(1.0f);
  if (st.opp_size == 0) return set(0.0f);
  if (use_opp1_ && st.side == kUs && st.last_move == kPASS && st.opp_size == 1) {
    const opp1::Belief b = opp1_belief(st, xmax);
    if (root) {
      const auto sol = opp1::solve_lead(st.our_hand, b, kNoSeries, st.my_pts, st.opp_pts);
      if (!sol.moves.empty()) root_move_ = sol.moves[0];
    }
    if (!root || root_move_ != -1) return set(opp1_lead_value(st, b));
  }
  const Move last(st.last_move);
  const std::vector<int> moves = st.side == kUs
      ? compute_legal_moves(st.our_hand, last)
      : compute_possible_moves(st.our_hand, st.discard, st.opp_size, last, false);
  const int first = (int)nodes_.size(), count = (int)moves.size();
  if (first + count > node_cap_) { over_ = true; return; }
  const bool opp1_node = use_opp1_ && st.side != kUs && st.opp_size == 1;
  for (int m : moves) {
    EgNode c;
    c.st = az_transition(st, m);
    normalize_forced_pass(c.st);
    c.fused = m != kPASS && c.st.side == st.side;
    c.move = m;
    c.xmax = (std::int8_t)xmax;
    if (opp1_node && m == kPASS && st.last_move != kPASS)
      c.xmax = (std::int8_t)std::min(xmax, last.rank - 3);  // it holds no single above ours
    nodes_.push_back(c);
  }
  nodes_[idx].first = first;
  nodes_[idx].count = count;
  if (opp1_node) {  // the reply is the last card itself (or a pass when it is lower)
    const opp1::Belief b = opp1_belief(st, xmax);
    double sum = 0.0;
    for (int i = 0; i < count; ++i) {
      EgNode &c = nodes_[first + i];
      double p = 0.0;
      if (c.move == kPASS) {
        for (int r = 0; r <= last.rank - 3 && r < 13; ++r) p += b[r];  // rank: 3..15
      } else {
        p = b[Move(c.move).rank - 3];
      }
      c.prior = (float)p;
      sum += p;
    }
    for (int i = 0; i < count; ++i)
      nodes_[first + i].prior = sum > 0.0 ? (float)(nodes_[first + i].prior / sum) : 1.0f / count;
  }
  bool all_known = true, all_same = true, any_win = false;
  float best = -1.0f, v0 = -1.0f;
  for (int i = 0; i < count; ++i) {
    const std::size_t mark = nodes_.size();
    visit(first + i, false);
    if (over_) return;
    EgNode &c = nodes_[first + i];
    if (c.known) {
      nodes_.resize(mark);  // its subtree is no longer needed
      c.first = -1;
      c.count = 0;
      if (v0 < 0.0f) v0 = c.value;
      all_same &= c.value == v0;
      best = std::max(best, c.value);
      any_win |= st.side == kUs && c.value >= 1.0f;
    } else {
      all_known = false;
    }
    if (any_win) {  // we play it: the other moves do not matter
      for (int j = i + 1; j < count; ++j) { nodes_[first + j].known = true; nodes_[first + j].value = 0.0f; }
      return set(1.0f);
    }
  }
  if (!all_known) return;
  if (st.side == kUs) return set(best);
  if (opp1_node) {
    double v = 0.0;
    for (int i = 0; i < count; ++i) v += (double)nodes_[first + i].prior * nodes_[first + i].value;
    return set((float)v);
  }
  if (all_same) return set(v0);
}

void EndgameTree::collect(int idx, std::vector<int> &path) {
  const EgNode &n = nodes_[idx];
  if (n.known) return;
  if (n.st.side != kUs) {
    req_nodes_.push_back(idx);
    req_feats_.push_back(eg_features(n.st, path));
  }
  for (int i = 0; i < n.count; ++i) {
    const EgNode &c = nodes_[n.first + i];
    if (c.known) continue;
    path.push_back(c.move);
    if (c.fused) path.push_back(kPASS);
    collect(n.first + i, path);
    path.resize(path.size() - (c.fused ? 2 : 1));
  }
}

void EndgameTree::apply(const std::vector<NetEval> &answers) {
  for (std::size_t i = 0; i < req_nodes_.size(); ++i) {
    const EgNode &n = nodes_[req_nodes_[i]];
    const float *logits = answers.at(i).behavior.data();
    // Masked softmax over the possible replies, as Search::expand_opp.
    std::array<int, AZ_OPP_HEAD_DIM> sharing{};
    for (int k = 0; k < n.count; ++k) ++sharing[az_opp_head_index(nodes_[n.first + k].move)];
    float maxl = -1e30f;
    for (int k = 0; k < n.count; ++k)
      maxl = std::max(maxl, logits[az_opp_head_index(nodes_[n.first + k].move)]);
    double sum = 0.0;
    for (int k = 0; k < n.count; ++k) {
      EgNode &c = nodes_[n.first + k];
      const int h = az_opp_head_index(c.move);
      c.prior = std::exp(logits[h] - maxl) / (float)sharing[h];
      sum += c.prior;
    }
    for (int k = 0; k < n.count; ++k)
      nodes_[n.first + k].prior = sum > 0.0 ? (float)(nodes_[n.first + k].prior / sum) : 1.0f / n.count;
  }
  eval(0);
}

float EndgameTree::eval(int idx) {
  EgNode &n = nodes_[idx];
  if (n.known || n.count == 0) return n.value;
  double v = n.st.side == kUs ? -1.0 : 0.0;
  for (int i = 0; i < n.count; ++i) {
    const float cv = eval(n.first + i);
    EgNode &c = nodes_[n.first + i];  // eval may not move nodes_, but stay safe
    if (n.st.side == kUs) v = std::max(v, (double)cv);
    else v += (double)c.prior * cv;
  }
  nodes_[idx].value = (float)v;
  return (float)v;
}

int EndgameTree::best_move() const {
  if (root_move_ != -1) return root_move_;
  const EgNode &r = nodes_[0];
  int best = -1;
  float bv = -1.0f;
  for (int i = 0; i < r.count; ++i) {
    const EgNode &c = nodes_[r.first + i];
    if (c.value > bv) { bv = c.value; best = c.move; }
  }
  return best;
}

float EndgameTree::value() const { return nodes_.empty() ? 0.0f : nodes_[0].value; }

}  // namespace az_search
