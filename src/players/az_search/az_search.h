#ifndef AZ_SEARCH_AZ_SEARCH_H
#define AZ_SEARCH_AZ_SEARCH_H

// AlphaZero-style expectimax search over a PLAIN TREE, from the root player's
// imperfect-information point of view. Torch-free: leaf evaluation is delegated
// to an abstract Evaluator (NN-backed in production, a stub in tests).
//
// HISTORY-AWARE: the net conditions on the full move history, so each leaf
// request carries the move-id path from the search root to the leaf (the
// evaluator owns the game-history prefix + KV cache). Because evals depend on
// the history, transposition sharing is INCORRECT here — the former memo DAG
// is gone; edges own their children and re-rooting frees everything outside
// the kept subtree.
//
// Value convention: every node value is P(the ROOT player / searcher wins).
// Player (our-turn) nodes back up the MAX over expanded children; opponent-turn
// nodes back up the behavior-prior-weighted AVERAGE. The search is not truncated
// at trick boundaries — crossing a pass just flips the side to move.
//
// Driver split (supports both single-game and batched self-play):
//   select_leaf()  descends root->leaf, auto-handling terminals;
//                  returns a LeafRequest (needs_eval + features incl. path
//                  tokens) for a brand-new node, else needs_eval=false.
//   apply_eval()   expands the pending leaf with the unified NN result
//                  (player or opp heads chosen by the leaf's side) + backs up.
//   run()          synchronous convenience loop over a supplied Evaluator.

#include "evaluator.h"
#include "move.h"
#include "series.h"
#include "util.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <optional>
#include <random>
#include <utility>
#include <unordered_map>
#include <vector>

namespace az_search {

// side: 0 = Us (root player to move), 1 = Opp.
enum { kUs = 0, kOpp = 1 };

// Cards per rank, one byte each. Converts to and from the int arrays used elsewhere.
struct RankCounts {
  std::array<std::int8_t, 13> n{};
  RankCounts() = default;
  RankCounts(const std::array<int, 13> &a) {
    for (int r = 0; r < 13; ++r) n[r] = (std::int8_t)a[r];
  }
  operator std::array<int, 13>() const {
    std::array<int, 13> a;
    for (int r = 0; r < 13; ++r) a[r] = n[r];
    return a;
  }
  std::int8_t &operator[](int r) { return n[r]; }
  int operator[](int r) const { return n[r]; }
  bool operator==(const RankCounts &o) const { return n == o.n; }
};

// Every node of the tree holds one, so it is kept small.
struct SearchState {
  RankCounts our_hand;     // root player's exact remaining cards
  std::int8_t opp_size;    // opponent's card count
  RankCounts discard;      // cards played so far (fixed on first visit)
  std::int16_t last_move;  // trick to beat; kPASS == lead position
  std::int8_t side;        // who moves at this node
  std::int8_t my_pts = kSingleGamePts;   // root player's series points (constant/game)
  std::int8_t opp_pts = kSingleGamePts;  // opponent's series points
};
static_assert(sizeof(SearchState) <= 34);

struct SearchConfig {
  float c_puct = 1.5f;
  int sims = 200;
  unsigned seed = 0;  // seeds the weighted-random opponent representative draw
  // Opponent collapsed-class representative selection: training self-play draws
  // it weighted-random (exploration); evaluation/play takes the max-probability
  // member (deterministic, strongest line).
  bool training = true;
  // Series win-probability table. When set, terminal / forced-win / insta-win
  // values become V(resulting series state) instead of 1/0. Null => legacy 1/0.
  // The table must not fall with our points or rise with theirs: win_value() is used as
  // the best case of a position. Turns off proof_beatable, stop_k, frontier and the
  // one-card endgame rule, whose shortcuts look only at who wins.
  const SeriesTable *series = nullptr;
  // Full depth 2 at the root: first every move against every reply, pausing a move
  // while winning against all unchecked replies could not catch the best finished
  // move; then the rest of `sims` goes to the moves with the best values. The move
  // and root_visits() follow the expectimax values, not priors or visit counts.
  bool depth2 = false;
  // How sharply root_visits() prefers better moves: a move worth `tau` less gets
  // 1/e of the share. 0.0455 makes 5 points a factor of 3.
  float tau = 0.0455f;
  // The least likely replies, up to this much probability in total, are not looked
  // at: they count at the net's own value for them. The error in a move's value
  // cannot exceed this.
  float skip_replies = 0.01f;
  // depth2: select_looks() asks for many replies to a move together, for a net that
  // reads them in one row: as many as should be enough to pause the move, going by the
  // net's own reply values, or all of them if it looks like finishing.
  bool blocks = false;
  int block_min = 1;  // ... but at least this many
  // Second phase by breadth, needs `blocks`: follow the replies to a leading move,
  // likeliest first, and look at all our answers to one together; go deeper, into the
  // best answer so far, only once the other replies have had their share of looks.
  bool broad = false;
  // broad: our least likely moves, up to this much probability in total, are not
  // looked at, at positions below the root.
  float skip_moves = 0.05f;
  // Second phase by importance instead of by count, needs `blocks`; replaces `broad`.
  // A line counts with the product of the opponent's reply probabilities along it (our
  // own moves are free choices). Every reply on a line of at least `line_cut` is looked
  // at, and after it all our moves of at least `move_cut`, until no such line is left:
  // forced lines go deep, open positions stay wide. `sims` is only a safety cap.
  // 0: off. Done at 4x, 2x, then 1x line_cut, each time only for root moves within
  // `contender_gap` of the best; a lone leader ends the search.
  float line_cut = 0.0f;
  float move_cut = 0.02f;
  float contender_gap = 0.10f;
  // depth2 move choice: finished root moves within this much of the best value count
  // as tied, and the net's prior breaks the tie (guards against a tiny-prior move
  // winning on noise). 0: off. Changes only best_move(), not root_visits().
  float tie_margin = 0.0f;
  // broad: second phase by UCB over every root move, paused ones included, instead of
  // turns among the top 4/2 finished moves: value + ucb_c * sqrt(ln(T + 1) / (1 + n)),
  // n = the move's second-phase looks, T = theirs in all. A paused move that is picked
  // has its unchecked replies looked at first. No priors. 0: off.
  float ucb_c = 0.0f;
  // broad: second phase picks the root move whose next look could most change the move
  // choice, paused moves included: reach * s * exp(-gap / (reach * s)). reach = product
  // of the opponent's reply probabilities down to where the next look would be asked;
  // gap = the leader's value minus the move's (for the leader: minus the runner-up's);
  // s = flip_spread, how far one look can move a leaf's value. Overrides ucb_c. 0: off.
  float flip_spread = 0.0f;
  // flip_spread: at opponent nodes pick a class of replies first (trick type x rank band
  // 3-7 / 8-J / Q-2) by mass / (looks + 1), then a reply inside it; reach counts the
  // class's whole mass. 0: per reply.
  int flip_group = 0;
  // Single games only: solve the endgame exactly when our cards + 2 * opponent's cards
  // <= endgame. Every move to the end of the hand; the net is asked only for the reply
  // chances at opponent positions whose lines do not all end the same way; the opp1
  // solver values positions where the opponent holds one card. Falls back to the
  // normal search past endgame_calls net calls or endgame_nodes tree nodes. 0: off.
  int endgame = 0;
  int endgame_calls = 600;
  int endgame_nodes = 200000;
  bool endgame_opp1 = true;  // false: no opp1 solver; one-card positions ask the net too
  int reply_group = 8;  // broad: most replies asked for together below the first phase
  // broad: second phase asks, anywhere below the root, the position with the largest
  // relevance x reach x leaf error. relevance of a root move = chance it ends above the
  // leader (normal, gap over the combined room to move of both, Search::uncertainty);
  // at our deeper choices the same chance against our best move there. reach = product
  // of the opponent's reply chances. leaf error = sqrt(v(1 - v)), times mid_err where a
  // trick is still open (someone must follow), since the net is less sure there. A
  // paused root move takes part too. Overrides flip_spread and ucb_c. 0: off.
  int frontier = 0;  // 1: stop when nothing is worth asking; 2: then use the plain broad path; 3: as 2, paused moves left out
  // depth2 second phase: stop once the leader's value - stop_k * its room to move (sd of
  // Search::uncertainty) beats every other finished move's value + stop_k * its room and
  // every paused move's best case. Checked every 16 looks. 0: off (use the whole budget).
  float stop_k = 0.0f;
  float mid_err = 1.0f;
  float fr_sd = 1.0f;  // frontier: scale on room to move in the overtake chances (trace: drift ~0.3 sd)
  // Proven wins (prove_forced_win) at every node of ours: how many moves the
  // opponent could answer a proven line may contain. 0: only unbeatable moves.
  int proof_beatable = 1;
  int proof_hand = 8;  // ... with at most this many cards in our hand; above it 0 (cost: 13 adds ~12% CPU, 8 ~2%)
};

struct Node;

// There are far more of these than nodes, so they are kept small.
struct Edge {
  Edge(int move, float p, Node *c = nullptr)
      : move_id(move), prior(p), child(c) {}
  int move_id;
  float prior;
  Node *child;              // owned by this edge (plain tree)
  float move_value = 0.5f;  // opp-parent edges: NN per-move value q_a baseline
  bool fused_pass = false;  // transition fused a forced kPASS: the edge's token
                            // suffix is {move_id, kPASS} (at most one fuse —
                            // after a fused pass the side to move holds the
                            // lead, where passing is never forced)
};
static_assert(sizeof(Edge) == 24);

// One possible opponent reply before merging; kept so that a node can be unmerged
// when it becomes a child of the root (depth2 only). There can be over a hundred, most of
// what a tree weighs, so with cfg.blocks only children of the root keep them; a deeper
// node that becomes one is looked at again (Node::no_replies).
struct Reply {
  int move_id;
  float prior;
  float move_value;
};

// Hierarchical selection grouping. Opponent nodes use a flat 2-level structure
// (group by trick type via `idx`). Player nodes use a 3-level factored tree:
// Level-1 family groups, each holding Level-2 `sub` subgroups (primary axis:
// rank / straight high card / bomb kicker), each holding leaf edge `idx`.
struct EdgeGroup {
  int key;
  std::vector<int> idx;        // leaf edge indices (Node::edges)
  std::vector<EdgeGroup> sub;  // Level-2 subgroups (player nodes only)
  float prior_sum = 0.0f;
};

struct Node {
  SearchState st;
  bool expanded = false;
  bool terminal = false;
  bool no_replies = false;   // blocks: opponent node whose `replies` were not kept
  bool opened = false;       // broad: our moves here were asked for together
  bool open_done = false;    // frontier: ... and every one of them has its answer
  // Values worked out from the edges and what hangs below, kept until either changes
  // (Search::changed). Bit 0: Search::reply_bound, bit 1: Search::uncertainty.
  mutable std::uint8_t known = 0;
  mutable int bound_next = -1;
  mutable float bound_best = 0.0f, spread_lin = 0.0f, spread_sd = 0.0f;
  int forced_win_move = -1;  // player node we can win from outright (incl. DS8)
  float nn_value = 0.5f;     // leaf estimate, P(root wins)
  float value = 0.5f;        // backed-up expectimax value
  // frontier cache (Search::front_eval), valid while fr_epoch == the search's.
  int fr_epoch = -1, fr_next = -1;
  double fr_score = 0.0, fr_sd = 0.0;
  long N = 0;                // visit count
  std::vector<Edge> edges;
  std::vector<EdgeGroup> groups;  // hierarchical selection over `edges`
  std::vector<Reply> replies;     // depth2, opponent nodes: the merged-away detail
};

struct LeafRequest {
  bool needs_eval = false;
  EvalFeatures feat{};  // owner_to_move says which heads the search will read
};

// Endgame counters over all searches (decisions solved / fallen back, net calls).
extern std::atomic<long> g_eg_solved, g_eg_fallback, g_eg_calls;

// Exact single-game endgame (SearchConfig::endgame). Built from the cards alone;
// only unsettled opponent positions need the net (for reply chances).
class EndgameTree {
public:
  // False if the tree or the number of net calls would pass the caps.
  bool build(const SearchState &root, long node_cap, int call_cap, bool use_opp1 = true);
  // Positions to ask the net about (opponent to move), with their paths from the root.
  const std::vector<EvalFeatures> &requests() const { return req_feats_; }
  void apply(const std::vector<NetEval> &answers);  // in requests() order
  int best_move() const;
  float value() const;

private:
  struct EgNode {
    SearchState st;
    int first = -1, count = 0;  // children: nodes_[first .. first + count)
    int move = -1;              // move into this node
    float prior = 0.0f;         // opponent-parent: chance of this reply
    float value = 0.0f;
    bool known = false;         // value fixed without the net
    bool fused = false;         // a forced pass follows the move
    std::int8_t xmax = 12;      // opponent's last card is at most this rank (opp1)
  };
  void visit(int idx, bool root);
  void collect(int idx, std::vector<int> &path);
  float eval(int idx);
  std::vector<EgNode> nodes_;
  std::vector<int> req_nodes_;
  std::vector<EvalFeatures> req_feats_;
  long visits_ = 0, node_cap_ = 0;
  bool use_opp1_ = true;
  bool over_ = false;
  int root_move_ = -1;  // root is an opp1 lead: the solver's move
};

class Search {
public:
  // `history` = move ids from the GAME START to (and excluding) the root
  // position — the evaluator's prefix. The search only ever appends to it.
  Search(const SearchState &root_state, std::vector<int> history,
         const SearchConfig &cfg);

  LeafRequest select_leaf();
  // Every look that can be made at once; empty when the step needed no net. Each one
  // counts towards the budget, and a step without any counts as one. With cfg.blocks:
  // first all root moves, then replies to one move at a time; with cfg.broad also groups
  // in the second phase. Otherwise the same as select_leaf().
  std::vector<EvalFeatures> select_looks();
  void apply_looks(const std::vector<NetEval> &answers);
  // False once `looks` (made since the last advance_root) are enough. Depth 2
  // always completes its first phase, even past the budget.
  bool wants_more(int looks);
  void apply_eval(const NetEval &e);  // expands the pending leaf + backs up
  void run(Evaluator &ev);
  // Post-search forced extensions. Always runs the (eval-free) forced-WIN proof.
  // When an evaluator is supplied (play/eval path), also runs the NN-valued
  // forced-move expansion: play our provably-unbeatable lead moves and raise the
  // root value to the max over every forced-reachable node (not just the leaves),
  // overriding the root move when a forced line beats the searched value. Self-
  // play passes none (win proof only), keeping its visit-based policy targets.
  void finalize(Evaluator *ev = nullptr);
  // The same with the net's work done in one batch: forced_requests() lists every
  // position finalize() could ask about (a superset: it cannot stop early on a value
  // it does not have yet); finalize_with() then runs finalize() on the answers.
  // An empty list still needs the finalize_with() call.
  std::vector<EvalFeatures> forced_requests();
  void finalize_with(const std::vector<EvalFeatures> &asked,
                     const std::vector<NetEval> &answers);

  // Subtree reuse: walk the real-game move suffix (new_history minus our
  // recorded prefix) down the tree; on a full match the played-out child
  // becomes the root (its subtree + visits survive) and everything else is
  // freed. Any divergence (unresolved edge, opponent representative mismatch)
  // discards the whole tree and starts fresh at `true_next`.
  void advance_root(const SearchState &true_next,
                    const std::vector<int> &new_history);

  // Results.
  int best_move() const;                                 // max-visit (or forced win)
  float root_value() const { return root_->value; }
  // (move_id, visits). depth2: shares by value at `tau` (0: cfg.tau).
  std::vector<std::pair<int, long>> root_visits(float tau = 0.0f) const;
  // Root policy PRIOR as pseudo-counts (move_id, scaled prior). Used by self-play
  // as the policy target / move-sampling distribution when the visit distribution
  // is degenerate (e.g. sims=1, where the single eval only expands the root and no
  // child is visited). Returns the forced-win one-hot when one exists.
  std::vector<std::pair<int, long>> root_prior() const;
  bool root_terminal() const { return root_->terminal; }
  // depth2 trace: where the root choice stands right now. leader: best_move();
  // v_second: best other finished move (-1: none); max_bound: best case of any
  // unfinished root move (2: one not even looked at yet; -1: none); live: unfinished
  // moves whose best case still beats the leader. phase2: the first phase is over.
  struct RootSnap {
    int leader = -1, n_fin = 0, live = 0;
    float v_lead = -1.0f, v_second = -1.0f, max_bound = -1.0f;
    bool phase2 = false;
    float u_lead = -1.0f, s_lead = -1.0f;
    // The best other finished moves by value: move id (-1: none), value, both spreads.
    int o_move[4] = {-1, -1, -1, -1};
    float o_v[4] = {-1, -1, -1, -1}, o_u[4] = {-1, -1, -1, -1}, o_s[4] = {-1, -1, -1, -1};
  };
  RootSnap root_snap() const;
  // Room to move: a position the net values at v may be off by sqrt(v(1-v)), a finished
  // game by 0. An opponent node combines its replies by chance, one of ours is its best
  // looked-at answer; the same at every depth. lin adds the errors up (all move together),
  // sd assumes they are independent: sqrt(sum of (chance x error)^2).
  struct Spread { float lin, sd; };
  Spread uncertainty(const Node *n) const;

  // Introspection (tests).
  std::size_t num_nodes() const { return live_nodes_; }
  std::size_t free_count() const { return free_list_.size(); }
  long root_n() const { return root_->N; }
  int looks() const { return looks_; }
  int phase1_looks() const { return phase1_looks_; }
  const Node *root_node() const { return root_; }
  bool is_finished(const Edge &e) const { return finished(e); }
  const std::vector<int> &history() const { return history_; }

private:
  Node *alloc_node(const SearchState &s);
  // Value (P root wins) of a state in which the root player has just won the
  // game (opponent is the loser holding st.opp_size cards). Series-aware when
  // cfg_.series is set; else 1.0 (legacy single-game objective).
  float win_value(const SearchState &s) const;
  // Value (P root wins) when the opponent has just won (root player is the
  // loser holding hand_size(s.our_hand) cards). 0.0 in the legacy objective.
  float loss_value(const SearchState &s) const;

  // Series: what this hand puts at stake (mean win minus mean loss). Scales tau.
  float stake_ = 1.0f;
  void finalize_terminal(Node *n);
  void expand_player(Node *n, const float *logits);
  void expand_opp(Node *n, const float *move_value, const float *logits, bool keep_replies);
  void build_groups(Node *n);
  void apply_root_forced_win();
  void forced_expand_root(Evaluator &ev);  // NN-valued unbeatable-move extension
  Edge *select_edge(Node *n);
  Node *resolve_child(Node *parent, Edge &e);
  void recompute_value(Node *n);
  struct Bound { float best_case; int next_reply; };  // next_reply -1: all checked
  Bound reply_bound(const Node *n) const;
  // Every change to n's edges, or to a child's value or expansion, ends up here: what is
  // kept in the node (frontier score, reply_bound, uncertainty) is no longer right.
  static void changed(Node *n) { n->fr_epoch = -1; n->known = 0; }
  // Replies from this index on (sorted by probability) are too unlikely to look at.
  int skipped_from(const Node *n) const;
  EvalFeatures features(const Node *n, std::vector<int> path) const;
  // keep_replies: for a child of the root, and everywhere without cfg.blocks.
  void expand(Node *n, const NetEval &e, bool keep_replies);
  // This root move still has to be looked at, for the first time or for its replies.
  static bool unseen(const Edge &e) {
    return !e.child || !e.child->expanded || e.child->no_replies;
  }
  bool finished(const Edge &e) const;  // every reply to this root move is checked
  void unmerge(Node *n);
  Edge *select_ucb(bool finished_only);
  Edge *select_flip();             // flip_spread; null: no move has anything to ask
  double next_reach(const Edge &top);  // flip_spread: reach of the next look below top
  // Second-phase reply to follow among `es`; `w` gets its weight in reach (its prior,
  // or with flip_group its class's mass). Null if `es` is empty.
  Edge *pick_reply(const std::vector<Edge *> &es, double &w) const;
  // First-phase step: the root move to look at next, or null when all are finished
  // or paused. `reply` is the edge index below it, or -1 to look at the move itself.
  // `bar`, if given, gets the value of the best finished move (-1: none yet).
  Edge *next_unchecked(int &reply, float *bar = nullptr);
  Edge *select_contender();
  bool confident() const;  // stop_k: the leader is safe
  // cfg.frontier: score each subtree's best position to ask (see SearchConfig::frontier).
  struct Front { double score = 0.0, sd = 0.0; Edge *next = nullptr; };
  Front front_eval(Node *n);
  double leaf_err(float v, bool mid) const;
  bool ask_frontier(std::vector<EvalFeatures> &out);  // false: nothing worth asking
  // Helpers of select_looks(). ask() adds a child of path_.back() to the batch unless
  // the game is over there; step_into() makes that child the end of the path.
  void ask(Edge &e, std::vector<EvalFeatures> &out);
  void step_into(const Edge &e);
  void step_back();  // undoes step_into()
  // One second-phase step, below `top` (null: select_contender()).
  void ask_broad(std::vector<EvalFeatures> &out, Edge *top = nullptr);
  // line_cut: everything that can be asked now, for all lines at once.
  void ask_lines(std::vector<EvalFeatures> &out);
  void walk_lines(double weight, double cut, std::vector<EvalFeatures> &out);
  void backup();
  void release(Node *n);  // frees n and its whole (detached) subtree

  SearchConfig cfg_;
  std::mt19937 rng_;                             // opponent representative sampling
  std::deque<Node> arena_;                       // stable-address node pool
  std::vector<Node *> free_list_;                // freed slots, reused by alloc_node
  std::size_t live_nodes_ = 0;
  Node *root_ = nullptr;
  Node *pending_ = nullptr;                      // leaf awaiting apply_eval
  std::vector<Node *> batch_;                    // leaves awaiting apply_looks, all
                                                 // children of path_.back()
  std::vector<std::vector<Node *>> batch_paths_;  // line_cut: root..parent of each
  std::vector<Node *> path_;                     // root..leaf for current sim
  std::vector<int> contender_looks_;             // per root edge: second-phase looks
  int stage_ = 0;                                // line_cut: 0, 1, 2 for 4x, 2x, 1x
  bool settled_ = false;                         // line_cut: no line left to look at
  int stop_checked_ = 0;                         // stop_k: looks at the last check
  int fr_epoch_ = 0;                             // frontier: cache stamp, see Node::fr_epoch
  std::vector<int> history_;                     // game start -> root (prefix)
  std::vector<int> path_tokens_;                 // root -> current leaf tokens
  int looks_ = 0;                                // selections since advance_root
  // endgame: 0 not tried yet this decision, 1 normal search, 2 asking, 3 solved.
  int eg_state_ = 0;
  EndgameTree eg_;
  bool try_endgame();
  int phase1_looks_ = -1;                        // looks_ when phase 2 first began
};

// State transition + forced-pass fusion (exposed for unit tests).
SearchState az_transition(const SearchState &s, int move_id);
void normalize_forced_pass(SearchState &s);
int hand_size(const std::array<int, 13> &h);
// Our move `move_id` leaves the opponent no legal reply but a pass.
bool forces_pass(const SearchState &s, int move_id);

// Tablebase / forced-win oracle from the root player's POV. Returns a move when
// the position is provably handled without search: a hand-emptying move, the
// opp-has-1-card tablebase line, or a `find_forced_win` sequence. Used by the
// player for root-skip and (the opp1 part) for in-tree move fixing.
std::optional<int> az_definitive_move(const SearchState &s, bool allow_forced_win,
                                      bool series = false);

// True iff `s` is a lead position from which we can force a win (proven).
bool az_is_forced_win(const SearchState &s, int &first_move);
// prove_forced_win for the side to move, if that is us (else none).
ForcedWin az_proven_win(const SearchState &s, int beatable = 1);

}  // namespace az_search

#endif  // AZ_SEARCH_AZ_SEARCH_H
