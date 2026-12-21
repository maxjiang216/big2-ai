#include "util.h"

#include <algorithm>
#include <cassert>
#include <iostream>
#include <limits>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif
#include <optional>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>

// ---------------------------------------------------------------------------
// Precomputed tables for HandBits-based compute_legal_moves
// ---------------------------------------------------------------------------

// Interleaved rank+amount for bomb kicker checks.
struct SparseReq {
    int8_t count{};
    struct { int8_t rank, amount; } pairs[13];
};

// Check kicker requirements against HandBits.
static inline bool can_play_bits(const HandBits &h, const SparseReq &req) {
    for (int i = 0; i < req.count; ++i) {
        const int r = req.pairs[i].rank;
        const int n = req.pairs[i].amount;
        const uint16_t bit = static_cast<uint16_t>(1u << r);
        bool ok;
        if      (n >= 4) ok = (h.at4 & bit) != 0;
        else if (n >= 3) ok = (h.at3 & bit) != 0;
        else if (n >= 2) ok = (h.at2 & bit) != 0;
        else             ok = (h.at1 & bit) != 0;
        if (!ok) return false;
    }
    return true;
}

// Map Move::Combination enum value to straight level:
// 0 = single straights, 1 = double straights, 2 = triple straights, -1 = not a straight.
static inline int combo_to_straight_level(int combo) {
    if (combo >= 22) return 2;  // kTripleStraight2..kTripleStraight5 (22-25)
    if (combo >= 15) return 1;  // kDoubleStraight2..kDoubleStraight8 (15-21)
    if (combo >= 6)  return 0;  // kStraight5..kStraight13 (6-14)
    return -1;
}

struct HandBitsTables {
    // straight[level][at_mask] = sorted list of playable straight move IDs.
    // Level 0: single straights (at1), 1: double (at2), 2: triple (at3).
    std::vector<std::vector<uint16_t>> straight[3];

    // fh[t][k] = full house move ID with triple rank t and pair rank k (-1 if none).
    int16_t fh[13][13];

    // Bomb groups by base rank.
    struct BombGroup {
        int bare_id{-1};   // bare bomb (no kicker) move ID; -1 = rank can't make bombs
        int base_count{0}; // 4 for standard ranks, 3 for rank 11 if applicable
        struct BombAux { int move_id; SparseReq req; }; // kicker-only requirement
        std::vector<BombAux> aux;
    };
    BombGroup bombs[13];
};

static const HandBitsTables &hand_bits_tables() {
    static const HandBitsTables t = []() {
        HandBitsTables ht;

        // ---- Initialise ----
        for (int lv = 0; lv < 3; ++lv)
            ht.straight[lv].assign(1 << 13, std::vector<uint16_t>{});
        for (int ti = 0; ti < 13; ++ti)
            for (int ki = 0; ki < 13; ++ki)
                ht.fh[ti][ki] = -1;

        // ---- Straight tables ----
        // For each straight move, add its ID to every at-mask that is a
        // superset of its required rank bits.
        for (int mid = kSTRAIGHT5_START; mid < LEGAL_MOVES_SIZE; ++mid) {
            const auto &cost = MOVE_TO_CARDS[mid];
            uint16_t needed = 0;
            int cost_per_rank = 0;
            for (int r = 0; r < 13; ++r) {
                if (cost[r] > 0) {
                    needed |= static_cast<uint16_t>(1u << r);
                    cost_per_rank = cost[r];
                }
            }
            const int level = cost_per_rank - 1; // 0/1/2
            // Iterate all supersets of `needed` within 13 bits.
            const uint16_t complement = static_cast<uint16_t>((~needed) & 0x1FFFu);
            for (uint16_t sup = complement; ; sup = static_cast<uint16_t>((sup - 1) & complement)) {
                ht.straight[level][needed | sup].push_back(static_cast<uint16_t>(mid));
                if (sup == 0) break;
            }
        }

        // ---- Full house table ----
        for (int mid = kFULL_HOUSE_START; mid < kBOMB_START; ++mid) {
            const auto &cost = MOVE_TO_CARDS[mid];
            int t_rank = -1, k_rank = -1;
            for (int r = 0; r < 13; ++r) {
                if (cost[r] == 3) t_rank = r;
                else if (cost[r] == 2) k_rank = r;
            }
            assert(t_rank >= 0 && k_rank >= 0 && t_rank != k_rank);
            ht.fh[t_rank][k_rank] = static_cast<int16_t>(mid);
        }

        // ---- Bomb groups ----
        for (int mid = kBOMB_START; mid < kSTRAIGHT5_START; ++mid) {
            const auto &cost = MOVE_TO_CARDS[mid];
            // Base rank = rank with the most cards in this move.
            int base_rank = -1, base_count = 0;
            for (int r = 0; r < 13; ++r) {
                if (cost[r] > base_count) { base_count = cost[r]; base_rank = r; }
            }
            if (base_rank < 0 || base_count < 3) continue;

            const bool is_bare = (cost[13] == base_count); // no kicker
            auto &bg = ht.bombs[base_rank];
            if (is_bare) {
                bg.bare_id    = mid;
                bg.base_count = base_count;
            } else {
                SparseReq req{};
                for (int r = 0; r < 13; ++r) {
                    if (cost[r] > 0 && r != base_rank)
                        req.pairs[req.count++] = {static_cast<int8_t>(r),
                                                  static_cast<int8_t>(cost[r])};
                }
                bg.aux.push_back({mid, req});
            }
        }
        return ht;
    }();
    return t;
}

char rankToChar(int rank) {
  if (rank == 2 || rank == 15) {
    return '2';
  }
  if (rank < 10) {
    return '0' + rank;
  }
  if (rank == 10) {
    return '0';
  }
  if (rank == 11) {
    return 'J';
  }
  if (rank == 12) {
    return 'Q';
  }
  if (rank == 13) {
    return 'K';
  }
  return 'A';
}

std::vector<int> compute_legal_moves(const HandBits &hand,
                                     const Move &last_move) {
  const auto &tbl = hand_bits_tables();
  std::vector<int> legal;
  legal.reserve(32);

  if (last_move.combination == Move::Combination::kPass) {
    // ---- Lead position ----
    // Singles: one card of any rank
    for (uint16_t b = hand.at1; b; b &= static_cast<uint16_t>(b - 1))
        legal.push_back(kSINGLE_START + __builtin_ctz(b));
    // Pairs: two of any rank (rank 12 has max=1 so at2 bit 12 is always 0)
    for (uint16_t b = hand.at2; b; b &= static_cast<uint16_t>(b - 1))
        legal.push_back(kDOUBLE_START + __builtin_ctz(b));
    // Standalone triples: only ranks 0-10 have triple play IDs
    for (uint16_t b = static_cast<uint16_t>(hand.at3 & 0x07FFu); b;
         b &= static_cast<uint16_t>(b - 1))
        legal.push_back(kTRIPLE_START + __builtin_ctz(b));
    // Full houses: triple rank (0-11) × pair rank (0-11, ≠ triple rank)
    for (uint16_t tb = hand.at3; tb; tb &= static_cast<uint16_t>(tb - 1)) {
        const int t = __builtin_ctz(tb);
        for (uint16_t kb = static_cast<uint16_t>(hand.at2 & ~(1u << t)); kb;
             kb &= static_cast<uint16_t>(kb - 1)) {
            const int16_t fh = tbl.fh[t][__builtin_ctz(kb)];
            if (fh >= 0) legal.push_back(fh);
        }
    }
    // Bombs: grouped by base rank
    for (int b = 0; b < 13; ++b) {
        const auto &bg = tbl.bombs[b];
        if (bg.bare_id < 0) continue;
        const uint16_t base_bit = static_cast<uint16_t>(1u << b);
        const bool avail = (bg.base_count >= 4) ? ((hand.at4 & base_bit) != 0)
                                                 : ((hand.at3 & base_bit) != 0);
        if (!avail) continue;
        legal.push_back(bg.bare_id);
        for (const auto &a : bg.aux)
            if (can_play_bits(hand, a.req)) legal.push_back(a.move_id);
    }
    // Straights: O(1) table lookup per type
    const uint16_t a1 = static_cast<uint16_t>(hand.at1 & 0x1FFFu);
    const uint16_t a2 = static_cast<uint16_t>(hand.at2 & 0x1FFFu);
    const uint16_t a3 = static_cast<uint16_t>(hand.at3 & 0x1FFFu);
    for (uint16_t mid : tbl.straight[0][a1]) legal.push_back(mid);
    for (uint16_t mid : tbl.straight[1][a2]) legal.push_back(mid);
    for (uint16_t mid : tbl.straight[2][a3]) legal.push_back(mid);
    return legal;
  }

  // ---- Response position ----
  legal.push_back(kPASS);

  const int lc = static_cast<int>(last_move.combination);
  const int lr = last_move.rank;
  const int bc = static_cast<int>(Move::Combination::kBomb);

  // Bug fix: Move::rank uses card face values (3=three, 13=K, 14=A, 2=two),
  // but HandBits bit positions are rank indices (0=three, 10=K, 11=A, 12=two).
  // Convert rank → rank_idx before using as a bit shift.
  // The "two" card has face rank 2 but is the highest (rank_idx 12).
  auto rank_to_idx = [](int rank) -> int {
      return (rank == 2) ? 12 : (rank - 3);
  };

  if (lc == static_cast<int>(Move::Combination::kSingle)) {
      const int li = rank_to_idx(lr);
      for (uint16_t b = static_cast<uint16_t>(hand.at1 >> (li + 1)); b;
           b &= static_cast<uint16_t>(b - 1))
          legal.push_back(kSINGLE_START + li + 1 + __builtin_ctz(b));
  } else if (lc == static_cast<int>(Move::Combination::kDouble)) {
      const int li = rank_to_idx(lr);
      for (uint16_t b = static_cast<uint16_t>(hand.at2 >> (li + 1)); b;
           b &= static_cast<uint16_t>(b - 1))
          legal.push_back(kDOUBLE_START + li + 1 + __builtin_ctz(b));
  } else if (lc == static_cast<int>(Move::Combination::kTriple)) {
      const int li = rank_to_idx(lr);
      for (uint16_t b = static_cast<uint16_t>((hand.at3 & 0x07FFu) >> (li + 1)); b;
           b &= static_cast<uint16_t>(b - 1))
          legal.push_back(kTRIPLE_START + li + 1 + __builtin_ctz(b));
  } else if (lc == static_cast<int>(Move::Combination::kFullHouse)) {
      const int li = rank_to_idx(lr);
      for (uint16_t tb = static_cast<uint16_t>(hand.at3 >> (li + 1)); tb;
           tb &= static_cast<uint16_t>(tb - 1)) {
          const int t = li + 1 + __builtin_ctz(tb);
          for (uint16_t kb = static_cast<uint16_t>(hand.at2 & ~(1u << t)); kb;
               kb &= static_cast<uint16_t>(kb - 1)) {
              const int16_t fh = tbl.fh[t][__builtin_ctz(kb)];
              if (fh >= 0) legal.push_back(fh);
          }
      }
  } else if (lc != bc) {
      // Straight response: same width AND same length, higher rank.
      const int level = combo_to_straight_level(lc);
      if (level >= 0) {
          const uint16_t at = (level == 0) ? hand.at1 :
                              (level == 1) ? hand.at2 : hand.at3;
          const auto &mvs = all_moves();
          const Move::Combination last_combo = last_move.combination;
          for (uint16_t mid : tbl.straight[level][at & 0x1FFFu])
              if (mvs[mid].combination == last_combo && mvs[mid].rank > lr)
                  legal.push_back(mid);
      }
  }

  // Bombs: any bomb beats a non-bomb; higher-rank bomb beats lower-rank bomb.
  // `b` below is a rank *index*, so the incoming face rank must be converted
  // (as every branch above does) before it can be used as a floor.
  const int bomb_rank_min = (lc == bc) ? rank_to_idx(lr) : -1;
  for (int b = 0; b < 13; ++b) {
      if (b <= bomb_rank_min) continue;
      const auto &bg = tbl.bombs[b];
      if (bg.bare_id < 0) continue;
      const uint16_t base_bit = static_cast<uint16_t>(1u << b);
      const bool avail = (bg.base_count >= 4) ? ((hand.at4 & base_bit) != 0)
                                               : ((hand.at3 & base_bit) != 0);
      if (!avail) continue;
      legal.push_back(bg.bare_id);
      for (const auto &a : bg.aux)
          if (can_play_bits(hand, a.req)) legal.push_back(a.move_id);
  }

  return legal;
}

std::vector<int> compute_legal_moves(const std::array<int, 13> &hand,
                                     const Move &last_move) {
    return compute_legal_moves(hand_bits_from_counts(hand), last_move);
}

std::vector<int> compute_legal_moves(const std::array<int, 13> &hand, int move_id) {
    return compute_legal_moves(hand_bits_from_counts(hand), Move(move_id));
}

void compute_legal_moves_into(const std::array<int, 13> &hand, int move_id,
                              std::vector<int> &out) {
    out = compute_legal_moves(hand, move_id);
}

void straight_moves_for_pass_masks_into(uint16_t hs, uint16_t hp, uint16_t ht,
                                        std::vector<int> &out) {
    const auto &tbl = hand_bits_tables();
    out.clear();
    for (uint16_t mid : tbl.straight[0][hs & 0x1FFFu]) out.push_back(mid);
    for (uint16_t mid : tbl.straight[1][hp & 0x1FFFu]) out.push_back(mid);
    for (uint16_t mid : tbl.straight[2][ht & 0x1FFFu]) out.push_back(mid);
}

int g_kpass_legal_max_cards = 0;

const std::vector<std::vector<int>> &get_beating_moves() {
  static const std::vector<std::vector<int>> table = [] {
    const auto &moves = all_moves();
    std::vector<std::vector<int>> t(LEGAL_MOVES_SIZE);
    for (int mid = kSINGLE_START; mid < LEGAL_MOVES_SIZE; ++mid) {
      const Move &m = moves[mid];
      for (int mid2 = kSINGLE_START; mid2 < LEGAL_MOVES_SIZE; ++mid2) {
        const Move &m2 = moves[mid2];
        bool beats;
        if (m2.combination == Move::Combination::kBomb)
          beats = (m.combination != Move::Combination::kBomb) ||
                  (m2.rank > m.rank);
        else
          beats = (m2.combination == m.combination) && (m2.rank > m.rank);
        if (beats)
          t[mid].push_back(mid2);
      }
    }
    return t;
  }();
  return table;
}

const std::vector<std::vector<BeatEntry>> &get_beat_entries() {
  static const std::vector<std::vector<BeatEntry>> table = [] {
    const auto &moves = all_moves();
    std::vector<std::vector<BeatEntry>> t(LEGAL_MOVES_SIZE);
    for (int mid = kSINGLE_START; mid < LEGAL_MOVES_SIZE; ++mid) {
      for (int mid2 : get_beating_moves()[mid]) {
        const Move &m2 = moves[mid2];
        if (m2.combination == Move::Combination::kBomb && m2.auxiliary != 0)
          continue;
        const auto &cost = MOVE_TO_CARDS[mid2];
        HandBits needs{};
        for (int r = 0; r < 13; ++r) {
          if (cost[r] >= 1) needs.at1 |= static_cast<uint16_t>(1u << r);
          if (cost[r] >= 2) needs.at2 |= static_cast<uint16_t>(1u << r);
          if (cost[r] >= 3) needs.at3 |= static_cast<uint16_t>(1u << r);
          if (cost[r] >= 4) needs.at4 |= static_cast<uint16_t>(1u << r);
        }
        t[mid].push_back({needs, cost[13]});
      }
    }
    return t;
  }();
  return table;
}

bool opponent_can_respond(int move_id,
                          const std::array<int, 13> &hand,
                          const std::array<int, 13> &discard,
                          int opp_count) {
  HandBits opp_bits{};
  for (int r = 0; r < 13; ++r) {
    int om = max_cards_in_deck_for_rank(r) - hand[r] - discard[r];
    if (om >= 1) opp_bits.at1 |= static_cast<uint16_t>(1u << r);
    if (om >= 2) opp_bits.at2 |= static_cast<uint16_t>(1u << r);
    if (om >= 3) opp_bits.at3 |= static_cast<uint16_t>(1u << r);
    if (om >= 4) opp_bits.at4 |= static_cast<uint16_t>(1u << r);
  }
  return opponent_can_respond(move_id, opp_bits, opp_count);
}

bool opponent_can_respond(int move_id, const HandBits &opp_bits, int opp_count) {
  for (const auto &e : get_beat_entries()[move_id]) {
    if (opp_count < e.count) continue;
    if ((e.needs.at1 & opp_bits.at1) == e.needs.at1 &&
        (e.needs.at2 & opp_bits.at2) == e.needs.at2 &&
        (e.needs.at3 & opp_bits.at3) == e.needs.at3 &&
        (e.needs.at4 & opp_bits.at4) == e.needs.at4)
      return true;
  }
  return false;
}

namespace {

// Forced-win recursion context. Invariant during recursion: opp_bits and
// opp_count never change (each forced move moves cards from hand to discard
// so opp_max = const - hand - discard is algebraically conserved; opp passes
// so its count is unchanged). Hoisting opp_bits to the top-level avoids
// rebuilding it from arrays on every per-move can-respond check.
struct ForcedWinCtx {
  HandBits opp_bits;
  int opp_count;
  // Hands already shown to have no forced win (the answer depends only on the
  // hand). Without it a failing search tries every order of the unbeatable moves,
  // which explodes against a 1-2 card opponent with a hand full of pairs.
  mutable std::unordered_set<std::uint64_t> failed;
  std::uint64_t start = 0;  // never seen twice: not stored, so most calls allocate nothing
};

std::uint64_t pack_hand(const std::array<int, 13> &hand) {
  std::uint64_t k = 0;
  for (int r = 0; r < 13; ++r) k = k << 3 | (std::uint64_t)hand[r];
  return k;
}

std::optional<std::vector<int>>
find_forced_win_inner(const std::array<int, 13> &hand,
                       const ForcedWinCtx &ctx) {
  int hand_size = 0;
  for (int c : hand) hand_size += c;
  const std::uint64_t key = pack_hand(hand);
  if (ctx.failed.count(key)) return std::nullopt;

  const Move pass_sentinel(Move::Combination::kPass);
  std::vector<int> legal = compute_legal_moves(hand, pass_sentinel);
  legal.erase(std::remove(legal.begin(), legal.end(), kPASS), legal.end());
  std::sort(legal.begin(), legal.end(), [](int a, int b) {
    int ca = MOVE_TO_CARDS[a][13];
    int cb = MOVE_TO_CARDS[b][13];
    if (ca != cb) return ca > cb;
    return a < b;
  });

  for (int mid : legal) {
    int cards = MOVE_TO_CARDS[mid][13];
    if (cards == hand_size)
      return std::vector<int>{mid};
    if (!opponent_can_respond(mid, ctx.opp_bits, ctx.opp_count)) {
      const auto &cost = MOVE_TO_CARDS[mid];
      std::array<int, 13> new_hand = hand;
      for (int r = 0; r < 13; ++r) new_hand[r] -= cost[r];
      auto rest = find_forced_win_inner(new_hand, ctx);
      if (rest) {
        rest->insert(rest->begin(), mid);
        return rest;
      }
    }
  }
  if (key != ctx.start) ctx.failed.insert(key);
  return std::nullopt;
}

}  // namespace

std::optional<std::vector<int>>
find_forced_win(const std::array<int, 13> &hand,
                const std::array<int, 13> &discard,
                int opp_count) {
  ForcedWinCtx ctx;
  ctx.opp_count = opp_count;
  ctx.opp_bits = HandBits{};
  for (int r = 0; r < 13; ++r) {
    int om = max_cards_in_deck_for_rank(r) - hand[r] - discard[r];
    if (om <= 0) continue;
    ctx.opp_bits.at1 |= static_cast<uint16_t>(1u << r);
    if (om >= 2) ctx.opp_bits.at2 |= static_cast<uint16_t>(1u << r);
    if (om >= 3) ctx.opp_bits.at3 |= static_cast<uint16_t>(1u << r);
    if (om >= 4) ctx.opp_bits.at4 |= static_cast<uint16_t>(1u << r);
  }
  ctx.start = pack_hand(hand);
  return find_forced_win_inner(hand, ctx);
}

namespace {

struct ProofKey {
  std::uint64_t a, b;
  bool operator==(const ProofKey &o) const { return a == o.a && b == o.b; }
};
struct ProofKeyHash {
  std::size_t operator()(const ProofKey &k) const {
    return (std::size_t)(k.a * 0x9E3779B97F4A7C15ull ^ (k.b + 0x632BE59BD9B4E019ull + (k.a << 6)));
  }
};

HandBits possible_bits(const std::array<int, 13> &hand, const std::array<int, 13> &discard) {
  HandBits b{};
  for (int r = 0; r < 13; ++r) {
    const int om = max_cards_in_deck_for_rank(r) - hand[r] - discard[r];
    if (om <= 0) continue;
    b.at1 |= static_cast<uint16_t>(1u << r);
    if (om >= 2) b.at2 |= static_cast<uint16_t>(1u << r);
    if (om >= 3) b.at3 |= static_cast<uint16_t>(1u << r);
    if (om >= 4) b.at4 |= static_cast<uint16_t>(1u << r);
  }
  return b;
}

struct Prover {
  int budget;
  // Results by position; a failure for lack of budget is stored too, which only
  // makes the proof less complete, never wrong.
  std::unordered_map<ProofKey, int, ProofKeyHash> memo;

  // Us to move: the fewest cards we can hold them to when we go out, -1 if unproven.
  int ours(const std::array<int, 13> &hand, const std::array<int, 13> &discard, int opp,
           int last, int k, int *move_out) {
    const ProofKey key{pack_hand(hand) | (std::uint64_t)opp << 39 | (std::uint64_t)k << 45,
                       pack_hand(discard) | (std::uint64_t)last << 39};
    if (!move_out) {
      auto it = memo.find(key);
      if (it != memo.end()) return it->second;
    }
    if (--budget < 0) return -1;
    int hs = 0;
    for (int c : hand) hs += c;
    std::vector<int> legal = compute_legal_moves(hand, last);
    legal.erase(std::remove(legal.begin(), legal.end(), kPASS), legal.end());
    std::sort(legal.begin(), legal.end(), [](int x, int y) {
      const int cx = MOVE_TO_CARDS[x][13], cy = MOVE_TO_CARDS[y][13];
      return cx != cy ? cx > cy : x < y;
    });
    const HandBits ob = possible_bits(hand, discard);
    int best = -1, best_move = -1;
    for (int m : legal) {
      if (MOVE_TO_CARDS[m][13] == hs) { best = opp; best_move = m; break; }
      std::array<int, 13> nh = hand, nd = discard;
      for (int r = 0; r < 13; ++r) { nh[r] -= MOVE_TO_CARDS[m][r]; nd[r] += MOVE_TO_CARDS[m][r]; }
      int v;
      if (!opponent_can_respond(m, ob, opp)) v = ours(nh, nd, opp, kPASS, k, nullptr);
      else if (k == 0) continue;
      else v = theirs(nh, nd, opp, m, k - 1);
      if (v > best) {
        best = v;
        best_move = m;
        if (best == opp) break;  // they cannot be held to more
      }
    }
    memo[key] = best;
    if (move_out) *move_out = best_move;
    return best;
  }

  // Them to move, answering our move m: the worst case over everything they could do.
  int theirs(const std::array<int, 13> &hand, const std::array<int, 13> &discard, int opp,
             int m, int k) {
    int worst = ours(hand, discard, opp, kPASS, k, nullptr);  // they pass
    if (worst < 0) return -1;
    for (int r : compute_possible_moves(hand, discard, opp, Move(m), false)) {
      if (r == kPASS) continue;
      const int c = MOVE_TO_CARDS[r][13];
      if (c >= opp) return -1;  // they go out
      std::array<int, 13> nd = discard;
      for (int i = 0; i < 13; ++i) nd[i] += MOVE_TO_CARDS[r][i];
      const int v = ours(hand, nd, opp - c, r, k, nullptr);
      if (v < 0) return -1;
      worst = std::min(worst, v);
    }
    return worst;
  }
};

}  // namespace

ForcedWin prove_forced_win(const std::array<int, 13> &hand,
                           const std::array<int, 13> &discard, int opp_count,
                           int last_move, int beatable, int budget) {
  Prover p{budget, {}};
  ForcedWin out;
  int move = -1;
  const int left = p.ours(hand, discard, opp_count, last_move, beatable, &move);
  if (left >= 0) { out.move = move; out.opp_left = left; }
  return out;
}

std::vector<int> compute_possible_moves_reference(const std::array<int, 13> &player_hand,
                                        const std::array<int, 13> &discard_pile,
                                        int opponent_card_count,
                                        const Move &last_move,
                                        bool exclude_bombs) {
  std::vector<int> possible_moves;
  possible_moves.reserve(32);
  if (last_move.combination != Move::Combination::kPass) {
    possible_moves.push_back(kPASS);
  }
  const auto &moves = all_moves();
  for (int move_id = kSINGLE_START; move_id < LEGAL_MOVES_SIZE; ++move_id) {
    const Move &move = moves[move_id];
    if (exclude_bombs && move.combination == Move::Combination::kBomb)
      continue;
    if (last_move.combination != Move::Combination::kPass) {
      if (move.combination != Move::Combination::kBomb) {
        if (move.combination != last_move.combination ||
            move.rank <= last_move.rank)
          continue;
      } else {
        if (last_move.combination == Move::Combination::kBomb &&
            move.rank <= last_move.rank)
          continue;
      }
    }
    bool is_legal = opponent_card_count >= MOVE_TO_CARDS[move_id][13];
    if (is_legal) {
      for (int rank = 0; rank < 13; ++rank) {
        const int unseen =
            max_cards_in_deck_for_rank(rank) - player_hand[rank] -
            discard_pile[rank];
        if (unseen < MOVE_TO_CARDS[move_id][rank]) {
          is_legal = false;
          break;
        }
      }
    }
    if (is_legal)
      possible_moves.push_back(move_id);
  }
  return possible_moves;
}

namespace {

// Thermometer encoding packed into one 64-bit word: bits [16n, 16n+13) hold
// "rank r has >= n+1 cards". For counts c, t ⊆ T(u) iff c[r] <= u[r] ∀r, so a
// 13-rank compare loop collapses into one AND per move.
inline uint64_t thermo64(const HandBits &h) {
  return uint64_t(h.at1) | (uint64_t(h.at2) << 16) | (uint64_t(h.at3) << 32) |
         (uint64_t(h.at4) << 48);
}

constexpr int kNumCombos = 26;
static_assert(static_cast<int>(Move::Combination::kTripleStraight5) == kNumCombos - 1,
              "kNumCombos must cover every Move::Combination");

struct PossibleMoveTables {
  // Structure-of-arrays over move ids, 64-bit lanes so the AVX-512 path can
  // load 8 moves per vector. Padded so a full vector never reads past the end.
  static constexpr int kPadded = LEGAL_MOVES_SIZE + 8;
  alignas(64) uint64_t need[kPadded];
  alignas(64) int64_t count[kPadded];
  alignas(64) int64_t rank[kPadded];
  int8_t combo[LEGAL_MOVES_SIZE];
  // Move ids are grouped by combination: combo c occupies [range_lo, range_hi).
  int range_lo[kNumCombos];
  int range_hi[kNumCombos];
};

const PossibleMoveTables &possible_move_tables() {
  static const PossibleMoveTables t = [] {
    PossibleMoveTables pt{};
    const auto &moves = all_moves();
    for (int mid = 0; mid < LEGAL_MOVES_SIZE; ++mid) {
      std::array<int, 13> c{};
      for (int r = 0; r < 13; ++r) c[r] = MOVE_TO_CARDS[mid][r];
      pt.need[mid] = thermo64(hand_bits_from_counts(c));
      pt.count[mid] = MOVE_TO_CARDS[mid][13];
      pt.combo[mid] = static_cast<int8_t>(moves[mid].combination);
      pt.rank[mid] = moves[mid].rank;
    }
    for (int c = 0; c < kNumCombos; ++c) pt.range_lo[c] = pt.range_hi[c] = 0;
    for (int mid = LEGAL_MOVES_SIZE - 1; mid >= 0; --mid) {
      const int c = pt.combo[mid];
      if (pt.range_hi[c] == 0) pt.range_hi[c] = mid + 1;
      pt.range_lo[c] = mid;
    }
    for (int mid = 0; mid < LEGAL_MOVES_SIZE; ++mid)  // contiguity check
      assert(mid >= pt.range_lo[pt.combo[mid]] && mid < pt.range_hi[pt.combo[mid]]);
    return pt;
  }();
  return t;
}

}  // namespace

std::vector<int> compute_possible_moves(const std::array<int, 13> &player_hand,
                                        const std::array<int, 13> &discard_pile,
                                        int opponent_card_count,
                                        const Move &last_move,
                                        bool exclude_bombs) {
  const auto &pt = possible_move_tables();
  std::array<int, 13> unseen{};
  for (int r = 0; r < 13; ++r) {
    const int u = max_cards_in_deck_for_rank(r) - player_hand[r] - discard_pile[r];
    if (u < 0) return compute_possible_moves_reference(  // corrupt state
        player_hand, discard_pile, opponent_card_count, last_move, exclude_bombs);
    unseen[r] = u;
  }
  const uint64_t missing = ~thermo64(hand_bits_from_counts(unseen));

  const int bomb = static_cast<int>(Move::Combination::kBomb);
  const int lc = static_cast<int>(last_move.combination);
  const int lr = last_move.rank;

  int buf[PossibleMoveTables::kPadded + 1];
  int n = 0;
  // Appends ids in [lo, hi) the opponent could hold; `beat_rank` filters to
  // strictly higher ranks (INT_MIN disables it).
  auto scan = [&](int lo, int hi, int beat_rank) {
    int mid = lo;
#if defined(__AVX512F__) && defined(__AVX512VL__)
    const __m512i vmissing = _mm512_set1_epi64(static_cast<long long>(missing));
    const __m512i vopp = _mm512_set1_epi64(opponent_card_count);
    const __m512i vbeat = _mm512_set1_epi64(beat_rank);
    const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    for (; mid < hi; mid += 8) {
      __mmask8 k = _mm512_testn_epi64_mask(_mm512_loadu_si512(pt.need + mid), vmissing);
      k &= _mm512_cmple_epi64_mask(_mm512_loadu_si512(pt.count + mid), vopp);
      k &= _mm512_cmpgt_epi64_mask(_mm512_loadu_si512(pt.rank + mid), vbeat);
      if (hi - mid < 8) k &= static_cast<__mmask8>((1u << (hi - mid)) - 1);
      _mm256_mask_compressstoreu_epi32(buf + n, k,
                                       _mm256_add_epi32(lane, _mm256_set1_epi32(mid)));
      n += __builtin_popcount(k);
    }
#endif
    for (; mid < hi; ++mid)
      if ((pt.need[mid] & missing) == 0 &&
          pt.count[mid] <= opponent_card_count && pt.rank[mid] > beat_rank)
        buf[n++] = mid;
  };
  auto result = [&] { return std::vector<int>(buf, buf + n); };
  constexpr int kAny = std::numeric_limits<int>::min();
  const int bomb_lo = pt.range_lo[bomb], bomb_hi = pt.range_hi[bomb];

  if (lc == static_cast<int>(Move::Combination::kPass)) {
    // Ids are grouped by combination, so skipping the bomb block keeps order.
    scan(kSINGLE_START, bomb_lo, kAny);
    if (!exclude_bombs) scan(bomb_lo, bomb_hi, kAny);
    scan(bomb_hi, LEGAL_MOVES_SIZE, kAny);
    return result();
  }
  buf[n++] = kPASS;
  if (lc == bomb) {
    if (!exclude_bombs) scan(bomb_lo, bomb_hi, lr);
    return result();
  }
  const bool combo_first = pt.range_lo[lc] < bomb_lo;
  if (combo_first) scan(pt.range_lo[lc], pt.range_hi[lc], lr);
  if (!exclude_bombs) scan(bomb_lo, bomb_hi, kAny);
  if (!combo_first) scan(pt.range_lo[lc], pt.range_hi[lc], lr);
  return result();
}
