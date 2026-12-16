// AndyBot, a UCI chess engine. Copyright (C) 2026 Hyeonung Cho.
//
// AndyBot is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
// License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
// later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
// (the LICENSE file) for details. Credits to the engines AndyBot builds on are in README.md.

constexpr int WHITE = 0;
constexpr int BLACK = 1;
constexpr std::uint8_t CWK = 1 << 0;
constexpr std::uint8_t CWQ = 1 << 1;
constexpr std::uint8_t CBK = 1 << 2;
constexpr std::uint8_t CBQ = 1 << 3;
constexpr int INF = 100000000;
constexpr int MATE = 30000;
constexpr const char* STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

const std::array<std::array<std::uint64_t, 64>, 12> ZOBRIST_PIECE = []() {
    std::array<std::array<std::uint64_t, 64>, 12> t{};
    std::uint64_t seed = 0x8a5cd789635d2dffULL;
    for (int pi = 0; pi < 12; ++pi) {
        for (int sq = 0; sq < 64; ++sq) {
            seed = splitmix64(seed);
            t[pi][sq] = seed;
        }
    }
    return t;
}();

const std::array<std::uint64_t, 4> ZOBRIST_CASTLING = []() {
    std::array<std::uint64_t, 4> t{};
    std::uint64_t seed = 0x3b2f6a95c4017ef1ULL;
    for (int i = 0; i < 4; ++i) {
        seed = splitmix64(seed);
        t[i] = seed;
    }
    return t;
}();

const std::array<std::uint64_t, 16> ZOBRIST_CASTLING_STATE = []() {
    std::array<std::uint64_t, 16> table{};
    for (int rights = 0; rights < 16; ++rights) {
        std::uint64_t value = 0;
        for (int bit = 0; bit < 4; ++bit)
            if (rights & (1 << bit)) value ^= ZOBRIST_CASTLING[bit];
        table[rights] = value;
    }
    return table;
}();

const std::array<std::uint64_t, 64> ZOBRIST_EP = []() {
    std::array<std::uint64_t, 64> t{};
    std::uint64_t seed = 0x91fa13792a4b53d7ULL;
    for (int sq = 0; sq < 64; ++sq) {
        seed = splitmix64(seed);
        t[sq] = seed;
    }
    return t;
}();

const std::uint64_t ZOBRIST_STM = splitmix64(0x5f8e6a44d31c0b29ULL);

// 8-byte aligned Move: copied with a single load and store.
struct alignas(8) Move {
    std::int8_t from = -1;
    std::int8_t to = -1;
    char promo = 0;
    bool cap = false;
    bool ep = false;
    bool castle = false;
    bool dbl = false;

    constexpr Move() noexcept = default;
    constexpr Move(int f, int t, char p, bool c, bool e, bool cs, bool d) noexcept
        : from(static_cast<std::int8_t>(f)), to(static_cast<std::int8_t>(t)),
          promo(p), cap(c), ep(e), castle(cs), dbl(d) {}
};

// Fixed-capacity move list: generating moves at a search node needs no heap allocation.
struct MoveList {
    // Any material (parse_fen asks only for one king per side): a square can be reached by at most 16 moves, the
    // nearest piece on each of its 8 lines and 8 knights, and a piece has at most 27 moves (the king 10, with
    // castling). With n pieces that is at most min(27 * (n - 1) + 10, 16 * (64 - n)) <= 631, plus three more
    // promotion pieces for each of at most 24 pawn moves to the last rank: 703.
    static constexpr std::size_t CAPACITY = 703;
    static_assert(std::is_trivially_destructible_v<Move>,
                  "lazy MoveList storage requires trivial Move destruction");
    union Storage {
        Move data[CAPACITY];
        Storage() noexcept {}
        ~Storage() noexcept {}
    } storage_;
    std::size_t size_ = 0;

    inline Move* data_ptr() noexcept { return storage_.data; }
    inline const Move* data_ptr() const noexcept { return storage_.data; }

    inline std::size_t size() const noexcept { return size_; }
    inline void resize(std::size_t n) noexcept { size_ = n; }

    inline Move& operator[](std::size_t i) noexcept { return data_ptr()[i]; }

    inline void push_back(const Move& m) noexcept {
        ::new (static_cast<void*>(data_ptr() + size_)) Move(m);
        ++size_;
    }

    inline Move* begin() noexcept { return data_ptr(); }
    inline Move* end() noexcept { return data_ptr() + size_; }
    inline const Move* begin() const noexcept { return data_ptr(); }
    inline const Move* end() const noexcept { return data_ptr() + size_; }
};

struct Undo {
    Move m;
    char moved = '.';
    char captured = '.';
    // color * 6 + kind, or 255 for no piece.
    std::uint8_t moved_code = 255;
    std::uint8_t captured_code = 255;
    std::uint8_t castling = 0;
    int ep = -1;
    int halfmove = 0;
    int kw = -1;
    int kb = -1;
    std::uint64_t hash = 0ULL;
};

struct Board {
    std::array<char, 64> sq{};
    int stm = WHITE;
    std::uint8_t castling = 0;
    int ep = -1;
    int halfmove = 0;
    int king[2] = {-1, -1};
    std::uint64_t hash = 0ULL;

    // Bitboard view — kept in sync with sq[] by parse_fen + make/unmake.
    // pieces[color][kind]: kind = 0=pawn, 1=knight, 2=bishop, 3=rook, 4=queen, 5=king.
    bb::Bitboard pieces[2][6] = {};
    bb::Bitboard color_occ[2] = {0, 0};
    bb::Bitboard occ = 0;
};

// Mailbox piece char -> code = color * 6 + kind (kind: 0=P,1=N,2=B,3=R,4=Q,5=K), -1 otherwise. Indexes the
// continuation and capture histories and the Zobrist piece keys.
inline int piece_index(char p) {
    return piece_info(p).code;
}


void sync_bitboards(Board& b) {
    for (int c = 0; c < 2; ++c) {
        for (int k = 0; k < 6; ++k) b.pieces[c][k] = 0;
        b.color_occ[c] = 0;
    }
    b.occ = 0;
    for (int sq = 0; sq < 64; ++sq) {
        const PieceInfo& info = piece_info(b.sq[sq]);
        if (info.code >= 0) {
            const int color = info.color, kind = info.kind;
            const bb::Bitboard mask = bb::sq_bb(sq);
            b.pieces[color][kind] |= mask;
            b.color_occ[color] |= mask;
            b.occ |= mask;
        }
    }
}

std::uint64_t compute_full_hash(const Board& b);

constexpr int MAX_PLY = 256;
constexpr std::uint8_t TT_EXACT = 0;
constexpr std::uint8_t TT_LOWER = 1;
constexpr std::uint8_t TT_UPPER = 2;

constexpr int TT_NO_STATIC_EVAL = 32767;

struct TTEntry {
    int depth = -1;
    int score = 0;
    int best_key = -1;
    int static_eval = TT_NO_STATIC_EVAL;
    std::uint8_t bound = TT_EXACT;
};

int file_of(int s) { return s & 7; }
int rank_of(int s) { return s >> 3; }
bool onb(int s) { return s >= 0 && s < 64; }

int promo_code(char p) {
    switch (piece_info(p).lower) {
        case 'q': return 1;
        case 'r': return 2;
        case 'b': return 3;
        case 'n': return 4;
        default: return 0;
    }
}

int move_key(const Move& m) {
    return (m.from & 63) | ((m.to & 63) << 6) | ((promo_code(m.promo) & 7) << 12);
}
constexpr int MAX_MOVE_KEY = (4 << 12) | (63 << 6) | 63;  // the largest move_key

std::string sq_to_uci(int s) {
    std::string o;
    o.push_back(static_cast<char>('a' + file_of(s)));
    o.push_back(static_cast<char>('1' + rank_of(s)));
    return o;
}

int uci_to_sq(const std::string& s) {
    if (s.size() != 2) return -1;
    if (s[0] < 'a' || s[0] > 'h' || s[1] < '1' || s[1] > '8') return -1;
    return (s[1] - '1') * 8 + (s[0] - 'a');
}

std::string mv_to_uci(const Move& m) {
    std::string s = sq_to_uci(m.from) + sq_to_uci(m.to);
    if (m.promo) s.push_back(piece_info(m.promo).lower);
    return s;
}

bool parse_fen(const std::string& fen_in, Board& b) {
    const std::string fen = (fen_in == "startpos") ? STARTPOS_FEN : fen_in;
    auto parts = split_ws(fen);
    if (parts.size() < 2) return false;
    b = Board{};
    b.sq.fill('.');

    std::vector<std::string> ranks;
    { std::stringstream ss(parts[0]); std::string r; while (std::getline(ss, r, '/')) ranks.push_back(r); }
    if (ranks.size() != 8) return false;

    for (int fr = 0; fr < 8; ++fr) {
        int f = 0;
        for (char ch : ranks[fr]) {
            if (std::isdigit(static_cast<unsigned char>(ch)) != 0) { f += (ch - '0'); continue; }
            if (f > 7 || piece_info(ch).code < 0) return false;
            const int s = (7 - fr) * 8 + f;
            b.sq[s] = ch;
            if (ch == 'K') b.king[WHITE] = s;
            if (ch == 'k') b.king[BLACK] = s;
            ++f;
        }
        if (f != 8) return false;
    }
    sync_bitboards(b);
    // Any material, as long as each side has one king and no pawn stands on the first or last rank.
    if ((b.pieces[WHITE][0] | b.pieces[BLACK][0]) & (bb::RANK_1_BB | bb::RANK_8_BB)) return false;
    if (bb::popcount(b.pieces[WHITE][5]) != 1 || bb::popcount(b.pieces[BLACK][5]) != 1) return false;

    if (parts[1] != "w" && parts[1] != "b") return false;
    b.stm = (parts[1] == "b") ? BLACK : WHITE;
    if (parts.size() > 2) {
        if (parts[2].find('K') != std::string::npos) b.castling |= CWK;
        if (parts[2].find('Q') != std::string::npos) b.castling |= CWQ;
        if (parts[2].find('k') != std::string::npos) b.castling |= CBK;
        if (parts[2].find('q') != std::string::npos) b.castling |= CBQ;
    }
    // A castling right needs its king and rook on their home squares (standard chess only).
    if (b.sq[4] != 'K' || b.sq[7] != 'R') b.castling &= ~CWK;
    if (b.sq[4] != 'K' || b.sq[0] != 'R') b.castling &= ~CWQ;
    if (b.sq[60] != 'k' || b.sq[63] != 'r') b.castling &= ~CBK;
    if (b.sq[60] != 'k' || b.sq[56] != 'r') b.castling &= ~CBQ;
    // An en-passant square needs the pawn that just made the double step in front of it, and empty squares behind.
    b.ep = parts.size() > 3 ? uci_to_sq(parts[3]) : -1;
    if (b.ep >= 0) {
        const bool white_to_move = b.stm == WHITE;
        const int pawn_sq = white_to_move ? b.ep - 8 : b.ep + 8;
        const bool ok = rank_of(b.ep) == (white_to_move ? 5 : 2) && b.sq[b.ep] == '.'
                        && b.sq[white_to_move ? b.ep + 8 : b.ep - 8] == '.' && b.sq[pawn_sq] == (white_to_move ? 'p' : 'P');
        if (!ok) b.ep = -1;
    }
    b.halfmove = (parts.size() > 4) ? parse_int(parts[4], 0, 1000).value_or(0) : 0;  // past 100 it is a draw anyway
    b.hash = compute_full_hash(b);
    return true;
}

void hash_toggle_piece(std::uint64_t& h, char p, int sq) {
    const int idx = piece_index(p);
    if (idx >= 0) h ^= ZOBRIST_PIECE[idx][sq];
}

void hash_toggle_castling(std::uint64_t& h, std::uint8_t castling) {
    h ^= ZOBRIST_CASTLING_STATE[castling];
}

void hash_toggle_ep(std::uint64_t& h, int ep_sq) {
    if (onb(ep_sq)) h ^= ZOBRIST_EP[ep_sq];
}

void hash_toggle_stm(std::uint64_t& h) {
    h ^= ZOBRIST_STM;
}

std::uint64_t compute_full_hash(const Board& b) {
    std::uint64_t h = 0ULL;
    for (int sq = 0; sq < 64; ++sq) {
        hash_toggle_piece(h, b.sq[sq], sq);
    }
    hash_toggle_castling(h, b.castling);
    hash_toggle_ep(h, b.ep);
    if (b.stm == BLACK) hash_toggle_stm(h);
    return h;
}

// Defined with the bitboard move generator in movegen.inc.
bool is_square_attacked_bb(const Board& b, int sq, int by_color);
[[gnu::always_inline]] inline bool incheck(const Board& b, int c) {
    return is_square_attacked_bb(b, b.king[c], c ^ 1);
}

inline void bb_remove(Board& b, int color, int kind, int sq) {
    const bb::Bitboard mask = bb::sq_bb(sq);
    b.pieces[color][kind] &= ~mask;
    b.color_occ[color]    &= ~mask;
    b.occ                 &= ~mask;
}
inline void bb_add(Board& b, int color, int kind, int sq) {
    const bb::Bitboard mask = bb::sq_bb(sq);
    b.pieces[color][kind] |= mask;
    b.color_occ[color]    |= mask;
    b.occ                 |= mask;
}

// Rook squares of a castling move, from the king's target square (g1, c1, g8, c8).
inline bool castle_rook_squares(int king_to, int& rook_from, int& rook_to) {
    switch (king_to) {
        case 6:  rook_from = 7;  rook_to = 5;  return true;
        case 2:  rook_from = 0;  rook_to = 3;  return true;
        case 62: rook_from = 63; rook_to = 61; return true;
        case 58: rook_from = 56; rook_to = 59; return true;
        default: return false;
    }
}

void makemove(Board& b, const Move& m, Undo& u) {
    const int us = b.stm;
    const int cap_sq = m.ep ? ((us == WHITE) ? (m.to - 8) : (m.to + 8)) : m.to;
    u.m = m; u.castling = b.castling; u.ep = b.ep; u.halfmove = b.halfmove; u.kw = b.king[WHITE]; u.kb = b.king[BLACK]; u.hash = b.hash;
    u.moved = b.sq[m.from];
    u.captured = b.sq[cap_sq];
    u.moved_code = static_cast<std::uint8_t>(piece_info(u.moved).code);
    u.captured_code = static_cast<std::uint8_t>(piece_info(u.captured).code);

    std::uint64_t h = b.hash;
    hash_toggle_stm(h);
    hash_toggle_ep(h, b.ep);
    hash_toggle_castling(h, b.castling);

    hash_toggle_piece(h, u.moved, m.from);
    hash_toggle_piece(h, u.captured, cap_sq);  // nothing for '.'

    b.ep = -1;
    b.sq[m.from] = '.';
    if (m.ep) b.sq[cap_sq] = '.';

    const char put = m.promo ? ((us == WHITE) ? piece_info(m.promo).upper : piece_info(m.promo).lower) : u.moved;
    b.sq[m.to] = put;
    hash_toggle_piece(h, put, m.to);

    int rook_from = -1, rook_to = -1;
    if (m.castle && castle_rook_squares(m.to, rook_from, rook_to)) {
        const char rook = b.sq[rook_from];
        hash_toggle_piece(h, rook, rook_from);
        b.sq[rook_to] = rook; b.sq[rook_from] = '.';
        hash_toggle_piece(h, rook, rook_to);
    }

    if (piece_info(u.moved).lower == 'k') b.king[us] = m.to;
    if (m.dbl) b.ep = (us == WHITE) ? (m.from + 8) : (m.from - 8);

    if (u.moved == 'K') b.castling &= static_cast<std::uint8_t>(~(CWK | CWQ));
    if (u.moved == 'k') b.castling &= static_cast<std::uint8_t>(~(CBK | CBQ));
    if (u.moved == 'R') { if (m.from == 0) b.castling &= static_cast<std::uint8_t>(~CWQ); if (m.from == 7) b.castling &= static_cast<std::uint8_t>(~CWK); }
    if (u.moved == 'r') { if (m.from == 56) b.castling &= static_cast<std::uint8_t>(~CBQ); if (m.from == 63) b.castling &= static_cast<std::uint8_t>(~CBK); }

    if (!m.ep) {
        if (u.captured == 'R') { if (m.to == 0) b.castling &= static_cast<std::uint8_t>(~CWQ); if (m.to == 7) b.castling &= static_cast<std::uint8_t>(~CWK); }
        if (u.captured == 'r') { if (m.to == 56) b.castling &= static_cast<std::uint8_t>(~CBQ); if (m.to == 63) b.castling &= static_cast<std::uint8_t>(~CBK); }
    }

    b.halfmove = (piece_info(u.moved).lower == 'p' || u.captured != '.') ? 0 : (b.halfmove + 1);
    b.stm ^= 1;
    hash_toggle_castling(h, b.castling);
    hash_toggle_ep(h, b.ep);
    b.hash = h;

    // Incremental bitboard update from the piece codes cached in u.
    const int mover_kind = u.moved_code % 6;
    bb_remove(b, us, mover_kind, m.from);
    if (u.captured_code != 255) bb_remove(b, u.captured_code / 6, u.captured_code % 6, cap_sq);
    bb_add(b, us, m.promo ? piece_info(m.promo).kind : mover_kind, m.to);
    if (rook_from >= 0) {
        bb_remove(b, us, 3, rook_from);
        bb_add(b, us, 3, rook_to);
    }
}

void unmakemove(Board& b, const Undo& u) {
    const Move& m = u.m;
    b.stm ^= 1;
    const int us = b.stm;
    const int cap_sq = m.ep ? ((us == WHITE) ? (m.to - 8) : (m.to + 8)) : m.to;
    b.castling = u.castling; b.ep = u.ep; b.halfmove = u.halfmove; b.king[WHITE] = u.kw; b.king[BLACK] = u.kb;

    int rook_from = -1, rook_to = -1;
    if (m.castle && castle_rook_squares(m.to, rook_from, rook_to)) {
        b.sq[rook_from] = b.sq[rook_to];
        b.sq[rook_to] = '.';
    }
    b.sq[m.from] = u.moved;
    b.sq[m.to] = '.';
    b.sq[cap_sq] = u.captured;
    b.hash = u.hash;

    const int mover_kind = u.moved_code % 6;
    bb_remove(b, us, m.promo ? piece_info(m.promo).kind : mover_kind, m.to);
    bb_add(b, us, mover_kind, m.from);
    if (u.captured_code != 255) bb_add(b, u.captured_code / 6, u.captured_code % 6, cap_sq);
    if (rook_from >= 0) {
        bb_remove(b, us, 3, rook_to);
        bb_add(b, us, 3, rook_from);
    }
}
