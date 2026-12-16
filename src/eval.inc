// AndyBot, a UCI chess engine. Copyright (C) 2026 Hyeonung Cho.
//
// AndyBot is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
// License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
// later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
// (the LICENSE file) for details. Credits to the engines AndyBot builds on are in README.md.
//
// Portions of this file are derived from Berserk 13, Copyright (C) 2024 Jay Honnold, licensed under the GNU
// General Public License version 3 or later (threat map, 50-move fade); ported to C++ and modified for AndyBot in
// November 2026.

    // The static eval fades as the 50-move counter climbs (x (200 - halfmove) / 200, so half
    // at the limit). A side that is ahead then prefers lines that make progress (a pawn move or capture resets
    // the counter), and a side that is behind is drawn towards running it out. The eval cache and the table hold the
    // unscaled value, because neither key includes the counter.
    int fifty_scale(int value) const {
        return value * (200 - std::min(board_.halfmove, 100)) / 200;
    }
    int eval_cp_unscaled(int ply) {
        const std::size_t eval_cache_set = static_cast<std::size_t>(board_.hash)
            & ((std::size_t{1} << EVAL_CACHE_BITS) - 1);
        const std::size_t eval_cache_base = eval_cache_set * 2;
        for (std::size_t way = 0; way < 2; ++way) {
            const std::size_t index = eval_cache_base + way;
            const std::uint64_t bit = 1ULL << (index & 63);
            if ((eval_cache_valid_[index >> 6] & bit) != 0
                && eval_cache_keys_[index] == board_.hash)
                return static_cast<int>(eval_cache_values_[index]);
        }
        std::uint64_t& replace_word = eval_cache_replace_[eval_cache_set >> 6];
        const std::uint64_t replace_bit = 1ULL << (eval_cache_set & 63);
        const std::size_t replace_way = (replace_word & replace_bit) != 0 ? 1 : 0;
        replace_word ^= replace_bit;
        const std::size_t eval_cache_index = eval_cache_base + replace_way;
        const std::uint64_t eval_cache_bit = 1ULL << (eval_cache_index & 63);
        std::uint64_t& eval_cache_valid_word = eval_cache_valid_[eval_cache_index >> 6];
        const auto cache_eval = [&](int value) noexcept {
            eval_cache_keys_[eval_cache_index] = board_.hash;
            eval_cache_values_[eval_cache_index] = static_cast<std::int16_t>(value);  // within +-10000
            eval_cache_valid_word |= eval_cache_bit;
            return value;
        };
        // Use the incrementally built accumulator (a refresh through the king cache only as a safeguard).
        const int idx = std::min(ply, MAX_PLY + 1);
        PendingAccumulator& pending = pending_acc_stack_[idx];
        if (pending.valid && pending.null_move) {
            EvalAccumulator& parent_acc = acc_stack_[pending.parent_acc_idx];
            if (!parent_acc.valid
                || parent_acc.white_king_sq != board_.king[WHITE]
                || parent_acc.black_king_sq != board_.king[BLACK]) {
                refresh_acc_via_king_cache(board_, parent_acc);
            }
            return cache_eval(eval_from_accumulator(parent_acc));
        }
        materialize_accumulator(idx);
        EvalAccumulator& acc = acc_stack_[idx];
        if (!acc.valid
            || acc.white_king_sq != board_.king[WHITE]
            || acc.black_king_sq != board_.king[BLACK]) {
            refresh_acc_via_king_cache(board_, acc);
        }
        return cache_eval(eval_from_accumulator(acc));
    }

    // Fill stack_[ply]'s threat maps: squares attacked by the side not to
    // move, accumulated from the cheapest attacker class up. Our king is
    // removed from the occupancy so squares behind it along a slider line
    // count as attacked (the king cannot step back along the line).
    void compute_threats(int ply) {
        Stack& s = stack_[ply];
        const int us = board_.stm;
        const int them = us ^ 1;
        const bb::Bitboard occ = board_.occ & ~board_.pieces[us][5];
        bb::Bitboard a = 0;
        for (bb::Bitboard b = board_.pieces[them][0]; b;) a |= bb::PAWN_ATTACKS[them][bb::pop_lsb(b)];
        s.threatPawn = a;
        for (bb::Bitboard b = board_.pieces[them][1]; b;) a |= bb::KNIGHT_ATTACKS[bb::pop_lsb(b)];
        for (bb::Bitboard b = board_.pieces[them][2]; b;) a |= bb::bishop_attacks(bb::pop_lsb(b), occ);
        s.threatMinor = a;
        for (bb::Bitboard b = board_.pieces[them][3]; b;) a |= bb::rook_attacks(bb::pop_lsb(b), occ);
        s.threatRook = a;
        for (bb::Bitboard b = board_.pieces[them][4]; b;) a |= bb::queen_attacks(bb::pop_lsb(b), occ);
        for (bb::Bitboard b = board_.pieces[them][5]; b;) a |= bb::KING_ATTACKS[bb::pop_lsb(b)];
        s.threatAll = a;
        s.threatHash = ((a >> board_.king[us]) & 1) ? 0 : board_.hash;
    }

    // True when one of `side`'s pieces is attacked by a cheaper enemy piece:
    // pawn x minor/rook/queen, minor x rook/queen, rook x queen. These are the
    // positions where the static eval most often reads too high.
    bool lesser_piece_threat(int side) const {
        const int them = side ^ 1;
        const bb::Bitboard enemy_pawns = board_.pieces[them][0];
        bb::Bitboard targets = board_.pieces[side][1] | board_.pieces[side][2]
                             | board_.pieces[side][3] | board_.pieces[side][4];
        while (targets) {
            const int sq = bb::pop_lsb(targets);
            if (bb::PAWN_ATTACKS[side][sq] & enemy_pawns) return true;
        }
        bb::Bitboard majors = board_.pieces[side][3] | board_.pieces[side][4];
        while (majors) {
            const int sq = bb::pop_lsb(majors);
            if (bb::KNIGHT_ATTACKS[sq] & board_.pieces[them][1]) return true;
            if (bb::bishop_attacks(sq, board_.occ) & board_.pieces[them][2]) return true;
        }
        bb::Bitboard queens = board_.pieces[side][4];
        while (queens) {
            const int sq = bb::pop_lsb(queens);
            if (bb::rook_attacks(sq, board_.occ) & board_.pieces[them][3]) return true;
        }
        return false;
    }

    bool has_non_pawn_material(int side) {
        return (board_.pieces[side][1] | board_.pieces[side][2]
              | board_.pieces[side][3] | board_.pieces[side][4]) != 0;
    }


    // The legal move written `u` in UCI notation, if there is one; the promotion letter may be either case.
    std::optional<Move> legal_move_from_uci(std::string u) {
        for (char& c : u) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));  // e7e8Q is e7e8q
        for (const Move& m : genlegal(board_))
            if (mv_to_uci(m) == u) return m;
        return std::nullopt;
    }
    bool apply_uci(const std::string& u) {
        const auto m = legal_move_from_uci(u);
        if (!m) return false;
        Undo ud;
        makemove(board_, *m, ud);
        game_history_hashes_.push_back(board_.hash);
        return true;
    }

    // Whether the position just reached (board_, at ply + 1) repeats one before it.
    bool is_repetition(int ply) const {
        const std::uint64_t h = board_.hash;
        // A repeat inside the search line (after the root) is a draw; a position from
        // the game, the root included, only on its third occurrence, since the opponent can still deviate.
        // Only positions since the last irreversible move, same side to move, can match; the fifty-move counter
        // does not count null moves, so those on the line widen the window.
        const int window = board_.halfmove + null_count_;
        if (window < 4) return false;
        const int lo = std::max(1, ply + 1 - window);
        for (int i = ply + 1 - 4; i >= lo; i -= 2)
            if (search_path_hashes_[i] == h) return true;
        if (ply + 1 > window) return false;  // the window does not reach back to the root
        int seen = 0;
        for (std::size_t i = rep_scan_from_; i < game_history_hashes_.size(); ++i)
            if (game_history_hashes_[i] == h && ++seen >= 2) return true;
        return false;
    }

    SearchConfig config_{};
