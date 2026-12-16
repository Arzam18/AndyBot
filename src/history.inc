// AndyBot, a UCI chess engine. Copyright (C) 2026 Hyeonung Cho.
//
// AndyBot is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
// License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
// later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
// (the LICENSE file) for details. Credits to the engines AndyBot builds on are in README.md.
//
// Portions of this file are derived from Berserk 13, Copyright (C) 2024 Jay Honnold, licensed under the GNU
// General Public License version 3 or later (table dimensions and update rule); ported to C++ and modified for
// AndyBot in November 2026.

    static constexpr int HISTORY_LIMIT = 16384;
    static constexpr std::array<int, 4> CONTINUATION_LAGS{1, 2, 4, 6};

    template <typename T>
    static void gravity_update(T& entry, int bonus) {
        const int bounded = std::clamp(bonus, -HISTORY_LIMIT, HISTORY_LIMIT);
        const int old = static_cast<int>(entry);
        const int next = old + bounded - old * std::abs(bounded) / HISTORY_LIMIT;
        entry = static_cast<T>(std::clamp(next, -HISTORY_LIMIT, HISTORY_LIMIT));
    }


    // Quiet history entry for the node at `ply`: the table is split by whether the move leaves an attacked square
    // and whether it lands on one, read from the threat map stored in stack_[ply] (compute_threats).
    int threat_bucket(int ply, int from, int to) const {
        const std::uint64_t t = stack_[ply].threatAll;
        return static_cast<int>((t >> from) & 1) * 2 + static_cast<int>((t >> to) & 1);
    }
    std::int16_t& quiet_hist(int side, int ply, int from, int to) {
        return history_[side][threat_bucket(ply, from, to)][from][to];
    }
    int quiet_hist(int side, int ply, int from, int to) const {
        return history_[side][threat_bucket(ply, from, to)][from][to];
    }

    // Capture history of `move` (board before the capture); `defended`: the opponent attacks the target square.
    int capture_history_with(const Move& move, int defended) const {
        const int attacker = piece_index(board_.sq[move.from]);
        const int victim = piece_index(move.ep ? (board_.stm == WHITE ? 'p' : 'P') : board_.sq[move.to]);
        return capture_history_[attacker][move.to][defended][victim];
    }
    // Board must be the position before the capture is made.
    int cap_defended(int to) const {
        return is_square_attacked_bb(board_, to, board_.stm ^ 1) ? 1 : 0;
    }
    int capture_history_score(const Move& move) const { return capture_history_with(move, cap_defended(move.to)); }
    // The same answer from the node's threat map when it is current. The map is kept only when our king is not
    // attacked, and then no enemy line passes through the king, so it agrees with cap_defended.
    int capture_history_score_at(const Move& move, int ply) const {
        const Stack& st = stack_[ply];
        if (st.threatHash == board_.hash && st.threatHash != 0)
            return capture_history_with(move, static_cast<int>((st.threatAll >> move.to) & 1));
        return capture_history_score(move);
    }
    std::int16_t& cap_hist(int attacker, int to, int victim) {
        return capture_history_[attacker][to][cap_defended(to)][victim];
    }

