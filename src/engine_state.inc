// AndyBot, a UCI chess engine. Copyright (C) 2026 Hyeonung Cho.
//
// AndyBot is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
// License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
// later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
// (the LICENSE file) for details. Credits to the engines AndyBot builds on are in README.md.

    std::shared_ptr<NetworkWeights> weights_{};  // the loaded network, shared with the helper threads
    Board board_{};
    std::vector<std::uint64_t> game_history_hashes_{};
    // First game-history index that can still repeat: positions before the root's
    // last irreversible move differ in material or pawns from every later one.
    std::size_t rep_scan_from_ = 0;
    std::array<std::uint64_t, MAX_PLY + 2> search_path_hashes_{};
    std::shared_ptr<TTBucket[]> tt_{};
    std::size_t tt_bucket_count_ = 0;
    std::size_t tt_bucket_mask_ = 0;
    // history_[stm][from attacked * 2 + to attacked][from][to]
    std::array<std::array<std::array<std::array<std::int16_t, 64>, 64>, 4>, 2> history_{};
    // capture_history_[attacker][to][to defended by the opponent][victim]
    std::array<std::array<std::array<std::array<std::int16_t, 12>, 2>, 64>, 12> capture_history_{};
    std::array<std::array<int, 2>, MAX_PLY> killers_{};

    struct Stack {
        Move currentMove{};
        Move excludedMove{};     // Move left out by the singular-extension search at this ply
        int reduction{0};        // Late-move reduction of currentMove while it is searched
        int staticEval{0};
        int movedPiece{-1};      // Piece identity before currentMove was made
        int dext{0};             // double extensions on the path to this node
        int moveCount{0};        // legal moves seen at this node when currentMove was made
        bool ttMove{false};      // this node had a table move
        // Squares the opponent attacks at this node, by cheapest attacker class
        // (set by compute_threats() before quiet moves are scored).
        std::uint64_t threatPawn{0};   // attacked by a pawn
        std::uint64_t threatMinor{0};  // ... by a pawn, knight or bishop
        std::uint64_t threatRook{0};   // ... by a pawn, minor or rook
        std::uint64_t threatAll{0};    // attacked by anything
        std::uint64_t threatHash{0};   // position the map is exact for (0: none, or the side to move is in check)
    };
    // Indexed by ply, 0..MAX_PLY - 1: search_node and quiesce return at MAX_PLY before touching it.
    Stack stack_[MAX_PLY]{};
    int root_depth_ = 0;      // current iterative-deepening depth

    static constexpr int CMH_DIM = 12 * 64;  // continuation-history row: piece * 64 + square
    std::vector<EvalAccumulator> acc_stack_{};
    std::vector<PendingAccumulator> pending_acc_stack_{};
    std::vector<std::uint64_t> eval_cache_keys_{};
    std::vector<std::int16_t> eval_cache_values_{};
    std::vector<std::uint64_t> eval_cache_valid_{};
    std::vector<std::uint64_t> eval_cache_replace_{};
    // King refresh cache, indexed perspective * 64 + king square: 128 entries, about 0.3 MB per Engine.
    std::vector<KingCacheEntry> king_cache_{};
    // Counted by this engine's search thread; the main engine reads its helpers' counters for "info" and "go nodes",
    // and resets them before they start (atomic, but count_node is a plain load and store).
    std::atomic<std::uint64_t> nodes_{0};
    void count_node() { nodes_.store(nodes_.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed); }
    std::atomic<bool> hard_deadline_active_{false};
    std::uint64_t node_limit_ = UINT64_MAX;  // "go nodes N"; no limit by default
    std::vector<int> search_moves_;          // "go searchmoves": keys of the only root moves to search; empty: all
    int sel_depth_ = 0;                      // deepest ply reached in this search (for "seldepth")
    std::atomic<std::int64_t> hard_deadline_ticks_{INT64_MAX};  // steady_clock ticks
    // Pondering: no time limits until ponderhit, which restarts the time-management clock (tm_epoch_ticks_) and arms
    // the hard limit; time spent pondering is the opponent's.
    std::atomic<bool> pondering_{false};
    std::atomic<std::int64_t> tm_epoch_ticks_{0};
    std::atomic<int> hard_limit_ms_{-1};
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> gui_stop_{false};  // "stop" (or a new command) from the GUI; see stop_requested_now
    std::atomic<bool>* shared_stop_flag_ = nullptr;
    // Lazy SMP: Threads - 1 helper searches, kept between moves (their histories stay warm). They share the
    // network weights and the transposition table and stop when helpers_stop_ is set.
    std::vector<std::unique_ptr<Engine>> helpers_;
    std::atomic<bool> helpers_stop_{false};
    // A helper's deepest completed iteration in the current search (read by the main thread after the join).
    int helper_done_depth_ = 0, helper_done_score_ = 0, helper_done_key_ = -1;
    int threads_ = 1;  // the constructor sets the default
