// AndyBot, a UCI chess engine. Copyright (C) 2026 Hyeonung Cho.
//
// AndyBot is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
// License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
// later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
// (the LICENSE file) for details. Credits to the engines AndyBot builds on are in README.md.
//
// Portions of this file are derived from Berserk 13, Copyright (C) 2024 Jay Honnold, licensed under the GNU
// General Public License version 3 or later (the iteration loop and its stop rule); ported to C++ and modified
// for AndyBot in November 2026.

    explicit Engine(bool own_table = true) {
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        threads_ = static_cast<int>(
            std::min(static_cast<unsigned>(ANDYBOT_DEFAULT_THREADS), hw));
        acc_stack_.resize(MAX_PLY + 2);
        pending_acc_stack_.resize(MAX_PLY + 2);
        const std::size_t eval_cache_sets = std::size_t{1} << EVAL_CACHE_BITS;
        const std::size_t eval_cache_size = eval_cache_sets * 2;  // two ways per set
        eval_cache_keys_.resize(eval_cache_size);
        eval_cache_values_.resize(eval_cache_size);
        eval_cache_valid_.resize((eval_cache_size + 63) / 64);
        eval_cache_replace_.resize((eval_cache_sets + 63) / 64);
        king_cache_.resize(2 * 64);
        if (own_table) {  // the main engine; helpers share its table
            init_tt(kDefaultHashMb);
            make_helpers();
        }
        new_game(false);
    }

    // The network built into the executable.
    bool load_model() {
        auto w = std::make_shared<NetworkWeights>();
        if (!load_embedded_model(*w)) return false;
        weights_ = std::move(w);
        return true;
    }

    // UCI option names are case-insensitive. "MoveOverhead" is accepted as well as "Move Overhead".
    void set_option(std::string_view raw_name, std::string_view value) {
        std::string name;
        for (char c : raw_name)
            if (c != ' ') name += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (name == "clearhash") { clear_tt(); return; }
        const auto number = parse_int(std::string(value), INT_MIN, INT_MAX);
        if (!number) return;  // not a number: the option keeps its value
        if (name == "moveoverhead") config_.move_overhead_ms = std::clamp(*number, 0, kMaxMoveOverheadMs);
        else if (name == "hash") init_tt(std::clamp(*number, 1, kMaxHashMb));
        else if (name == "threads") {
            const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
            threads_ = std::clamp(*number, 1, std::min(hw, kMaxThreads));
            make_helpers();
        }
    }
    // Threads - 1 helper engines, made when the thread count is set rather than on the clock of the next search.
    void make_helpers() {
        helpers_.clear();
        for (int i = 1; i < threads_; ++i) helpers_.push_back(std::make_unique<Engine>(false));
    }
    static constexpr int kDefaultHashMb = 256;  // CCRL asks for 256 MB and 1 thread as defaults
    static constexpr int kMaxHashMb = 16384;
    static constexpr int kMaxThreads = 256;
    static constexpr int kMaxMoveOverheadMs = 5000;

    Board& mutable_board() { return board_; }  // for perft

    // Hash fill for "hashfull": the share of used slots among the first max_buckets buckets. A slot counts as used
    // if either of its words is nonzero (cleared slots are exactly 0).
    void tt_sample(std::size_t max_buckets, std::size_t& occupied, std::size_t& sampled) const {
        occupied = 0; sampled = 0;
        const std::size_t to_scan = std::min<std::size_t>(max_buckets, tt_bucket_count_);
        for (std::size_t b = 0; b < to_scan; ++b) {
            const TTBucket& bucket = tt_[b];
            for (int i = 0; i < TT_BUCKET_N; ++i) {
                const std::uint64_t d   = tt_word_load(bucket.data[i]);
                const std::uint64_t kxd = tt_word_load(bucket.key_xor_data[i]);
                if (d != 0 || kxd != 0) ++occupied;
                ++sampled;
            }
        }
    }

    void set_position(const PositionState& pos) {
        // A position parse_fen rejects, or with the side not to move in check, is replaced by the starting position,
        // without the moves (they were meant for the other position).
        const bool fen_ok = parse_fen(pos.fen, board_) && !incheck(board_, board_.stm ^ 1);
        if (!fen_ok) parse_fen(STARTPOS_FEN, board_);
        game_history_hashes_.clear();
        game_history_hashes_.push_back(board_.hash);
        if (fen_ok)
            for (const auto& u : pos.moves)
                if (!apply_uci(u)) break;  // a move that is not legal here: keep the position before it
        {
            const std::size_t n = game_history_hashes_.size();
            const std::size_t keep = std::min<std::size_t>(n, static_cast<std::size_t>(board_.halfmove) + 1);
            rep_scan_from_ = n - keep;
        }
    }

    void new_game(bool clear_table = true) {
        if (clear_table) clear_tt();
        for (auto& h : helpers_) h->new_game(false);
        history_ = {};
        for (auto& k : killers_) {
            k[0] = -1;
            k[1] = -1;
        }
        std::fill(cont_hist_.begin(), cont_hist_.end(), static_cast<std::int16_t>(0));
        std::memset(counters_, 0, sizeof(counters_));
        prev_search_score_ = INT_MIN;
        capture_history_ = {};
        for (auto* t : {&corr_, &corr_np_}) std::fill(t->begin(), t->end(), static_cast<std::int16_t>(0));
        parse_fen(STARTPOS_FEN, board_);
        game_history_hashes_.clear();
        game_history_hashes_.push_back(board_.hash);
        rep_scan_from_ = 0;
    }

    SearchResult run_search(int depth,
                            std::optional<int> soft_budget_ms,
                            std::optional<int> hard_budget_ms,
                            std::atomic<bool>* started_signal) {
        SearchResult r;
        r.depth = depth;  // 1..MAX_PLY - 1
        nodes_ = 0;
        std::fill(root_avg_.begin(), root_avg_.end(), INT_MIN);
        root_best_key_ = -1;
        tt_age_ = static_cast<std::uint8_t>((tt_age_ + 1) & 7);
        stop_requested_.store(false, std::memory_order_release);
        gui_stop_.store(false, std::memory_order_release);
        // The clock state is set before the start is announced: the UCI thread passes on a ponderhit only after it.
        // Depth 1 always completes (see stop_requested_now); the hard deadline is armed from depth 2 on (or by
        // ponderhit) and never disarmed during the search.
        hard_deadline_active_.store(false);
        const auto search_start = std::chrono::steady_clock::now();
        const bool use_soft_budget = soft_budget_ms.has_value();  // budgets are at least 1 ms
        tm_epoch_ticks_.store(search_start.time_since_epoch().count());
        const int hard_limit = hard_budget_ms.value_or(-1);
        hard_limit_ms_.store(hard_limit);
        hard_deadline_ticks_.store(hard_limit > 0 ? search_start.time_since_epoch().count() + ticks_for_ms(hard_limit)
                                                  : INT64_MAX);
        started_signal->store(true, std::memory_order_release);
        sel_depth_ = 0;
        invalidate_eval_accumulators();
        refresh_acc_via_king_cache(board_, acc_stack_[0]);

        // Milliseconds since the time-management epoch (the search start, or the ponderhit).
        auto since_epoch_ms = [&]() -> long long {
            return std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::duration(now_ticks() - tm_epoch_ticks_.load())).count();
        };
        // The soft budget is checked only between iterations: a new iteration may start while the time since the
        // epoch is below start_until_ms. There is no soft check before depth 5; from then on start_until_ms is set
        // after every finished iteration (clock_plan.hpp). A soft budget always comes with a hard one. A started
        // iteration runs until the hard deadline, which is checked inside the search and before each aspiration
        // re-search.
        long long start_until_ms = LLONG_MAX;
        std::array<int, MAX_PLY> tm_scores{};
        int tm_stab = 0, tm_prev_key = -1;
        std::fill(root_nodes_.begin(), root_nodes_.end(), 0);
        auto out_of_time = [&]() -> bool {
            if (stop_requested_.load(std::memory_order_acquire) || gui_stop_.load(std::memory_order_acquire)) return true;
            return hard_deadline_active_.load() && now_ticks() >= hard_deadline_ticks_.load();
        };
        auto may_start_iteration = [&]() -> bool {
            return !out_of_time() && (pondering_.load() || since_epoch_ms() < start_until_ms);
        };

        auto legal = genlegal(board_);
        if (legal.empty()) {
            r.bestmove = "0000";
            r.score_cp = incheck(board_, board_.stm) ? -MATE : 0;
            r.nodes = nodes_;
            return r;
        }
        // "go searchmoves": only the listed moves. Never empty, since search_moves_ holds only legal moves.
        const auto not_allowed = [&](const Move& m) { return !root_move_allowed(move_key(m)); };
        legal.erase(std::remove_if(legal.begin(), legal.end(), not_allowed), legal.end());

        Move best_move = legal.front();
        int best_score = -INF;
        int last_score = 0;
        bool have_last = false;
        int completed_depth = 0;

        // Values left by the previous search (threat maps, move counts) must not leak into this one.
        for (auto& s : stack_) s = Stack{};

        std::vector<SearchThread> helper_threads(helpers_.size());
        if (!helpers_.empty()) {
            sync_helpers();
            helpers_stop_.store(false);
            for (std::size_t i = 0; i < helpers_.size(); ++i)
                helper_threads[i].start([this, i, max_depth = r.depth]() {
                    helpers_[i]->helper_search(max_depth, static_cast<int>(i));
                });
        }
        for (int iter_depth = 1; iter_depth <= r.depth; ++iter_depth) {
            root_depth_ = iter_depth;
            if (iter_depth > 1 && hard_limit_ms_.load() > 0 && !pondering_.load()) hard_deadline_active_.store(true);
            if (iter_depth > 1 && !may_start_iteration()) break;

            // Root window (root_window.hpp), centred on the expected score: the best move's running average when kept.
            int expected = last_score;
            {
                const int bk = move_key(best_move);
                if (have_last && root_avg_[static_cast<std::size_t>(bk)] != INT_MIN)
                    expected = root_avg_[static_cast<std::size_t>(bk)];
            }
            andybot::root_window::Window rw = andybot::root_window::open(iter_depth, have_last, expected, TP(AS_DIV), INF);

            while (true) {
                if (iter_depth > 1 && out_of_time()) break;
                andybot::root_window::open_mate_sides(rw, INF);
                const int alpha = rw.lo;
                const int beta = rw.hi;

                // The search handles the root itself (reductions and pruning apply there too). It reports its best
                // move through root_best_key_; a fail-low leaves that unset and keeps the previous move.
                // First root move: the best one so far (a move that just failed high, else the previous best).
                root_first_key_ = root_best_key_ >= 0 ? root_best_key_ : have_last ? move_key(best_move) : -1;
                root_best_key_ = -1;
                const int local_best = search_node(std::max(1, rw.depth), alpha, beta, 0, false);
                Move local_best_move = best_move;
                if (root_best_key_ >= 0)
                    for (const Move& rm : legal)
                        if (move_key(rm) == root_best_key_) { local_best_move = rm; break; }
                const int local_best_key = move_key(local_best_move);
                if (stop_requested_.load(std::memory_order_acquire)) {
                    if (root_best_key_ >= 0) {  // a root move finished above alpha (the previous best, or one that beat it)
                        best_move = local_best_move;
                        best_score = root_best_score_;
                    }
                    break;
                }

                if (local_best <= alpha && alpha > -INF + 1) {  // never at depth 1: its window is full
                    andybot::root_window::missed_low(rw, iter_depth, INF);
                    continue;
                }
                if (local_best >= beta && beta < INF - 1) {
                    TTEntry fail_high;
                    fail_high.depth = iter_depth;
                    fail_high.score = local_best;
                    fail_high.best_key = local_best_key;
                    fail_high.bound = TT_LOWER;
                    if (search_moves_.empty()) tt_store_root(board_.hash, fail_high);
                    andybot::root_window::missed_high(rw, local_best, MATE_BOUND, INF);
                    continue;
                }

                if (use_soft_budget && iter_depth >= 5) {
                    tm_stab = local_best_key == tm_prev_key ? std::min(andybot::clock_plan::kMaxSettled, tm_stab + 1) : 0;
                    andybot::clock_plan::Signals sig;
                    sig.settled_iterations = tm_stab;
                    sig.score = local_best;
                    sig.score_three_back = tm_scores[static_cast<std::size_t>(iter_depth - 3)];
                    if (prev_search_score_ != INT_MIN) sig.last_move_score = prev_search_score_;
                    const double total_nodes = static_cast<double>(nodes_);
                    const double best_nodes = static_cast<double>(root_nodes_[static_cast<std::size_t>(local_best_key)]);
                    sig.best_move_node_share = total_nodes > 0 ? best_nodes / total_nodes : 0.0;
                    const auto f = andybot::clock_plan::iteration_factors(
                        sig, TP(TM_STAB_X10000) / 10000.0, TP(TM_NODE_X10000) / 10000.0);
                    start_until_ms = andybot::clock_plan::next_iteration_deadline_ms(soft_budget_ms.value(), f);
                }
                tm_prev_key = local_best_key;
                tm_scores[static_cast<std::size_t>(iter_depth)] = local_best;
                best_score = local_best;
                best_move = local_best_move;
                last_score = local_best;
                have_last = true;

                TTEntry e;
                e.depth = iter_depth;
                e.score = local_best;
                e.best_key = local_best_key;
                e.bound = TT_EXACT;
                if (search_moves_.empty()) tt_store_root(board_.hash, e);  // searchmoves: a partial result
                completed_depth = iter_depth;
                {  // UCI progress: one line per completed iteration
                    const long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - search_start).count();
                    const std::uint64_t total = search_nodes_so_far();
                    std::ostringstream line;
                    line << "info depth " << iter_depth << " seldepth " << std::max(iter_depth, sel_depth_) << " score "
                         << uci_score(best_score) << " nodes " << total << " nps "
                         << total * 1000ULL / static_cast<std::uint64_t>(std::max(1LL, ms)) << " hashfull "
                         << hashfull_permille() << " time " << ms << " pv " << principal_variation(best_move, iter_depth)
                         << "\n";
                    uci_send(line.str());
                }
                break;
            }

            // Stop once the score is a forced mate for either side, and save the clock.
            if (std::abs(last_score) >= MATE_BOUND) break;
        }

        if (!helper_threads.empty()) {
            helpers_stop_.store(true);
            for (auto& t : helper_threads) t.join();
            for (auto& h : helpers_) nodes_ += h->nodes_;
            // Play the deepest completed result (ties: the higher score).
            int pick_depth = completed_depth, pick_score = best_score, pick_key = -1;
            for (auto& h : helpers_) {
                const bool deeper = h->helper_done_depth_ > pick_depth;
                const bool better_tie = h->helper_done_depth_ == pick_depth && h->helper_done_score_ > pick_score;
                if (h->helper_done_key_ >= 0 && (deeper || better_tie)) {
                    pick_depth = h->helper_done_depth_;
                    pick_score = h->helper_done_score_;
                    pick_key = h->helper_done_key_;
                }
            }
            if (pick_key >= 0) {
                for (const Move& m : legal) {
                    if (move_key(m) != pick_key) continue;
                    best_move = m;
                    best_score = pick_score;
                    completed_depth = pick_depth;
                    break;
                }
            }
        }
        r.depth = completed_depth;
        r.bestmove = mv_to_uci(best_move);
        if (search_moves_.empty()) prev_search_score_ = best_score;
        r.score_cp = best_score;
        r.nodes = nodes_;
        r.pv = principal_variation(best_move, completed_depth);
        {
            const auto space = r.pv.find(' ');
            if (space != std::string::npos) r.ponder = r.pv.substr(space + 1, r.pv.find(' ', space + 1) - space - 1);
        }
        r.seldepth = std::max(r.depth, sel_depth_);
        r.hashfull = hashfull_permille();
        return r;
    }

    // "cp N", or "mate N" (moves, negative when we are being mated) for forced mates.
    static std::string uci_score(int score) {
        if (score >= MATE_BOUND) return "mate " + std::to_string((MATE - score + 1) / 2);
        if (score <= -MATE) return "mate 0";
        if (score <= -MATE_BOUND) return "mate -" + std::to_string((MATE + score + 1) / 2);
        return "cp " + std::to_string(score);
    }
    // Nodes of all threads. Helpers' counters are read while they run: a slightly stale value is fine for "info"
    // and for "go nodes".
    std::uint64_t search_nodes_so_far() const {
        std::uint64_t total = nodes_;
        for (const auto& h : helpers_) total += h->nodes_;
        return total;
    }
    int hashfull_permille() const {
        std::size_t occupied = 0, sampled = 0;
        tt_sample(250, occupied, sampled);
        return sampled > 0 ? static_cast<int>(occupied * 1000 / sampled) : 0;
    }
    void set_node_limit(std::optional<std::uint64_t> n) { node_limit_ = n.value_or(UINT64_MAX); }
    // "go ... searchmoves m1 m2 ...": the moves after the keyword, up to the first token that is not a move. Moves
    // that are not legal here are skipped; with none left the search considers every move.
    void set_search_moves(const std::vector<std::string>& tok) {
        search_moves_.clear();
        const auto it = std::find(tok.begin(), tok.end(), "searchmoves");
        if (it == tok.end()) return;
        for (auto t = it + 1; t != tok.end(); ++t) {
            std::string s = *t;
            for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (s.size() < 4 || s.size() > 5 || uci_to_sq(s.substr(0, 2)) < 0 || uci_to_sq(s.substr(2, 2)) < 0) break;
            if (const auto m = legal_move_from_uci(s)) search_moves_.push_back(move_key(*m));
        }
    }
    bool root_move_allowed(int key) const {
        return search_moves_.empty() || std::find(search_moves_.begin(), search_moves_.end(), key) != search_moves_.end();
    }

    const SearchConfig& config() const { return config_; }
    int side_to_move() const { return board_.stm; }
    int total_non_king_pieces() const { return bb::popcount(board_.occ) - 2; }
    // --- Lazy SMP -------------------------------------------------------------------------------------------
    void sync_helpers() {
        for (auto& h : helpers_) {
            Engine& w = *h;
            w.weights_ = weights_;
            w.shared_stop_flag_ = &helpers_stop_;
            w.nodes_ = 0;  // here, before the threads start, so neither info nor go nodes counts the last search
            w.tt_ = tt_;
            w.tt_bucket_count_ = tt_bucket_count_;
            w.tt_bucket_mask_ = tt_bucket_mask_;
            w.tt_age_ = tt_age_;
            w.board_ = board_;
            w.game_history_hashes_ = game_history_hashes_;
            w.rep_scan_from_ = rep_scan_from_;
            w.search_moves_ = search_moves_;
        }
    }
    // A helper's search: iterative deepening on the shared table until helpers_stop_, skipping some depths (below)
    // so the threads fill the table at different depths. No time management, no output: the main search decides
    // when to stop and which move to play.
    void helper_search(int max_depth, int index) {
        std::fill(root_avg_.begin(), root_avg_.end(), INT_MIN);
        root_best_key_ = -1;
        stop_requested_.store(false);
        invalidate_eval_accumulators();
        refresh_acc_via_king_cache(board_, acc_stack_[0]);
        for (auto& s : stack_) s = Stack{};
        helper_done_depth_ = 0;
        helper_done_key_ = -1;
        int last_score = 0, best_key = -1;
        bool have_last = false;
        // Helper i searches depth d only when (d + i) / s is even, s = 1 + i / 2: the helpers interleave across
        // depths, so at any moment they fill the table at different depths from each other and from the main thread.
        const int block = 1 + index / 2;
        for (int depth = 1; depth <= max_depth; ++depth) {
            if (((depth + index) / block) % 2 != 0) continue;
            root_depth_ = depth;
            int expected = last_score;
            if (have_last && best_key >= 0
                && root_avg_[static_cast<std::size_t>(best_key)] != INT_MIN)
                expected = root_avg_[static_cast<std::size_t>(best_key)];
            andybot::root_window::Window rw = andybot::root_window::open(depth, have_last, expected, TP(AS_DIV), INF);
            while (true) {
                if (helpers_stopped()) return;
                andybot::root_window::open_mate_sides(rw, INF);
                root_first_key_ = root_best_key_ >= 0 ? root_best_key_ : best_key;
                root_best_key_ = -1;
                const int score = search_node(std::max(1, rw.depth), rw.lo, rw.hi, 0, false);
                if (helpers_stopped()) return;
                if (root_best_key_ >= 0) best_key = root_best_key_;
                if (score <= rw.lo && rw.lo > -INF + 1) {
                    andybot::root_window::missed_low(rw, depth, INF);
                    continue;
                }
                if (score >= rw.hi && rw.hi < INF - 1) {
                    andybot::root_window::missed_high(rw, score, MATE_BOUND, INF);
                    continue;
                }
                last_score = score;
                have_last = true;
                helper_done_depth_ = depth;
                helper_done_score_ = score;
                helper_done_key_ = best_key;
                break;
            }
        }
    }
    bool helpers_stopped() const {
        return shared_stop_flag_->load(std::memory_order_acquire);
    }
    void set_pondering(bool on) { pondering_.store(on); }
    void ponderhit() {
        const std::int64_t now = now_ticks();
        tm_epoch_ticks_.store(now);
        const int hard = hard_limit_ms_.load();
        if (hard > 0) {
            hard_deadline_ticks_.store(now + ticks_for_ms(hard));
            hard_deadline_active_.store(true);
        }
        pondering_.store(false);
    }
    // The principal variation for display and for the ponder move: the best move, then the table's best moves for as
    // long as the table has the position and its move is legal there. Read-only: works on a copy of the board.
    std::string principal_variation(const Move& best, int max_len) const {
        std::string pv = mv_to_uci(best);
        Board b = board_;
        Undo u;
        makemove(b, best, u);
        std::vector<std::uint64_t> seen{board_.hash};
        for (int len = 1; len < max_len; ++len) {
            if (std::find(seen.begin(), seen.end(), b.hash) != seen.end()) break;  // the line repeats
            seen.push_back(b.hash);
            const TTBucket& bucket = tt_[static_cast<std::size_t>(b.hash) & tt_bucket_mask_];
            int key = -1;  // no entry, or no move stored (0xFFFF): matches no legal move below
            for (int i = 0; i < TT_BUCKET_N; ++i) {
                const std::uint64_t d = tt_word_load(bucket.data[i]);
                if (d == 0 || (tt_word_load(bucket.key_xor_data[i]) ^ d) != b.hash) continue;
                TTEntry e;
                tt_unpack(d, e);
                key = e.best_key;
                break;
            }
            const auto legal = genlegal(b);
            const auto next = std::find_if(legal.begin(), legal.end(), [&](const Move& m) { return move_key(m) == key; });
            if (next == legal.end()) break;
            pv += ' ';
            pv += mv_to_uci(*next);
            makemove(b, *next, u);
        }
        return pv;
    }
    // From the UCI thread: the search stops at the next check from depth 2 on.
    void request_stop() { gui_stop_.store(true, std::memory_order_release); }
