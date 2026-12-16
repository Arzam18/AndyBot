// AndyBot, a UCI chess engine. Copyright (C) 2026 Hyeonung Cho.
//
// AndyBot is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
// License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
// later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
// (the LICENSE file) for details. Credits to the engines AndyBot builds on are in README.md.

int main() {
    bb::init_all();

    Engine engine;
    // Version shown to GUIs (a build can override it with -DANDYBOT_UCI_VERSION=...).
#ifndef ANDYBOT_UCI_VERSION
#define ANDYBOT_UCI_VERSION 1.1
#endif
#define ANDYBOT_STR2(x) #x
#define ANDYBOT_STR(x) ANDYBOT_STR2(x)
    const std::string uci_engine_name = "AndyBot " ANDYBOT_STR(ANDYBOT_UCI_VERSION);
    if (!engine.load_model()) {
        std::cerr << "AndyBot: could not load the network.\n";
        return 2;
    }

    SearchThread search_thread;
    bool search_active = false;
    SearchResult search_result{};
    long long search_ms = 0;
    std::atomic<bool> search_output_emitted{false};
    std::atomic<bool> search_finished{false};
    std::atomic<bool> hold_bestmove{false};  // go ponder / go infinite: answer only after ponderhit or stop
    std::atomic<bool> search_started{false};
    bool search_is_ponder = false;  // the running search is a go ponder that has not had its ponderhit

    auto emit_search_result = [&]() {
        if (search_output_emitted.exchange(true, std::memory_order_acq_rel)) return;
        // Totals for the whole search (the last iteration line only covers completed iterations).
        std::ostringstream out;
        if (search_result.bestmove == "0000")  // checkmate or stalemate on the board: nothing to search
            out << "info depth 0 score " << Engine::uci_score(search_result.score_cp) << "\n";
        else
            out << "info depth " << search_result.depth << " seldepth " << search_result.seldepth << " score "
                << Engine::uci_score(search_result.score_cp) << " nodes " << search_result.nodes << " nps "
                << search_result.nodes * 1000ULL / static_cast<std::uint64_t>(std::max(1LL, search_ms))
                << " hashfull " << search_result.hashfull << " time " << search_ms << " pv " << search_result.pv << "\n";
        out << "bestmove " << search_result.bestmove;
        if (!search_result.ponder.empty()) out << " ponder " << search_result.ponder;
        out << "\n";
        uci_send(out.str());
    };

    // The search thread announces the start once its clock state is set; stop and ponderhit must not act before.
    auto wait_until_started = [&]() {
        while (!search_started.load(std::memory_order_acquire)) std::this_thread::yield();
    };
    auto join_search = [&](bool output_bestmove) {
        if (!search_active) return;
        wait_until_started();
        if (!output_bestmove) hold_bestmove.store(true);  // the search thread must not answer either
        engine.request_stop();
        search_thread.join();
        search_active = false;
        if (output_bestmove) emit_search_result();
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        auto tok = split_ws(line);
        if (tok.empty()) continue;

        const std::string& cmd = tok[0];
        // A command that changes the engine's state first ends a running search, with its bestmove: every go is
        // answered. isready, ponderhit, debug and unknown text leave the search running.
        const bool changes_state =
            cmd == "position" || cmd == "go" || cmd == "ucinewgame" || cmd == "setoption" || cmd == "perft";
        if (search_active && changes_state) join_search(true);

        if (cmd == "uci") {
            std::ostringstream out;
            out << "id name " << uci_engine_name << "\n"
                << "id author Hyeonung Cho\n"
                << "option name Hash type spin default " << Engine::kDefaultHashMb << " min 1 max " << Engine::kMaxHashMb << "\n"
                << "option name Threads type spin default " << ANDYBOT_DEFAULT_THREADS << " min 1 max " << Engine::kMaxThreads << "\n"
                << "option name Ponder type check default false\n"
                << "option name Move Overhead type spin default " << DEFAULT_MOVE_OVERHEAD_MS << " min 0 max "
                << Engine::kMaxMoveOverheadMs << "\n"
                << "option name Clear Hash type button\n"
                << "uciok\n";
            uci_send(out.str());
        } else if (cmd == "isready") {
            uci_send("readyok\n");
        } else if (cmd == "ucinewgame") {
            engine.new_game();
        } else if (cmd == "setoption") {
            std::string name, value; bool in_name = false, in_value = false;
            for (std::size_t i = 1; i < tok.size(); ++i) {
                if (tok[i] == "name") { in_name = true; in_value = false; continue; }
                if (tok[i] == "value") { in_name = false; in_value = true; continue; }
                if (in_name) { if (!name.empty()) name += ' '; name += tok[i]; }
                else if (in_value) { if (!value.empty()) value += ' '; value += tok[i]; }
            }
            if (!name.empty()) engine.set_option(name, value);
        } else if (cmd == "position") {
            PositionState p = parse_position_cmd(tok);
            engine.set_position(p);
        } else if (cmd == "perft") {
            // perft <depth>: the number of legal move sequences of that length from the current position, for each
            // root move and in total. Checks the move generator against known counts. The depth is capped at 64: the
            // recursion runs on the main thread's stack (1 MB on Windows).
            const int depth = (tok.size() >= 2) ? parse_int(tok[1], 1, 64).value_or(5) : 5;
            Board& b = engine.mutable_board();
            const auto t0 = std::chrono::steady_clock::now();
            std::uint64_t total = 0;
            for (const Move& m : genlegal(b)) {
                Undo u;
                makemove(b, m, u);
                const std::uint64_t n = perft(b, depth - 1);
                unmakemove(b, u);
                total += n;
                std::cout << mv_to_uci(m) << ": " << n << "\n";
            }
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "\nNodes searched: " << total << " (" << ms << " ms)\n";
            std::cout.flush();
        } else if (cmd == "go") {
            const bool is_ponder_go = std::find(tok.begin(), tok.end(), "ponder") != tok.end();
            const bool is_infinite_go = std::find(tok.begin(), tok.end(), "infinite") != tok.end();
            int depth = MAX_PLY - 1;
            std::optional<int> time_budget_ms = std::nullopt;
            std::optional<int> hard_budget_ms = std::nullopt;
            const auto d = parse_go_value(tok, "depth");
            std::optional<std::uint64_t> go_nodes;
            for (std::size_t i = 0; i + 1 < tok.size(); ++i) {
                const long long n = tok[i] == "nodes" ? std::strtoll(tok[i + 1].c_str(), nullptr, 10) : 0;
                if (n > 0) go_nodes = static_cast<std::uint64_t>(n);
            }
            engine.set_node_limit(go_nodes);
            engine.set_search_moves(tok);
            if (d.has_value()) depth = std::clamp(d.value(), 1, MAX_PLY - 1);
            // Every limit given applies together: depth, nodes, movetime and the clock (a GUI may send "depth 20" with the clock).
            const auto move_time = parse_go_value(tok, "movetime");
            std::optional<int> side_time;
            auto wtime = parse_go_value(tok, "wtime");
            auto btime = parse_go_value(tok, "btime");
            auto winc = parse_go_value(tok, "winc");
            auto binc = parse_go_value(tok, "binc");
            auto moves_to_go = parse_go_value(tok, "movestogo");

            int increment_ms = 0;
            if (engine.side_to_move() == WHITE) {
                if (wtime.has_value()) side_time = wtime.value();
                else if (btime.has_value()) side_time = btime.value();
                increment_ms = winc.value_or(0);
            } else {
                if (btime.has_value()) side_time = btime.value();
                else if (wtime.has_value()) side_time = wtime.value();
                increment_ms = binc.value_or(0);
            }
            // Budgets are computed as usual for go ponder; the engine applies them from ponderhit.
            if (is_infinite_go) {
                // no limits
            } else {
                if (side_time.has_value()) {
                    andybot::clock_plan::Clock c;
                    c.remaining_ms = side_time.value();
                    c.increment_ms = increment_ms;
                    c.overhead_ms = engine.config().move_overhead_ms;
                    c.moves_to_go = moves_to_go;  // plan_move ignores a count of 0
                    const auto plan = andybot::clock_plan::plan_move(c, TP(TM_ALLOC_X10000) / 10000.0);
                    time_budget_ms = plan.target_ms;
                    hard_budget_ms = plan.limit_ms;
                }
                // A fixed time per move is a limit to use up, not a clock to manage: alone it sets only the hard
                // limit, no early stop between iterations. With a clock as well, the earlier limit wins.
                if (move_time.has_value()) {
                    const int fixed_ms = std::max(1, move_time.value() - engine.config().move_overhead_ms);
                    hard_budget_ms = std::min(hard_budget_ms.value_or(fixed_ms), fixed_ms);
                }
            }

            // Endgames with one non-king piece on the board (KQK, KRK, KBK, KNK, KPK): branching is low and
            // deep search finds the mate or the draw, so with more than 10 s available spend up to a fifth of it
            // (hard limit twice that), if that is more than the normal budget. With more than 10 s and an overhead
            // of at most 5 s, the hard limit stays inside the clock.
            if (!is_infinite_go && !move_time.has_value() && side_time.value_or(0) > 10000
                && engine.total_non_king_pieces() == 1) {
                const int generous_budget = *side_time / 5;
                if (generous_budget > time_budget_ms.value_or(0)) {
                    time_budget_ms = generous_budget;
                    hard_budget_ms = 2 * generous_budget;
                }
            }

            engine.set_pondering(is_ponder_go);
            search_is_ponder = is_ponder_go;
            hold_bestmove.store(is_ponder_go || is_infinite_go);
            search_active = true;
            search_result = SearchResult{};
            search_ms = 0;
            search_output_emitted.store(false, std::memory_order_release);
            search_finished.store(false);
            search_started.store(false, std::memory_order_release);
            search_thread.start([
                &engine, &search_result, &search_ms, &emit_search_result, &search_started, &search_finished,
                &hold_bestmove, depth, time_budget_ms, hard_budget_ms
            ]() {
                const auto t0 = std::chrono::steady_clock::now();
                search_result = engine.run_search(
                    depth, time_budget_ms, hard_budget_ms,
                    &search_started
                );
                const auto t1 = std::chrono::steady_clock::now();
                search_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
                search_finished.store(true);
                if (!hold_bestmove.load()) emit_search_result();
            });
        } else if (cmd == "ponderhit") {
            // The expected move was played: keep searching on our own clock. Whoever finishes last answers.
            if (!search_active || !search_is_ponder) continue;
            search_is_ponder = false;
            wait_until_started();
            engine.ponderhit();
            hold_bestmove.store(false);
            if (search_finished.load()) emit_search_result();
        } else if (cmd == "stop") {
            hold_bestmove.store(false);
            join_search(true);
        } else if (cmd == "quit") {
            join_search(false);
            break;
        }
    }
    // Input closed without "quit" (a GUI that just drops the pipe): stop and join the search before leaving.
    join_search(false);
    return 0;
}
