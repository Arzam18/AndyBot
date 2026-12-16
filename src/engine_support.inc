// AndyBot, a UCI chess engine. Copyright (C) 2026 Hyeonung Cho.
//
// AndyBot is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
// License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
// later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
// (the LICENSE file) for details. Credits to the engines AndyBot builds on are in README.md.

PositionState parse_position_cmd(const std::vector<std::string>& tok) {
    PositionState pos;
    if (tok.size() < 2) return pos;
    std::size_t i = 1;
    if (tok[i] == "startpos") { pos.fen = "startpos"; ++i; }
    else if (tok[i] == "fen") {
        ++i; std::vector<std::string> parts;
        while (i < tok.size() && tok[i] != "moves") parts.push_back(tok[i++]);
        std::ostringstream oss; for (std::size_t k = 0; k < parts.size(); ++k) { if (k) oss << ' '; oss << parts[k]; }
        pos.fen = oss.str(); if (pos.fen.empty()) pos.fen = "startpos";
    }
    if (i < tok.size() && tok[i] == "moves") { ++i; for (; i < tok.size(); ++i) pos.moves.push_back(tok[i]); }
    return pos;
}

std::optional<int> parse_go_value(const std::vector<std::string>& tok, std::string_view key) {
    for (std::size_t i = 0; i + 1 < tok.size(); ++i) {
        if (tok[i] == key) return parse_int(tok[i + 1], 0, INT_MAX);
    }
    return std::nullopt;
}

// A thread for searching. A search can recurse MAX_PLY plies deep, which needs several MB of stack; std::thread
// takes the system's default, only 1 MB on Windows.
class SearchThread {
public:
    SearchThread() = default;
    SearchThread(const SearchThread&) = delete;
    SearchThread& operator=(const SearchThread&) = delete;
    ~SearchThread() { join(); }

    void start(std::function<void()> fn) {
        join();
        fn_ = std::move(fn);
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, kStackBytes);
        const int err = pthread_create(&thread_, &attr, &SearchThread::run, this);
        pthread_attr_destroy(&attr);
        if (err != 0) throw std::system_error(err, std::generic_category(), "pthread_create");
        running_ = true;
    }
    void join() {
        if (!running_) return;
        pthread_join(thread_, nullptr);
        running_ = false;
    }

private:
    static constexpr std::size_t kStackBytes = std::size_t{16} << 20;  // about 6 MB at MAX_PLY, with room to spare
    static void* run(void* self) {
        static_cast<SearchThread*>(self)->fn_();
        return nullptr;
    }
    pthread_t thread_{};
    bool running_ = false;
    std::function<void()> fn_;
};

// One complete message to the GUI. The search thread and the UCI thread both write; messages never interleave.
void uci_send(const std::string& text) {
    static std::mutex mutex;
    const std::lock_guard<std::mutex> lock(mutex);
    std::cout << text << std::flush;
}
