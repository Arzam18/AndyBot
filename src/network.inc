// AndyBot, a UCI chess engine. Copyright (C) 2026 Hyeonung Cho.
//
// AndyBot is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
// License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
// later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
// (the LICENSE file) for details. Credits to the engines AndyBot builds on are in README.md.

struct SearchConfig {
    int move_overhead_ms = DEFAULT_MOVE_OVERHEAD_MS;
};

struct PositionState {
    std::string fen = "startpos";
    std::vector<std::string> moves;
};

struct SearchResult {
    std::string bestmove = "0000";
    std::string ponder;  // expected reply, "" if unknown
    std::string pv;      // principal variation in UCI notation, starts with bestmove
    int seldepth = 0;
    int hashfull = 0;    // per mille
    int score_cp = 0;
    std::uint64_t nodes = 0;
    int depth = 0;
};

template <typename T, std::size_t Alignment>
struct AlignedAllocator {
    using value_type = T;
    AlignedAllocator() noexcept = default;
    template <typename U>
    constexpr AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}
    [[nodiscard]] T* allocate(std::size_t count) {
        return static_cast<T*>(allocate_table(count * sizeof(T), Alignment));
    }
    void deallocate(T* pointer, std::size_t count) noexcept {
        free_table(pointer, count * sizeof(T), Alignment);
    }
    template <typename U> struct rebind { using other = AlignedAllocator<U, Alignment>; };
};
template <typename T, typename U, std::size_t Alignment>
constexpr bool operator==(const AlignedAllocator<T, Alignment>&,
                          const AlignedAllocator<U, Alignment>&) noexcept { return true; }
template <typename T, typename U, std::size_t Alignment>
constexpr bool operator!=(const AlignedAllocator<T, Alignment>&,
                          const AlignedAllocator<U, Alignment>&) noexcept { return false; }

template <typename T> using Q8Vector = std::vector<T, AlignedAllocator<T, 64>>;

// One output head: everything after the shared accumulator. The network has eight, selected by piece count.
struct OutputHead {
    Q8Vector<std::int8_t> l1_weights;            // [256 groups][32][4]
    std::array<float, L1_OUT> l1_scale{};
    std::vector<float> l1_bias;                          // [L1_OUT]
    std::vector<float> l2_weights_t;                    // [64][32]
    std::array<float, 32> l2_bias{};
    std::array<float, 128> out_weights{};
    float out_bias = 0.0f;
};

struct NetworkWeights {
    std::array<OutputHead, 8> output_heads;
    // Integer deployment copy of the HalfKAv2_hm feature table. Each output channel has its own
    // symmetric scale; accumulators store sums of the signed bytes in int16.
    Q8Vector<std::int8_t>       fc_us_q8;
    // Pairwise activation: every channel is clipped to [0, pair_clip] and the product of the two halves is
    // mapped to [0,127] by the Q15 multiplier pair_mult. One value of each is shared by all channels.
    std::int16_t pair_clip = 0;
    std::int16_t pair_mult = 0;
};


// IEEE-754 binary16 -> binary32 conversion. Scalar and architecture-neutral; this is
// used during model loading/quantisation, not in the search hot path.
inline float fp16_to_fp32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t exponent = (h >> 10) & 0x1fu;
    std::uint32_t fraction = h & 0x03ffu;
    std::uint32_t bits = 0;
    if (exponent == 0) {
        if (fraction == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((fraction & 0x0400u) == 0) {
                fraction <<= 1;
                --e;
            }
            fraction &= 0x03ffu;
            bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (fraction << 13);
        }
    } else if (exponent == 0x1fu) {
        bits = sign | 0x7f800000u | (fraction << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (fraction << 13);
    }
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}


// The file stores the trained per-channel scales of the feature table. They are not derivable from the fp16
// values: recomputing max(abs(weight)) / 127 here would change the network. The int16 pairwise kernel needs one
// clip and one multiplier for all channels, a clipped product that fits int16, and a multiplier for which
// (p * mult + 2^14) >> 15 is what mulhrs_epi16 computes; a network without that shape is rejected.
inline bool quantize_feature_table(
    NetworkWeights& out, const std::vector<std::uint16_t>& table, const std::vector<float>& saved_scales) {
    std::array<float, EMB_DIM> scale{};
    for (std::size_t j = 0; j < EMB_DIM; ++j)
        scale[j] = std::max(saved_scales[j], 1.0e-12f);
    constexpr float q15 = 32768.0f;
    out.fc_us_q8.resize(table.size());
    for (std::size_t i = 0; i < N_FEATURES; ++i) {
        const std::size_t base = i * EMB_DIM;
        for (std::size_t j = 0; j < EMB_DIM; ++j) {
            const int q = static_cast<int>(std::nearbyint(
                fp16_to_fp32(table[base + j]) / scale[j]));
            out.fc_us_q8[base + j] = static_cast<std::int8_t>(
                std::clamp(q, -127, 127));
        }
    }
    const auto clip = [&](std::size_t j) {
        return std::clamp(static_cast<int>(std::nearbyint(1.0f / scale[j])), 0, 32767);
    };
    const auto mult = [&](std::size_t j) {
        return static_cast<std::int32_t>(std::nearbyint(scale[j] * scale[j + PAIRWISE_HALF] * 127.0f * q15));
    };
    const int c = clip(0);
    const std::int32_t m = mult(0);
    if (c <= 0 || c * c > 32767 || m <= 0 || m > 32767) return false;
    for (std::size_t j = 0; j < EMB_DIM; ++j)
        if (clip(j) != c) return false;
    for (std::size_t j = 0; j < PAIRWISE_HALF; ++j)
        if (mult(j) != m) return false;
    out.pair_clip = static_cast<std::int16_t>(c);
    out.pair_mult = static_cast<std::int16_t>(m);
    return true;
}


std::vector<std::string> split_ws(const std::string& line) {
    std::istringstream iss(line);
    std::vector<std::string> out;
    std::string tok;
    while (iss >> tok) {
        out.push_back(tok);
    }
    return out;
}

// A number from the GUI or a FEN, clamped to lo..hi (a value out of int range must not wrap round); nothing if the
// text does not start with one.
std::optional<int> parse_int(const std::string& s, int lo, int hi) {
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str()) return std::nullopt;
    return static_cast<int>(std::clamp<long long>(v, lo, hi));
}

// Everything the hot paths derive from a mailbox piece char, indexed by the raw byte (no branches, no bounds check).
struct PieceInfo {
    std::int8_t code = -1, color = -1, kind = -1;   // code = color * 6 + kind
    char upper = 0, lower = 0;
};
inline const std::array<PieceInfo, 256> PIECE_INFO = [] {
    std::array<PieceInfo, 256> t{};
    for (int c = 0; c < 256; ++c) {
        t[c].upper = static_cast<char>(c >= 'a' && c <= 'z' ? c - 32 : c);
        t[c].lower = static_cast<char>(c >= 'A' && c <= 'Z' ? c | 0x20 : c);
    }
    const char* letters = "pnbrqk";
    for (int k = 0; k < 6; ++k) {
        for (int color = 0; color < 2; ++color) {
            const unsigned char ch = static_cast<unsigned char>(color == 0 ? letters[k] - 32 : letters[k]);
            t[ch].code = static_cast<std::int8_t>(color * 6 + k);
            t[ch].color = static_cast<std::int8_t>(color);
            t[ch].kind = static_cast<std::int8_t>(k);
        }
    }
    return t;
}();
inline const PieceInfo& piece_info(char c) { return PIECE_INFO[static_cast<unsigned char>(c)]; }

// HalfKAv2_hm feature extraction, 12-plane variant.
//
// The king buckets and the mirroring (the king always on files e-h) are those of HalfKAv2_hm in Stockfish's
// nnue-pytorch, but the two kings keep separate piece planes: 12 planes and 24576 inputs, where nnue-pytorch merges
// the kings into one plane (11 planes, 22528 inputs).
// Encoding (nnue-pytorch's training_data_loader.cpp, without the king merge):
//   p_idx     = piece_type * 2 + (piece_color != perspective_color)  // 0..11
//   o_sq      = orient_flip(perspective_color, sq, ksq)
//   o_ksq     = orient_flip(perspective_color, ksq, ksq)
//   feature   = o_sq + p_idx * 64 + KingBuckets[o_ksq] * (64*12)
// Where orient_flip:
//   bool h = (ksq.file() < e)
//   if perspective is Black:  sq ^= 56   (flip rank)
//   if h:                     sq ^=  7   (flip file)
//
// Piece type codes: Pawn=0, Knight=1, Bishop=2, Rook=3, Queen=4, King=5.
//
// KingBuckets[64]: half the squares (files a-d) are -1; valid king squares are
// only e-h files after the orient flip pushes king to the e-h side.
constexpr int HALFKA_NUM_PT = 12;
constexpr int HALFKA_NUM_PLANES = 64 * HALFKA_NUM_PT;   // 768

// The bucket table is the HalfKAv2_hm layout of Stockfish / nnue-pytorch (GPL-3).
constexpr int HALFKA_KING_BUCKETS[64] = {
    -1, -1, -1, -1, 31, 30, 29, 28,
    -1, -1, -1, -1, 27, 26, 25, 24,
    -1, -1, -1, -1, 23, 22, 21, 20,
    -1, -1, -1, -1, 19, 18, 17, 16,
    -1, -1, -1, -1, 15, 14, 13, 12,
    -1, -1, -1, -1, 11, 10,  9,  8,
    -1, -1, -1, -1,  7,  6,  5,  4,
    -1, -1, -1, -1,  3,  2,  1,  0,
};

static inline int orient_flip_sq(int color /* 0=W, 1=B */, int sq, int ksq) {
    const bool h = (ksq & 7) < 4;
    int s = sq;
    if (color == 1) s ^= 56;
    if (h)          s ^=  7;
    return s;
}


// File layout ("AB21"): header, feature table (fp16) and its channel scales, then eight output heads, each
// 1024 -> 32 (int8 after loading), 64 -> 32 and 128 -> 1.
bool load_model_stream(std::istream& f, NetworkWeights& out) {
    char magic[4]{};
    f.read(magic, 4);
    if (!f || std::string(magic, 4) != "AB21") return false;

    auto read_u32 = [&f]() -> std::uint32_t {
        std::uint32_t v = 0;
        f.read(reinterpret_cast<char*>(&v), sizeof(v));
        return v;
    };
    const std::uint32_t version = read_u32();
    const std::uint32_t n_features = read_u32();
    const std::uint32_t emb_dim = read_u32();
    const std::uint32_t main1_in = read_u32();
    const std::uint32_t main1_out = read_u32();
    const std::uint32_t main2_in = read_u32();
    const std::uint32_t main2_out = read_u32();
    const std::uint32_t reserved_a = read_u32();
    const std::uint32_t reserved_b = read_u32();
    const std::uint32_t out_in = read_u32();
    const std::uint32_t out_out = read_u32();
    const std::uint32_t n_buckets = read_u32();
    if (!f || version != 1u || n_features != N_FEATURES || emb_dim != EMB_DIM || main1_in != EMB_DIM ||
        main1_out != 32u || main2_in != 64u || main2_out != 32u || reserved_a != 0u || reserved_b != 0u ||
        out_in != 128u || out_out != 1u || n_buckets != 8u) return false;

    auto read_fp16 = [&f](std::vector<std::uint16_t>& values, std::size_t count) {
        values.resize(count);
        f.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count * sizeof(std::uint16_t)));
        return static_cast<bool>(f);
    };
    auto read_f32 = [&f](std::vector<float>& values, std::size_t count) {
        values.resize(count);
        f.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count * sizeof(float)));
        return static_cast<bool>(f);
    };
    // The fp16 feature table is only needed until it is quantised.
    std::vector<std::uint16_t> table;
    std::vector<float> shared_scales;
    if (!read_fp16(table, static_cast<std::size_t>(N_FEATURES) * EMB_DIM) || !read_f32(shared_scales, EMB_DIM))
        return false;
    if (!quantize_feature_table(out, table, shared_scales)) return false;

    // Per head: int8 first layer per output (rows grouped by four inputs), fp32 tail from fp16.
    for (std::size_t b = 0; b < 8; ++b) {
        std::vector<std::uint16_t> m1w, m2w, ow;
        std::vector<float> m1b, m2b, ob;
        if (!read_fp16(m1w, 32u * EMB_DIM) || !read_f32(m1b, 32u) || !read_fp16(m2w, 32u * 64u) || !read_f32(m2b, 32u) ||
            !read_fp16(ow, 128u) || !read_f32(ob, 1u)) return false;
        OutputHead& head = out.output_heads[b];
        head.l1_weights.resize(L1_IN * L1_OUT);  // every entry is written below
        head.l1_bias.resize(L1_OUT);
        for (std::size_t o = 0; o < 32; ++o) {
            float max_abs = 0.0f;
            for (std::size_t j = 0; j < EMB_DIM; ++j)
                max_abs = std::max(max_abs, std::abs(fp16_to_fp32(m1w[o * EMB_DIM + j])));
            const float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
            head.l1_scale[o] = scale;
            head.l1_bias[o] = m1b[o];
            for (std::size_t j = 0; j < EMB_DIM; ++j) {
                const int q = static_cast<int>(std::nearbyint(fp16_to_fp32(m1w[o * EMB_DIM + j]) / scale));
                head.l1_weights[(j / 4) * 128 + o * 4 + (j % 4)] = static_cast<std::int8_t>(std::clamp(q, -127, 127));
            }
        }
        head.l2_weights_t.resize(64u * 32u);
        for (std::size_t i = 0; i < 64; ++i)
            for (std::size_t o = 0; o < 32; ++o)
                head.l2_weights_t[i * 32 + o] = fp16_to_fp32(m2w[o * 64 + i]);
        std::copy(m2b.begin(), m2b.end(), head.l2_bias.begin());
        for (std::size_t i = 0; i < 128; ++i)
            head.out_weights[i] = fp16_to_fp32(ow[i]);
        head.out_bias = ob[0];
    }
    return true;
}

class ReadOnlyMemoryBuffer final : public std::streambuf {
public:
    ReadOnlyMemoryBuffer(const void* data, std::size_t size) {
        auto* begin = const_cast<char*>(static_cast<const char*>(data));
        setg(begin, begin, begin + size);
    }
};

// The network linked into the executable (see main.cpp).
bool load_embedded_model(NetworkWeights& out) {
    ReadOnlyMemoryBuffer buffer(andybot_net_begin, reinterpret_cast<std::uintptr_t>(andybot_net_end) - reinterpret_cast<std::uintptr_t>(andybot_net_begin));
    std::istream stream(&buffer);
    return load_model_stream(stream, out);
}

#include "network_projection.inc"

