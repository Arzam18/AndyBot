// AndyBot, a UCI chess engine. Copyright (C) 2026 Hyeonung Cho.
//
// AndyBot is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
// License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
// later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
// (the LICENSE file) for details. Credits to the engines AndyBot builds on are in README.md.

    void invalidate_eval_accumulators() {
        for (auto& a : acc_stack_) a.valid = false;
        for (auto& pending : pending_acc_stack_) pending.valid = false;
    }

    // HalfKAv2_hm feature index of `piece` on `sq` for one perspective whose king is on king_sq (in king bucket
    // `bucket`); -1 for an empty square. The orient flip always puts the king on files e-h, so the bucket is valid.
    static int feature_index(int persp, char piece, int sq, int king_sq, int bucket) {
        const int pt = piece_info(piece).kind;
        if (pt < 0) return -1;
        const int p_idx = pt * 2 + (piece_info(piece).color != persp ? 1 : 0);
        return orient_flip_sq(persp, sq, king_sq) + p_idx * 64 + bucket * HALFKA_NUM_PLANES;
    }
    int perspective_feature_index(int persp, char piece, int sq, int king_sq) const {
        return feature_index(persp, piece, sq, king_sq, HALFKA_KING_BUCKETS[orient_flip_sq(persp, king_sq, king_sq)]);
    }

    // Register-tiled king-cache update: entry += sum(rows[adds]) - sum(rows[subs]), written to both the cache
    // entry and the output accumulator in one pass.
    static void tiled_refresh_q8(const std::int8_t* table,
                                 const int* adds, int n_add, const int* subs, int n_sub,
                                 AccumulatorValue* entry, AccumulatorValue* out) {
#if ANDYBOT_AVX512
        // 8 zmm x 32 lanes = 256 int16 per tile, 4 tiles.
        for (std::size_t base = 0; base < EMB_DIM; base += 256) {
            __m512i a0 = _mm512_loadu_si512(entry + base + 0),   a1 = _mm512_loadu_si512(entry + base + 32);
            __m512i a2 = _mm512_loadu_si512(entry + base + 64),  a3 = _mm512_loadu_si512(entry + base + 96);
            __m512i a4 = _mm512_loadu_si512(entry + base + 128), a5 = _mm512_loadu_si512(entry + base + 160);
            __m512i a6 = _mm512_loadu_si512(entry + base + 192), a7 = _mm512_loadu_si512(entry + base + 224);
#define ANDYBOT_TILE_ROW(OP, IDX)                                                              \
            {                                                                                  \
                const std::int8_t* r = table + static_cast<std::size_t>(IDX) * EMB_DIM + base; \
                const auto w8 = [&](int k) { return _mm512_cvtepi8_epi16(                       \
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + k))); };            \
                a0 = OP(a0, w8(0));   a1 = OP(a1, w8(32));  a2 = OP(a2, w8(64));  a3 = OP(a3, w8(96)); \
                a4 = OP(a4, w8(128)); a5 = OP(a5, w8(160)); a6 = OP(a6, w8(192)); a7 = OP(a7, w8(224)); \
            }
            for (int i = 0; i < n_sub; ++i) ANDYBOT_TILE_ROW(_mm512_sub_epi16, subs[i])
            for (int i = 0; i < n_add; ++i) ANDYBOT_TILE_ROW(_mm512_add_epi16, adds[i])
#undef ANDYBOT_TILE_ROW
            const __m512i v[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
            for (int k = 0; k < 8; ++k) {
                _mm512_storeu_si512(entry + base + 32 * k, v[k]);
                _mm512_storeu_si512(out + base + 32 * k, v[k]);
            }
        }
#elif defined(ANDYBOT_ARM_NEON)
        // Eight independent 8-lane accumulators cover 64 int16 values per tile.
        for (std::size_t base = 0; base < EMB_DIM; base += 64) {
            int16x8_t v[8];
            for (int k = 0; k < 8; ++k)
                v[k] = vld1q_s16(entry + base + static_cast<std::size_t>(k) * 8);
            for (int i = 0; i < n_sub; ++i) {
                const std::int8_t* row = table + static_cast<std::size_t>(subs[i]) * EMB_DIM + base;
                for (int k = 0; k < 8; ++k)
                    v[k] = vsubq_s16(v[k], vmovl_s8(vld1_s8(row + k * 8)));
            }
            for (int i = 0; i < n_add; ++i) {
                const std::int8_t* row = table + static_cast<std::size_t>(adds[i]) * EMB_DIM + base;
                for (int k = 0; k < 8; ++k)
                    v[k] = vaddq_s16(v[k], vmovl_s8(vld1_s8(row + k * 8)));
            }
            for (int k = 0; k < 8; ++k) {
                vst1q_s16(entry + base + static_cast<std::size_t>(k) * 8, v[k]);
                vst1q_s16(out + base + static_cast<std::size_t>(k) * 8, v[k]);
            }
        }
#else
        // 8 ymm x 16 lanes = 128 int16 per tile, 8 tiles.
        for (std::size_t base = 0; base < EMB_DIM; base += 128) {
            const auto ld = [&](std::size_t k) {
                return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(entry + base + k)); };
            __m256i a0 = ld(0), a1 = ld(16), a2 = ld(32), a3 = ld(48);
            __m256i a4 = ld(64), a5 = ld(80), a6 = ld(96), a7 = ld(112);
#define ANDYBOT_TILE_ROW(OP, IDX)                                                              \
            {                                                                                  \
                const std::int8_t* r = table + static_cast<std::size_t>(IDX) * EMB_DIM + base; \
                const auto w8 = [&](int k) { return _mm256_cvtepi8_epi16(                       \
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(r + k))); };               \
                a0 = OP(a0, w8(0));  a1 = OP(a1, w8(16)); a2 = OP(a2, w8(32));  a3 = OP(a3, w8(48)); \
                a4 = OP(a4, w8(64)); a5 = OP(a5, w8(80)); a6 = OP(a6, w8(96));  a7 = OP(a7, w8(112)); \
            }
            for (int i = 0; i < n_sub; ++i) ANDYBOT_TILE_ROW(_mm256_sub_epi16, subs[i])
            for (int i = 0; i < n_add; ++i) ANDYBOT_TILE_ROW(_mm256_add_epi16, adds[i])
#undef ANDYBOT_TILE_ROW
            const __m256i v[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
            for (int k = 0; k < 8; ++k) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(entry + base + 16 * k), v[k]);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + base + 16 * k), v[k]);
            }
        }
#endif
    }

    // An entry not built yet is summed from zero; otherwise only the squares that changed are applied.
    void refresh_perspective_via_cache(const NetworkWeights& w, const Board& b, int persp, int king_sq,
                                       AccumulatorArray& out_us) {
        KingCacheEntry& entry = king_cache_[static_cast<std::size_t>(persp * 64 + king_sq)];
        int adds[64], subs[64];   // at most one of each per square
        int n_adds = 0, n_subs = 0;
        if (!entry.valid) {
            entry.us.fill(AccumulatorValue{});
            for (int sq = 0; sq < 64; ++sq) {
                const int idx = perspective_feature_index(persp, b.sq[sq], sq, king_sq);
                if (idx >= 0) adds[n_adds++] = idx;
                entry.pieces[sq] = b.sq[sq];
            }
            entry.valid = true;
        } else {
            bb::Bitboard changed = 0;
            for (int color = 0; color < 2; ++color)
                for (int kind = 0; kind < 6; ++kind)
                    changed |= entry.piece_bbs[color][kind] ^ b.pieces[color][kind];
            while (changed != 0) {
                const int sq = bb::lsb(changed);
                changed &= changed - 1;
                const char old_p = entry.pieces[sq];
                const char new_p = b.sq[sq];
                const int old_idx = perspective_feature_index(persp, old_p, sq, king_sq);
                const int new_idx = perspective_feature_index(persp, new_p, sq, king_sq);
                if (old_idx >= 0) subs[n_subs++] = old_idx;
                if (new_idx >= 0) adds[n_adds++] = new_idx;
                entry.pieces[sq] = new_p;
            }
        }
        std::memcpy(entry.piece_bbs, b.pieces, sizeof(entry.piece_bbs));
        tiled_refresh_q8(w.fc_us_q8.data(), adds, n_adds, subs, n_subs, entry.us.data(), out_us.data());
    }

    void refresh_acc_via_king_cache(const Board& b, EvalAccumulator& out) {
        out.white_king_sq = b.king[WHITE];
        out.black_king_sq = b.king[BLACK];
        const int o_wk = orient_flip_sq(0, out.white_king_sq, out.white_king_sq);
        const int o_bk = orient_flip_sq(1, out.black_king_sq, out.black_king_sq);
        out.white_bucket = HALFKA_KING_BUCKETS[o_wk];
        out.black_bucket = HALFKA_KING_BUCKETS[o_bk];

        refresh_perspective_via_cache(*weights_, b, 0, b.king[WHITE], out.us_white);
        refresh_perspective_via_cache(*weights_, b, 1, b.king[BLACK], out.us_black);

        out.valid = true;
    }

    // As perspective_feature_index, with the king square and bucket stored in the accumulator.
    int accumulator_feature_index(const EvalAccumulator& acc, int persp, char piece, int sq) const {
        return persp == WHITE ? feature_index(persp, piece, sq, acc.white_king_sq, acc.white_bucket)
                              : feature_index(persp, piece, sq, acc.black_king_sq, acc.black_bucket);
    }

    void fuse_move_accumulator_deltas(const AccumulatorArray& src,
                                      AccumulatorArray& dst,
                                      const Q8Vector<std::int8_t>& table,
                                      int removed_index, int added_index,
                                      int captured_index) const {
        const std::int8_t* removed = table.data()
            + static_cast<std::size_t>(removed_index) * EMB_DIM;
        const std::int8_t* added = table.data()
            + static_cast<std::size_t>(added_index) * EMB_DIM;
        const std::int8_t* captured = captured_index >= 0
            ? table.data() + static_cast<std::size_t>(captured_index) * EMB_DIM
            : nullptr;
        std::size_t j = 0;
#if ANDYBOT_AVX512
        if (captured != nullptr) {
            for (; j + 32 <= EMB_DIM; j += 32) {
                __m512i value = _mm512_loadu_si512(
                    reinterpret_cast<const void*>(src.data() + j));
                value = _mm512_sub_epi16(value, _mm512_cvtepi8_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(removed + j))));
                value = _mm512_add_epi16(value, _mm512_cvtepi8_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(added + j))));
                value = _mm512_sub_epi16(value, _mm512_cvtepi8_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(captured + j))));
                _mm512_storeu_si512(reinterpret_cast<void*>(dst.data() + j), value);
            }
        } else {
            for (; j + 32 <= EMB_DIM; j += 32) {
                __m512i value = _mm512_loadu_si512(
                    reinterpret_cast<const void*>(src.data() + j));
                value = _mm512_sub_epi16(value, _mm512_cvtepi8_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(removed + j))));
                value = _mm512_add_epi16(value, _mm512_cvtepi8_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(added + j))));
                _mm512_storeu_si512(reinterpret_cast<void*>(dst.data() + j), value);
            }
        }
#elif defined(ANDYBOT_ARM_NEON)
        for (; j + 16 <= EMB_DIM; j += 16) {
            const int8x16_t rem8 = vld1q_s8(removed + j);
            const int8x16_t add8 = vld1q_s8(added + j);
            const int16x8_t rem_lo = vmovl_s8(vget_low_s8(rem8));
            const int16x8_t rem_hi = vmovl_s8(vget_high_s8(rem8));
            const int16x8_t add_lo = vmovl_s8(vget_low_s8(add8));
            const int16x8_t add_hi = vmovl_s8(vget_high_s8(add8));
            int16x8_t lo = vsubq_s16(vld1q_s16(src.data() + j), rem_lo);
            int16x8_t hi = vsubq_s16(vld1q_s16(src.data() + j + 8), rem_hi);
            lo = vaddq_s16(lo, add_lo);
            hi = vaddq_s16(hi, add_hi);
            if (captured != nullptr) {
                const int8x16_t cap8 = vld1q_s8(captured + j);
                lo = vsubq_s16(lo, vmovl_s8(vget_low_s8(cap8)));
                hi = vsubq_s16(hi, vmovl_s8(vget_high_s8(cap8)));
            }
            vst1q_s16(dst.data() + j, lo);
            vst1q_s16(dst.data() + j + 8, hi);
        }
#else
        if (captured != nullptr) {
            for (; j + 16 <= EMB_DIM; j += 16) {
                __m256i value = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(src.data() + j));
                value = _mm256_sub_epi16(value, _mm256_cvtepi8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(removed + j))));
                value = _mm256_add_epi16(value, _mm256_cvtepi8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(added + j))));
                value = _mm256_sub_epi16(value, _mm256_cvtepi8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(captured + j))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.data() + j), value);
            }
        } else {
            for (; j + 16 <= EMB_DIM; j += 16) {
                __m256i value = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(src.data() + j));
                value = _mm256_sub_epi16(value, _mm256_cvtepi8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(removed + j))));
                value = _mm256_add_epi16(value, _mm256_cvtepi8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(added + j))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.data() + j), value);
            }
        }
#endif
        for (; j < EMB_DIM; ++j) {
            int value = static_cast<int>(src[j]) - static_cast<int>(removed[j])
                      + static_cast<int>(added[j]);
            if (captured != nullptr) value -= static_cast<int>(captured[j]);
            dst[j] = static_cast<std::int16_t>(value);
        }
    }

    bool build_child_acc_from_parent(const EvalAccumulator& parent, const Board& child, const Undo& u, EvalAccumulator& out) {
        if (!parent.valid) return false;
        const Move& m = u.m;
        const NetworkWeights& w = *weights_;
        out.valid = true;
        out.white_king_sq = parent.white_king_sq;
        out.black_king_sq = parent.black_king_sq;
        out.white_bucket = parent.white_bucket;
        out.black_bucket = parent.black_bucket;

        int cap_sq = m.to;
        if (m.ep) cap_sq = piece_info(u.moved).color == WHITE ? (m.to - 8) : (m.to + 8);
        const std::array<int, 3> white_indices{
            accumulator_feature_index(parent, WHITE, u.moved, m.from),
            accumulator_feature_index(parent, WHITE, child.sq[m.to], m.to),
            accumulator_feature_index(parent, WHITE, u.captured, cap_sq)};
        const std::array<int, 3> black_indices{
            accumulator_feature_index(parent, BLACK, u.moved, m.from),
            accumulator_feature_index(parent, BLACK, child.sq[m.to], m.to),
            accumulator_feature_index(parent, BLACK, u.captured, cap_sq)};
        fuse_move_accumulator_deltas(parent.us_white, out.us_white, w.fc_us_q8,
                                     white_indices[0], white_indices[1], white_indices[2]);
        fuse_move_accumulator_deltas(parent.us_black, out.us_black, w.fc_us_q8,
                                     black_indices[0], black_indices[1], black_indices[2]);
        return true;
    }

    bool build_king_child_partially(const EvalAccumulator& parent, const Board& child, const Undo& u,
                                    EvalAccumulator& out) {
        const Move& m = u.m;
        if (!parent.valid || m.castle) return false;
        const int moving = piece_info(u.moved).color;
        const int stationary = moving ^ 1;
        const NetworkWeights& w = *weights_;

        out.white_king_sq = child.king[WHITE];
        out.black_king_sq = child.king[BLACK];
        out.white_bucket = HALFKA_KING_BUCKETS[
            orient_flip_sq(WHITE, out.white_king_sq, out.white_king_sq)];
        out.black_bucket = HALFKA_KING_BUCKETS[
            orient_flip_sq(BLACK, out.black_king_sq, out.black_king_sq)];

        if (moving == WHITE) {
            refresh_perspective_via_cache(w, child, WHITE, child.king[WHITE], out.us_white);
        } else {
            refresh_perspective_via_cache(w, child, BLACK, child.king[BLACK], out.us_black);
        }

        // The stationary side's accumulator: the same incremental update as an ordinary move (a king move is never
        // en passant, so a captured piece stands on m.to).
        fuse_move_accumulator_deltas(stationary == WHITE ? parent.us_white : parent.us_black,
                                     stationary == WHITE ? out.us_white : out.us_black, w.fc_us_q8,
                                     accumulator_feature_index(parent, stationary, u.moved, m.from),
                                     accumulator_feature_index(parent, stationary, child.sq[m.to], m.to),
                                     accumulator_feature_index(parent, stationary, u.captured, m.to));
        out.valid = true;
        return true;
    }

    void prepare_child_accumulator(int ply, const Undo& u) {
        const int pidx = std::min(ply, MAX_PLY);
        const int cidx = std::min(ply + 1, MAX_PLY + 1);
        // Integer accumulators make king-cache refresh order irrelevant, so a king move is deferred like any other
        // and built on first use; a child that is never evaluated costs nothing.
        pending_acc_stack_[cidx].king_move = (u.moved == 'K' || u.moved == 'k');
        acc_stack_[cidx].valid = false;
        pending_acc_stack_[cidx].valid = true;
        pending_acc_stack_[cidx].null_move = false;
        pending_acc_stack_[cidx].parent_acc_idx = pidx;  // the caller materialized the node at ply first
        pending_acc_stack_[cidx].undo = u;
    }

    void prepare_null_accumulator(int ply) {
        const int pidx = std::min(ply, MAX_PLY);
        const int cidx = std::min(ply + 1, MAX_PLY + 1);
        acc_stack_[cidx].valid = false;
        pending_acc_stack_[cidx].valid = true;
        pending_acc_stack_[cidx].null_move = true;
        pending_acc_stack_[cidx].parent_acc_idx = pidx;  // the caller materialized the node at ply first
    }

    void materialize_accumulator(int ply) {
        const int idx = std::min(ply, MAX_PLY + 1);
        PendingAccumulator& pending = pending_acc_stack_[idx];
        if (!pending.valid) {
            return;
        }
        const int pidx =
            pending.parent_acc_idx;
        if (pending.null_move) {
            acc_stack_[idx] = acc_stack_[pidx];
        } else if (pending.king_move) {
            if (!build_king_child_partially(acc_stack_[pidx], board_, pending.undo, acc_stack_[idx]))
                refresh_acc_via_king_cache(board_, acc_stack_[idx]);
        } else if (!build_child_acc_from_parent(
                       acc_stack_[pidx], board_, pending.undo, acc_stack_[idx])) {
            refresh_acc_via_king_cache(board_, acc_stack_[idx]);
        }
        pending.valid = false;
    }

    int eval_from_accumulator(const EvalAccumulator& acc) const {
        const int stm = board_.stm;
        const NetworkWeights& w = *weights_;
        // One small head per material bucket, selected by piece count (both kings included); set-up positions with
        // more than 32 pieces use the last.
        const std::size_t head_index = static_cast<std::size_t>(std::min(7, (bb::popcount(board_.occ) - 1) / 4));
        const auto& hd = w.output_heads[head_index];
        const AccumulatorArray& us_src =
            (stm == WHITE) ? acc.us_white : acc.us_black;
        const AccumulatorArray& them_src =
            (stm == WHITE) ? acc.us_black : acc.us_white;

        std::array<float, L1_OUT> h2;
        std::array<std::uint8_t, L1_IN> x_q8;
        // Indices of the non-zero groups of four projection inputs. Each step stores eight entries at nnz_count, which
        // is at most the number of groups before that step, so every store stays inside the array.
        alignas(64) std::array<std::uint32_t, L1_IN / 4> nnz_index;
        int nnz_count = 0;
#if ANDYBOT_AVX512
        // int16 pairwise product, 32 channels per step (see quantize_feature_table).
        const __m512i lo = _mm512_setzero_si512();
        const __m512i hi = _mm512_set1_epi16(w.pair_clip);
        const __m512i mult = _mm512_set1_epi16(w.pair_mult);
        const __m512i max_u7 = _mm512_set1_epi16(127);
        const auto make_pairs16 = [&](const AccumulatorArray& source, std::uint8_t* destination) {
            for (std::size_t j = 0; j < PAIRWISE_HALF; j += 32) {
                const __m512i a = _mm512_min_epi16(_mm512_max_epi16(
                    _mm512_loadu_si512(reinterpret_cast<const void*>(source.data() + j)), lo), hi);
                const __m512i b = _mm512_min_epi16(_mm512_max_epi16(
                    _mm512_loadu_si512(reinterpret_cast<const void*>(source.data() + j + PAIRWISE_HALF)), lo), hi);
                const __m512i q = _mm512_min_epi16(
                    _mm512_mulhrs_epi16(_mm512_mullo_epi16(a, b), mult), max_u7);
                const __m256i bytes = _mm512_cvtepi16_epi8(q);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(destination + j), bytes);
                // Record which groups of four bytes are non-zero, as group indices.
                const __mmask8 nz = _mm256_test_epi32_mask(bytes, bytes);
                const int g0 = static_cast<int>((destination - x_q8.data() + static_cast<std::ptrdiff_t>(j)) / 4);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(nnz_index.data() + nnz_count),
                    _mm256_maskz_compress_epi32(nz, _mm256_add_epi32(_mm256_set1_epi32(g0),
                                                                     _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7))));
                nnz_count += static_cast<int>(_mm_popcnt_u32(nz));
            }
        };
        make_pairs16(us_src, x_q8.data());
        make_pairs16(them_src, x_q8.data() + PAIRWISE_HALF);
#elif defined(ANDYBOT_ARM_NEON)
        const int16x8_t zero = vdupq_n_s16(0);
        const int16x8_t clip = vdupq_n_s16(w.pair_clip);
        const int16x8_t mult = vdupq_n_s16(w.pair_mult);
        const int16x8_t max_u7 = vdupq_n_s16(127);
        const auto make_pairs16 = [&](const AccumulatorArray& source, std::uint8_t* destination) {
            for (std::size_t j = 0; j < PAIRWISE_HALF; j += 16) {
                const int16x8_t a0 = vminq_s16(vmaxq_s16(vld1q_s16(source.data() + j), zero), clip);
                const int16x8_t a1 = vminq_s16(vmaxq_s16(vld1q_s16(source.data() + j + 8), zero), clip);
                const int16x8_t b0 = vminq_s16(vmaxq_s16(
                    vld1q_s16(source.data() + j + PAIRWISE_HALF), zero), clip);
                const int16x8_t b1 = vminq_s16(vmaxq_s16(
                    vld1q_s16(source.data() + j + PAIRWISE_HALF + 8), zero), clip);
                const int16x8_t q0 = vminq_s16(vqrdmulhq_s16(vmulq_s16(a0, b0), mult), max_u7);
                const int16x8_t q1 = vminq_s16(vqrdmulhq_s16(vmulq_s16(a1, b1), mult), max_u7);
                const uint8x16_t packed = vcombine_u8(vqmovun_s16(q0), vqmovun_s16(q1));
                vst1q_u8(destination + j, packed);
                const std::size_t first_group =
                    static_cast<std::size_t>(destination - x_q8.data()) / 4 + j / 4;
                for (std::size_t k = 0; k < 4; ++k) {
                    std::uint32_t group_value = 0;
                    std::memcpy(&group_value, destination + j + k * 4, sizeof(group_value));
                    if (group_value != 0) nnz_index[nnz_count++] =
                        static_cast<std::uint32_t>(first_group + k);
                }
            }
        };
        make_pairs16(us_src, x_q8.data());
        make_pairs16(them_src, x_q8.data() + PAIRWISE_HALF);
#else
        // AVX2 form of the AVX-512 pairwise path (same ops per lane), 32 channels per step.
        const __m256i lo = _mm256_setzero_si256();
        const __m256i hi = _mm256_set1_epi16(w.pair_clip);
        const __m256i mult = _mm256_set1_epi16(w.pair_mult);
        const __m256i max_u7 = _mm256_set1_epi16(127);
        const auto make_pairs16 = [&](const AccumulatorArray& source, std::uint8_t* destination) {
            const auto q16 = [&](std::size_t j) {
                const __m256i a = _mm256_min_epi16(_mm256_max_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source.data() + j)), lo), hi);
                const __m256i b = _mm256_min_epi16(_mm256_max_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source.data() + j + PAIRWISE_HALF)), lo), hi);
                return _mm256_min_epi16(_mm256_mulhrs_epi16(_mm256_mullo_epi16(a, b), mult), max_u7);
            };
            for (std::size_t j = 0; j < PAIRWISE_HALF; j += 32) {
                // values are in [0,127] so packus is exact; permute restores order after the per-lane pack.
                const __m256i packed = _mm256_permute4x64_epi64(
                    _mm256_packus_epi16(q16(j), q16(j + 16)), 0xD8);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(destination + j), packed);
                // Non-zero groups of four bytes -> group indices via a 256-entry table (no branches).
                const unsigned nz = ~static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(
                    _mm256_cmpeq_epi32(packed, lo)))) & 0xFFu;
                const int g0 = static_cast<int>((destination - x_q8.data() + static_cast<std::ptrdiff_t>(j)) / 4);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(nnz_index.data() + nnz_count),
                    _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(NNZ_LUT8[nz].data())),
                                     _mm256_set1_epi32(g0)));
                nnz_count += _mm_popcnt_u32(nz);
            }
        };
        make_pairs16(us_src, x_q8.data());
        make_pairs16(them_src, x_q8.data() + PAIRWISE_HALF);
#endif

        project_l1(hd.l1_weights.data(), x_q8.data(), nnz_index.data(), nnz_count,
                   hd.l1_scale.data(), hd.l1_bias.data(), h2.data());

        {
#if ANDYBOT_AVX512
            // The sums are split into independent chains.
            const __m512 z = _mm512_setzero_ps(), one = _mm512_set1_ps(1.0f);
            const __m512 h0 = _mm512_min_ps(_mm512_max_ps(_mm512_loadu_ps(h2.data()), z), one);
            const __m512 h1 = _mm512_min_ps(_mm512_max_ps(_mm512_loadu_ps(h2.data() + 16), z), one);
            alignas(64) float first[64];
            _mm512_store_ps(first, h0); _mm512_store_ps(first + 16, h1);
            _mm512_store_ps(first + 32, _mm512_mul_ps(h0, h0)); _mm512_store_ps(first + 48, _mm512_mul_ps(h1, h1));
            __m512 a0 = _mm512_loadu_ps(hd.l2_bias.data()), b0 = _mm512_loadu_ps(hd.l2_bias.data() + 16);
            __m512 a1 = z, b1 = z, a2 = z, b2 = z, a3 = z, b3 = z;
            const float* W = hd.l2_weights_t.data();
            for (std::size_t i = 0; i < 64; i += 4) {
                const __m512 x0 = _mm512_set1_ps(first[i]), x1 = _mm512_set1_ps(first[i + 1]);
                const __m512 x2 = _mm512_set1_ps(first[i + 2]), x3 = _mm512_set1_ps(first[i + 3]);
                a0 = _mm512_fmadd_ps(x0, _mm512_loadu_ps(W + i * 32), a0);
                b0 = _mm512_fmadd_ps(x0, _mm512_loadu_ps(W + i * 32 + 16), b0);
                a1 = _mm512_fmadd_ps(x1, _mm512_loadu_ps(W + i * 32 + 32), a1);
                b1 = _mm512_fmadd_ps(x1, _mm512_loadu_ps(W + i * 32 + 48), b1);
                a2 = _mm512_fmadd_ps(x2, _mm512_loadu_ps(W + i * 32 + 64), a2);
                b2 = _mm512_fmadd_ps(x2, _mm512_loadu_ps(W + i * 32 + 80), b2);
                a3 = _mm512_fmadd_ps(x3, _mm512_loadu_ps(W + i * 32 + 96), a3);
                b3 = _mm512_fmadd_ps(x3, _mm512_loadu_ps(W + i * 32 + 112), b3);
            }
            const __m512 s0 = _mm512_min_ps(_mm512_max_ps(
                _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)), z), one);
            const __m512 s1 = _mm512_min_ps(_mm512_max_ps(
                _mm512_add_ps(_mm512_add_ps(b0, b1), _mm512_add_ps(b2, b3)), z), one);
            const float* O = hd.out_weights.data();
            __m512 t = _mm512_mul_ps(h0, _mm512_loadu_ps(O));
            t = _mm512_fmadd_ps(h1, _mm512_loadu_ps(O + 16), t);
            __m512 u = _mm512_mul_ps(_mm512_mul_ps(h0, h0), _mm512_loadu_ps(O + 32));
            u = _mm512_fmadd_ps(_mm512_mul_ps(h1, h1), _mm512_loadu_ps(O + 48), u);
            t = _mm512_fmadd_ps(s0, _mm512_loadu_ps(O + 64), t);
            u = _mm512_fmadd_ps(s1, _mm512_loadu_ps(O + 80), u);
            t = _mm512_fmadd_ps(_mm512_mul_ps(s0, s0), _mm512_loadu_ps(O + 96), t);
            u = _mm512_fmadd_ps(_mm512_mul_ps(s1, s1), _mm512_loadu_ps(O + 112), u);
            const float value = hd.out_bias + _mm512_reduce_add_ps(_mm512_add_ps(t, u));
#elif defined(ANDYBOT_ARM_NEON)
            const float32x4_t zero = vdupq_n_f32(0.0f);
            const float32x4_t one = vdupq_n_f32(1.0f);
            alignas(16) float first[64];
            for (int i = 0; i < 32; i += 4) {
                const float32x4_t h = vminq_f32(vmaxq_f32(vld1q_f32(h2.data() + i), zero), one);
                vst1q_f32(first + i, h);
                vst1q_f32(first + 32 + i, vmulq_f32(h, h));
            }

            // Four independent accumulation chains per four-output tile limit dependency depth.
            alignas(16) float second[32];
            const float* W = hd.l2_weights_t.data();
            for (int q = 0; q < 8; ++q) {
                float32x4_t sum0 = vld1q_f32(hd.l2_bias.data() + q * 4);
                float32x4_t sum1 = zero, sum2 = zero, sum3 = zero;
                for (int i = 0; i < 64; i += 4) {
                    const float x0 = first[i + 0], x1 = first[i + 1];
                    const float x2 = first[i + 2], x3 = first[i + 3];
                    sum0 = vfmaq_n_f32(sum0, vld1q_f32(W + (i + 0) * 32 + q * 4), x0);
                    sum1 = vfmaq_n_f32(sum1, vld1q_f32(W + (i + 1) * 32 + q * 4), x1);
                    sum2 = vfmaq_n_f32(sum2, vld1q_f32(W + (i + 2) * 32 + q * 4), x2);
                    sum3 = vfmaq_n_f32(sum3, vld1q_f32(W + (i + 3) * 32 + q * 4), x3);
                }
                float32x4_t sv = vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3));
                sv = vminq_f32(vmaxq_f32(sv, zero), one);
                vst1q_f32(second + q * 4, sv);
            }

            // Skip connection and the squared activations form the four 32-wide output groups.
            const float* O = hd.out_weights.data();
            float32x4_t total = zero;
            for (int i = 0; i < 32; i += 4) {
                const float32x4_t h = vminq_f32(vmaxq_f32(vld1q_f32(h2.data() + i), zero), one);
                const float32x4_t h_sq = vmulq_f32(h, h);
                const float32x4_t sv = vld1q_f32(second + i);
                const float32x4_t sv_sq = vmulq_f32(sv, sv);
                total = vfmaq_f32(total, h, vld1q_f32(O + i));
                total = vfmaq_f32(total, h_sq, vld1q_f32(O + 32 + i));
                total = vfmaq_f32(total, sv, vld1q_f32(O + 64 + i));
                total = vfmaq_f32(total, sv_sq, vld1q_f32(O + 96 + i));
            }
            const float value = hd.out_bias + vaddvq_f32(total);
#else
            const __m256 z = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
            __m256 h[4];
            alignas(32) float first[64];
            for (int k = 0; k < 4; ++k) {
                h[k] = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(h2.data() + 8 * k), z), one);
                _mm256_store_ps(first + 8 * k, h[k]);
                _mm256_store_ps(first + 32 + 8 * k, _mm256_mul_ps(h[k], h[k]));
            }
            __m256 sum[4][4];  // [chain][eight outputs]
            for (int q = 0; q < 4; ++q) {
                sum[0][q] = _mm256_loadu_ps(hd.l2_bias.data() + 8 * q);
                sum[1][q] = z; sum[2][q] = z; sum[3][q] = z;
            }
            const float* W = hd.l2_weights_t.data();
            for (std::size_t i = 0; i < 64; i += 4)
                for (int c = 0; c < 4; ++c) {
                    const __m256 x = _mm256_set1_ps(first[i + c]);
                    const float* row = W + (i + c) * 32;
                    sum[c][0] = _mm256_fmadd_ps(x, _mm256_loadu_ps(row), sum[c][0]);
                    sum[c][1] = _mm256_fmadd_ps(x, _mm256_loadu_ps(row + 8), sum[c][1]);
                    sum[c][2] = _mm256_fmadd_ps(x, _mm256_loadu_ps(row + 16), sum[c][2]);
                    sum[c][3] = _mm256_fmadd_ps(x, _mm256_loadu_ps(row + 24), sum[c][3]);
                }
            __m256 sv[4];
            for (int q = 0; q < 4; ++q)
                sv[q] = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(_mm256_add_ps(sum[0][q], sum[1][q]),
                                                                  _mm256_add_ps(sum[2][q], sum[3][q])), z), one);
            const float* O = hd.out_weights.data();
            __m256 tl = _mm256_mul_ps(h[0], _mm256_loadu_ps(O)), th = _mm256_mul_ps(h[1], _mm256_loadu_ps(O + 8));
            tl = _mm256_fmadd_ps(h[2], _mm256_loadu_ps(O + 16), tl);
            th = _mm256_fmadd_ps(h[3], _mm256_loadu_ps(O + 24), th);
            __m256 ul = _mm256_mul_ps(_mm256_mul_ps(h[0], h[0]), _mm256_loadu_ps(O + 32));
            __m256 uh = _mm256_mul_ps(_mm256_mul_ps(h[1], h[1]), _mm256_loadu_ps(O + 40));
            ul = _mm256_fmadd_ps(_mm256_mul_ps(h[2], h[2]), _mm256_loadu_ps(O + 48), ul);
            uh = _mm256_fmadd_ps(_mm256_mul_ps(h[3], h[3]), _mm256_loadu_ps(O + 56), uh);
            tl = _mm256_fmadd_ps(sv[0], _mm256_loadu_ps(O + 64), tl);
            th = _mm256_fmadd_ps(sv[1], _mm256_loadu_ps(O + 72), th);
            ul = _mm256_fmadd_ps(sv[2], _mm256_loadu_ps(O + 80), ul);
            uh = _mm256_fmadd_ps(sv[3], _mm256_loadu_ps(O + 88), uh);
            tl = _mm256_fmadd_ps(_mm256_mul_ps(sv[0], sv[0]), _mm256_loadu_ps(O + 96), tl);
            th = _mm256_fmadd_ps(_mm256_mul_ps(sv[1], sv[1]), _mm256_loadu_ps(O + 104), th);
            ul = _mm256_fmadd_ps(_mm256_mul_ps(sv[2], sv[2]), _mm256_loadu_ps(O + 112), ul);
            uh = _mm256_fmadd_ps(_mm256_mul_ps(sv[3], sv[3]), _mm256_loadu_ps(O + 120), uh);
            // Horizontal sum of the eight lanes.
            const __m256 r8 = _mm256_add_ps(_mm256_add_ps(tl, ul), _mm256_add_ps(th, uh));
            __m128 r4 = _mm_add_ps(_mm256_castps256_ps128(r8), _mm256_extractf128_ps(r8, 1));
            r4 = _mm_add_ps(r4, _mm_movehl_ps(r4, r4));
            r4 = _mm_add_ss(r4, _mm_shuffle_ps(r4, r4, 1));
            const float value = hd.out_bias + _mm_cvtss_f32(r4);
#endif
            return static_cast<int>(std::clamp(value * 410.0f, -10000.0f, 10000.0f));
        }
    }
