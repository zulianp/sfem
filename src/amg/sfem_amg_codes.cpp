#include "sfem_amg_codes.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include "sfem_API.hpp"
#include "sfem_TeamOperator.hpp"
#include "sfem_fresh_buffer.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_amg_codes_cuda.hpp"
#endif

namespace sfem {

    namespace {

        bool on_device(const SharedBuffer<count_t> &row_ptr) { return row_ptr->mem_space() == smesh::MEMORY_SPACE_DEVICE; }

        // The codes of a block, seen in the words that hold them.
        const int16_t *codes_at(const int *const words, const ptrdiff_t block, const int entries) {
            return reinterpret_cast<const int16_t *>(&words[block * amg_code_words(entries)]);
        }

        float factor_of(const int16_t exponent) {
            const int bits = int(exponent) << 23;
            float     ret;
            memcpy(&ret, &bits, sizeof(ret));
            return ret;
        }

        void encode_block(const int entries, const float *const a, int *const words) {
            float largest = 0;
            for (int e = 0; e < entries; ++e) largest = std::max(largest, std::abs(a[e]));
            const int   exponent = largest > 0 ? std::max(0, std::ilogb(largest) + 127 - 14) : 0;
            const float inverse  = exponent > 0 ? std::ldexp(1.f, 127 - exponent) : 0.f;
            auto *const codes    = reinterpret_cast<int16_t *>(words);
            for (int e = 0; e < entries; ++e) {
                codes[e] = int16_t(std::min(32767.f, std::max(-32767.f, std::nearbyint(a[e] * inverse))));
            }
            codes[entries] = int16_t(exponent);
            for (int e = entries + 1; e < 2 * amg_code_words(entries); ++e) codes[e] = 0;
        }

        // y += A x for one block, or A^T x. Without `omp simd reduction` over a row: gcc 12 and 13 with SVE return
        // wrong sums for short rows at -O3. The NEON of a double x is 1.2 to 1.4 times as fast as the loops on Grace.
        template <int B, int M, bool TRANSPOSED, typename T>
        inline void add_block(const int16_t *const a, const T *const x, T *const y) {
            const T factor = factor_of(a[B * M]);
#ifdef __ARM_NEON
            if constexpr (std::is_same<T, double>::value && (M == 6 || M == 3)) {
                // Reads up to two codes past a row: in the block's words, whose last hold the exponent.
                const auto row = [a](const int b, float64x2_t *const v) {
                    if constexpr (M == 6) {
                        const int16x8_t r  = vld1q_s16(&a[b * M]);
                        const int32x4_t lo = vmovl_s16(vget_low_s16(r));
                        v[0]               = vcvtq_f64_s64(vmovl_s32(vget_low_s32(lo)));
                        v[1]               = vcvtq_f64_s64(vmovl_high_s32(lo));
                        v[2]               = vcvtq_f64_s64(vmovl_s32(vget_low_s32(vmovl_high_s16(r))));
                    } else {
                        const int32x4_t r = vmovl_s16(vld1_s16(&a[b * M]));
                        v[0]              = vcvtq_f64_s64(vmovl_s32(vget_low_s32(r)));
                        v[1]              = vsetq_lane_f64(double(vgetq_lane_s32(r, 2)), vdupq_n_f64(0), 0);
                    }
                };
                constexpr int PAIRS = (M + 1) / 2;
                float64x2_t   v[PAIRS];
                if constexpr (TRANSPOSED) {
                    float64x2_t sum[PAIRS];
                    for (int p = 0; p < PAIRS; ++p) sum[p] = vdupq_n_f64(0);
                    for (int b = 0; b < B; ++b) {
                        row(b, v);
                        for (int p = 0; p < PAIRS; ++p) sum[p] = vfmaq_n_f64(sum[p], v[p], x[b]);
                    }
                    for (int p = 0; p < M / 2; ++p) vst1q_f64(&y[2 * p], vfmaq_n_f64(vld1q_f64(&y[2 * p]), sum[p], factor));
                    if (M % 2) y[M - 1] += vgetq_lane_f64(sum[PAIRS - 1], 0) * factor;
                } else {
                    float64x2_t in[PAIRS];
                    for (int p = 0; p < M / 2; ++p) in[p] = vld1q_f64(&x[2 * p]);
                    if (M % 2) in[PAIRS - 1] = vsetq_lane_f64(x[M - 1], vdupq_n_f64(0), 0);
                    for (int b = 0; b < B; ++b) {
                        row(b, v);
                        float64x2_t sum = vmulq_f64(v[0], in[0]);
                        for (int p = 1; p < PAIRS; ++p) sum = vfmaq_f64(sum, v[p], in[p]);
                        y[b] += vaddvq_f64(sum) * factor;
                    }
                }
                return;
            }
#endif
            T sum[TRANSPOSED ? M : B] = {0};
            for (int b = 0; b < B; ++b) {
                for (int m = 0; m < M; ++m) sum[TRANSPOSED ? m : b] += T(a[b * M + m]) * x[TRANSPOSED ? b : m];
            }
            for (int o = 0; o < (TRANSPOSED ? M : B); ++o) y[o] += sum[o] * factor;
        }

        template <int B, int M>
        void add_product(const ptrdiff_t begin, const ptrdiff_t end, const AMGCodes &A, const real_t *const x, real_t *const y) {
            constexpr int        AHEAD  = 16;
            const count_t *const rowptr = A.row_ptr->data();
            const idx_t *const   colidx = A.col_idx->data();
            const int *const codes = A.codes->data(), *const rest = A.rest ? A.rest->data() : nullptr;
            for (ptrdiff_t i = begin; i < end; ++i) {
                real_t sum[B] = {0};
                for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                    const int16_t *const a = codes_at(codes, k, B * M);
                    __builtin_prefetch(a + ptrdiff_t(AHEAD) * 2 * amg_code_words(B * M));
                    add_block<B, M, false>(a, &x[ptrdiff_t(colidx[k]) * M], sum);
                }
                if (rest) add_block<B, M, false>(codes_at(rest, i, B * M), &x[i * M], sum);
                for (int b = 0; b < B; ++b) y[i * B + b] += sum[b];
            }
        }

        template <int B, int M>
        void add_transposed(const ptrdiff_t     begin,
                            const ptrdiff_t     end,
                            const AMGCodes     &P,
                            const AMGTranspose &R,
                            const real_t *const x,
                            real_t *const       y) {
            const count_t *const rowptr = R.row_ptr->data(), *const entry = R.entry->data();
            const idx_t *const row   = R.row->data();
            const int *const   codes = P.codes->data();
            for (ptrdiff_t c = begin; c < end; ++c) {
                real_t sum[M] = {0};
                for (count_t k = rowptr[c]; k < rowptr[c + 1]; ++k) {
                    add_block<B, M, true>(codes_at(codes, entry[k], B * M), &x[ptrdiff_t(row[k]) * B], sum);
                }
                for (int m = 0; m < M; ++m) y[c * M + m] += sum[m];
            }
        }

    }  // namespace

    AMGCodes encode(const AMGMatrix &A, const bool with_rest, const SharedBuffer<real_t> &frame) {
        const int entries = A.row_block_size() * A.col_block_size(), words = amg_code_words(entries);
        if (entries > AMG_MAX_ENTRIES) SFEM_ERROR("AMG: codes for blocks of %d x %d\n", A.row_block_size(), A.col_block_size());
#ifdef SFEM_ENABLE_CUDA
        if (on_device(A.row_ptr)) return d_encode(A, with_rest, frame);
#endif
        SFEM_TRACE_SCOPE("amg::encode");
        const ptrdiff_t      n = ptrdiff_t(A.row_ptr->size()) - 1;
        AMGCodes             ret{A.row_block_size(),
                                 A.col_block_size(),
                                 n,
                                 A.block_cols_,
                                 A.row_ptr,
                                 A.col_idx,
                                 create_fresh_buffer<int>(ptrdiff_t(A.col_idx->size()) * words),
                                 with_rest ? create_fresh_buffer<int>(n * words) : nullptr};
        const count_t *const rowptr = A.row_ptr->data();
        const float *const   values = A.values->data();
        int *const           codes  = ret.codes->data();
        const int            block = A.row_block_size(), functions = affine_functions(block);
#pragma omp parallel for schedule(static)
        for (ptrdiff_t i = 0; i < n; ++i) {
            float        left[AMG_MAX_ENTRIES]  = {0}, other[AMG_MAX_ENTRIES];
            double       half[AMG_MAX_ENTRIES]  = {0}, moved[AMG_MAX_ENTRIES];
            const float *own                    = nullptr;
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                const float *const a = &values[ptrdiff_t(k) * entries];
                encode_block(entries, a, &codes[ptrdiff_t(k) * words]);
                const idx_t j = A.col_idx->data()[k];
                if (!with_rest || (j != i && !frame)) continue;
                const int16_t *const code   = codes_at(codes, k, entries);
                const float          factor = factor_of(code[entries]);
                float *const         rest   = j == i ? left : other;
                for (int e = 0; e < entries; ++e) rest[e] = a[e] - code[e] * factor;
                if (j == i) own = a;
                if (j != i) {
                    const AffineRest<double> turn(functions, &frame->data()[4 * i], &frame->data()[4 * ptrdiff_t(j)]);
                    for (int r = 0; r < block; ++r) turn.add_row(block, functions, &other[r * block], &half[r * block]);
                }
            }
            if (frame && own) {
                for (int r = 0; r < block; ++r) {
                    for (int c = 0; c < block; ++c) moved[r * block + c] = half[r * block + c] + half[c * block + r];
                }
                drop_empty(block, own, moved);
                for (int e = 0; e < entries; ++e) left[e] += float(moved[e]);
            }
            if (with_rest) encode_block(entries, left, &ret.rest->data()[i * words]);
        }
        return ret;
    }

    std::shared_ptr<Operator<real_t>> product_op(const AMGCodes &A) {
#ifdef SFEM_ENABLE_CUDA
        if (on_device(A.row_ptr)) return d_product_op(A);
#endif
        return make_team_lambda_op<real_t>(
                A.block_rows * A.row_block,
                A.block_cols * A.col_block,
                false,
                [A](const Team &team, const real_t *const x, real_t *const y) {
                    const ptrdiff_t begin = team.begin / A.row_block, end = team.end / A.row_block;
                    if (A.row_block == 12 && A.col_block == 12) return add_product<12, 12>(begin, end, A, x, y);
                    switch (A.row_block * 10 + A.col_block) {
                        case 22:
                            return add_product<2, 2>(begin, end, A, x, y);
                        case 23:
                            return add_product<2, 3>(begin, end, A, x, y);
                        case 33:
                            return add_product<3, 3>(begin, end, A, x, y);
                        case 36:
                            return add_product<3, 6>(begin, end, A, x, y);
                        case 44:
                            return add_product<4, 4>(begin, end, A, x, y);
                        case 66:
                            return add_product<6, 6>(begin, end, A, x, y);
                        default:
                            SFEM_ERROR("AMG: no product for the codes of blocks of %d x %d\n", A.row_block, A.col_block);
                    }
                });
    }

    std::shared_ptr<Operator<real_t>> transposed_op(const AMGCodes &P, const AMGTranspose &R) {
#ifdef SFEM_ENABLE_CUDA
        if (on_device(P.row_ptr)) return d_transposed_op(P, R);
#endif
        return make_team_lambda_op<real_t>(
                R.rows() * P.col_block,
                P.block_rows * P.row_block,
                false,
                [P, R](const Team &team, const real_t *const x, real_t *const y) {
                    const ptrdiff_t begin = team.begin / P.col_block, end = team.end / P.col_block;
                    switch (P.row_block * 10 + P.col_block) {
                        case 23:
                            return add_transposed<2, 3>(begin, end, P, R, x, y);
                        case 33:
                            return add_transposed<3, 3>(begin, end, P, R, x, y);
                        case 36:
                            return add_transposed<3, 6>(begin, end, P, R, x, y);
                        case 66:
                            return add_transposed<6, 6>(begin, end, P, R, x, y);
                        default:
                            SFEM_ERROR("AMG: no restriction for the codes of blocks of %d x %d\n", P.row_block, P.col_block);
                    }
                });
    }

}  // namespace sfem
