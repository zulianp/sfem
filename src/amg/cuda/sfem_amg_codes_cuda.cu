#include "sfem_amg_codes_cuda.hpp"

#include "sfem_execution_context.hpp"
#include "sfem_sparse_pattern_cuda.cuh"

namespace sfem {

    namespace {

        template <int ENTRIES>
        constexpr int WORDS = amg_code_words(ENTRIES);

        __device__ void encode_block(const int entries, const float *const a, const int n_words, int *const words) {
            float largest = 0;
            for (int e = 0; e < entries; ++e) largest = fmaxf(largest, fabsf(a[e]));
            const int   exponent = largest > 0 ? max(0, ((__float_as_int(largest) >> 23) & 255) - 14) : 0;
            const float inverse  = exponent > 0 ? __int_as_float((254 - exponent) << 23) : 0.f;
            const auto  code     = [&](const int e) {
                return e < entries ? min(32767, max(-32767, __float2int_rn(a[e] * inverse))) : (e == entries ? exponent : 0);
            };
            for (int w = 0; w < n_words; ++w) words[w] = (code(2 * w) & 0xffff) | (code(2 * w + 1) << 16);
        }

        __global__ void encode_kernel(const ptrdiff_t    n,
                                      const int          entries,
                                      const int          words,
                                      const float *const values,
                                      int *const         codes) {
            SFEM_THREAD_ITEM(k, n);
            encode_block(entries, &values[k * entries], words, &codes[k * words]);
        }

        constexpr int REST_ROWS = 16;  // of A in blocks, per block of threads
        constexpr int MOST_ROWS = 12;  // of a block of A

        // What the codes of the diagonal blocks leave out and, with frames, those of the others (AffineRest): a thread per row of
        // a block, which sums E T / 2; its transpose comes from the others.
        __global__ void rest_kernel(const ptrdiff_t      n,
                                    const int            block,
                                    const int            words,
                                    const count_t *const rowptr,
                                    const idx_t *const   colidx,
                                    const float *const   values,
                                    const int *const     codes,
                                    const real_t *const  frame,
                                    int *const           rest) {
            __shared__ float shared[REST_ROWS][MOST_ROWS * MOST_ROWS], own_diagonal[REST_ROWS][MOST_ROWS];
            const int mine = threadIdx.x / block, r = threadIdx.x % block, entries = block * block, F = affine_functions(block);
            const ptrdiff_t i      = ptrdiff_t(blockIdx.x) * REST_ROWS + mine;
            const bool      active = i < n;
            float           own[MOST_ROWS], others[MOST_ROWS];
            for (int e = 0; e < block; ++e) own[e] = others[e] = 0;
            if (active) {
                own_diagonal[mine][r] = 0;
                for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                    const ptrdiff_t j = colidx[k];
                    if (j != i && !frame) continue;
                    const short *const code   = (const short *)&codes[ptrdiff_t(k) * words];
                    const float        factor = __int_as_float(int(code[entries]) << 23);
                    const float *const a      = &values[ptrdiff_t(k) * entries + r * block];
                    if (j == i) {
                        own_diagonal[mine][r] = a[r];
                        for (int e = 0; e < block; ++e) own[e] += a[e] - code[r * block + e] * factor;
                        continue;
                    }
                    float left[MOST_ROWS];
                    for (int e = 0; e < block; ++e) left[e] = a[e] - code[r * block + e] * factor;
                    AffineRest<float>(F, &frame[4 * i], &frame[4 * j]).add_row(block, F, left, others);
                }
                for (int e = 0; e < block; ++e) shared[mine][r * block + e] = others[e];
            }
            __syncthreads();
            if (active) {
                for (int e = 0; e < block; ++e) {
                    own[e] += others[e] + shared[mine][e * block + r];
                    // As drop_empty.
                    if (frame && (own_diagonal[mine][r] == 0 || own_diagonal[mine][e] == 0)) own[e] = 0;
                }
            }
            __syncthreads();
            if (active) {
                for (int e = 0; e < block; ++e) shared[mine][r * block + e] = own[e];
            }
            __syncthreads();
            if (active && r == 0) encode_block(entries, shared[mine], words, &rest[i * words]);
        }

        // What becomes of A x, row by row.
        struct RowOutput {
            bool          adds{false};  // y += A x, else y = A x
            const real_t *b{nullptr};   // y = b - A x
            const float  *D{nullptr};   // y = beta y + D (A x - b), D a block for each row; x null for zero
            real_t        beta{0};
            real_t       *r{nullptr};  // with D: A x - b
        };

        // A x, or A^T x with the blocks `entry` of A in its rows `col`; blocks of B x M. G threads for the blocks of each row,
        // the rest of a diagonal block the last of them, times S that share the rows of a block.
        template <int B, int M, int G, int S, bool TRANSPOSED>
        __global__ void product_kernel(const ptrdiff_t      n,
                                       const count_t *const rowptr,
                                       const idx_t *const   col,
                                       const count_t *const entry,
                                       const int *const     codes,
                                       const int *const     rest,
                                       const real_t *const  x,
                                       real_t *const        y,
                                       const RowOutput      to) {
            constexpr int   ENTRIES = B * M, OUT = TRANSPOSED ? M : B, IN = TRANSPOSED ? B : M, THREADS = G * S;
            constexpr int   OWN = OUT / S, OWN_WORDS = S == 1 ? WORDS<ENTRIES> : ENTRIES / S / 2;
            const ptrdiff_t thread = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x;
            const ptrdiff_t row    = thread / THREADS;
            const int       lane = int(thread % THREADS), across = lane % G, part_of_block = lane / G;
            const bool      active = row < n;
            real_t          sum[OWN];
            static_assert(S == 1 || (!TRANSPOSED && OUT % S == 0 && ENTRIES / S % 2 == 0), "whole rows in whole words");
#pragma unroll
            for (int o = 0; o < OWN; ++o) sum[o] = 0;
            if (active && x) {
                const count_t end = rowptr[row + 1];
                for (count_t k = rowptr[row] + across; k < end + (rest ? 1 : 0); k += G) {
                    const bool       last = k == end;
                    const int *const words =
                            last ? &rest[row * WORDS<ENTRIES>] : &codes[ptrdiff_t(TRANSPOSED ? entry[k] : k) * WORDS<ENTRIES>];
                    const real_t *const xk = &x[(last ? row : ptrdiff_t(col[k])) * IN];
                    real_t              in[IN], part[OWN];
#pragma unroll
                    for (int i = 0; i < IN; ++i) in[i] = xk[i];
#pragma unroll
                    for (int o = 0; o < OWN; ++o) part[o] = 0;
                    int exponent = S == 1 ? 0 : int(((const short *)words)[ENTRIES]);
#pragma unroll
                    for (int w = 0; w < OWN_WORDS; ++w) {
                        const int word = words[part_of_block * OWN_WORDS + w];
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const int e = 2 * w + half, code = half ? word >> 16 : int(short(word));
                            if (e < ENTRIES) part[TRANSPOSED ? e % M : e / M] += real_t(code) * in[TRANSPOSED ? e / M : e % M];
                            if (e == ENTRIES) exponent = code;
                        }
                    }
                    const real_t factor = __int_as_float(exponent << 23);
#pragma unroll
                    for (int o = 0; o < OWN; ++o) sum[o] += part[o] * factor;
                }
            }
#pragma unroll
            for (int o = 0; o < OWN; ++o)
#pragma unroll
                for (int s = G / 2; s > 0; s /= 2) sum[o] += __shfl_down_sync(0xffffffffu, sum[o], s, G);
            const ptrdiff_t first = row * OUT + part_of_block * OWN;
            if (to.D) {
                // The threads share the rows of D.
#pragma unroll
                for (int o = 0; o < OWN; ++o) {
                    if (active && across == 0) sum[o] -= to.b[first + o];
                    if (active && across == 0 && to.r) to.r[first + o] = sum[o];
                }
                real_t all[OUT];
#pragma unroll
                for (int o = 0; o < OUT; ++o) {
                    all[o] = THREADS > 1 ? __shfl_sync(0xffffffffu, sum[o % OWN], o / OWN * G, THREADS) : sum[o % OWN];
                }
                if (!active) return;
                for (int o = lane; o < OUT; o += THREADS) {
                    real_t by_row = 0;
#pragma unroll
                    for (int e = 0; e < OUT; ++e) by_row += real_t(to.D[(row * OUT + o) * OUT + e]) * all[e];
                    y[row * OUT + o] = (to.beta != 0 ? to.beta * y[row * OUT + o] : real_t(0)) + by_row;
                }
                return;
            }
            if (active && across == 0) {
#pragma unroll
                for (int o = 0; o < OWN; ++o) {
                    y[first + o] = to.adds ? y[first + o] + sum[o] : (to.b ? to.b[first + o] - sum[o] : sum[o]);
                }
            }
        }

        // The product with codes, and in the same pass over the rows what a cycle does with it.
        class CodedProduct final : public SmoothedProduct {
        public:
            ptrdiff_t                                                                  rows_, cols_;
            bool                                                                       adds_;
            std::function<void(const real_t *const, real_t *const, const RowOutput &)> run_;

            CodedProduct(const ptrdiff_t                                                            rows,
                         const ptrdiff_t                                                            cols,
                         const bool                                                                 adds,
                         std::function<void(const real_t *const, real_t *const, const RowOutput &)> run)
                : rows_(rows), cols_(cols), adds_(adds), run_(std::move(run)) {}

            ptrdiff_t        rows() const override { return rows_; }
            ptrdiff_t        cols() const override { return cols_; }
            ExecutionContext execution_context() const override { return EXECUTION_SPACE_DEVICE; }
            OperatorOutput   output() const override { return adds_ ? OperatorOutput::ADDED : OperatorOutput::REPLACED; }

            int apply(const real_t *const x, real_t *const y) override {
                RowOutput to;
                to.adds = adds_;
                run_(x, y, to);
                return SFEM_SUCCESS;
            }

            bool residual(const real_t *const b, const real_t *const x, real_t *const r) override {
                RowOutput to;
                to.b = b;
                run_(x, r, to);
                return true;
            }

            void smooth(const float *const  D,
                        const real_t *const b,
                        const real_t *const x,
                        const real_t        beta,
                        real_t *const       p,
                        real_t *const       r) override {
                RowOutput to;
                to.b    = b;
                to.D    = D;
                to.beta = beta;
                to.r    = r;
                run_(x, p, to);
            }
        };

        template <int B, int M, bool TRANSPOSED>
        std::shared_ptr<Operator<real_t>> make_product(const AMGCodes &A, const AMGTranspose &R) {
            const ptrdiff_t n      = TRANSPOSED ? R.rows() : A.block_rows;
            const auto      rowptr = TRANSPOSED ? R.row_ptr : A.row_ptr;
            const auto      col    = TRANSPOSED ? R.row : A.col_idx;
            const auto      stream = (cudaStream_t)default_device_stream();
            // Threads per row: about two blocks for each, times those that share the rows of a large block. LDP24's first coarse
            // matrix, 2,404 rows of 14 blocks of 12 x 12, takes 8 us on a GH200 instead of 14, with 12,000 rows 41 instead of 76.
            constexpr int SPLIT = TRANSPOSED || B * M % 4 != 0 || B % 6 != 0 ? 1 : B / 6 * 2, MOST = 32 / SPLIT;
            const double  mean  = double(col->size()) / double(std::max(ptrdiff_t(1), n));
            int           group = 1;
            while (group < MOST && 2 * group < mean) group *= 2;
            // A prolongation adds its correction, what else there is replaces.
            return std::make_shared<CodedProduct>(
                    n * (TRANSPOSED ? M : B),
                    TRANSPOSED ? A.block_rows * B : A.block_cols * M,
                    !TRANSPOSED && !A.rest,
                    [=, codes = A.codes, rest = A.rest, entry = R.entry](
                            const real_t *const x, real_t *const y, const RowOutput &to) {
                        if (n <= 0) return;
                        const auto run = [&](auto *const kernel) {
                            const int threads = 128;
                            kernel<<<(n * group * SPLIT + threads - 1) / threads, threads, 0, stream>>>(
                                    n,
                                    rowptr->data(),
                                    col->data(),
                                    TRANSPOSED ? entry->data() : nullptr,
                                    codes->data(),
                                    !TRANSPOSED && rest ? rest->data() : nullptr,
                                    x,
                                    y,
                                    to);
                            SFEM_CHECK_LAUNCH(stream);
                        };
                        switch (group) {
                            case 1:
                                return run(product_kernel<B, M, 1, SPLIT, TRANSPOSED>);
                            case 2:
                                return run(product_kernel<B, M, 2, SPLIT, TRANSPOSED>);
                            case 4:
                                return run(product_kernel<B, M, 4, SPLIT, TRANSPOSED>);
                            case 8:
                                return run(product_kernel<B, M, 8, SPLIT, TRANSPOSED>);
                            case 16:
                                if constexpr (MOST >= 16) return run(product_kernel<B, M, 16, SPLIT, TRANSPOSED>);
                                break;
                            default:
                                if constexpr (MOST >= 32) return run(product_kernel<B, M, 32, SPLIT, TRANSPOSED>);
                        }
                    });
        }

    }  // namespace

    AMGCodes d_encode(const AMGMatrix &A, const bool with_rest, const SharedBuffer<real_t> &frame) {
        SFEM_TRACE_SCOPE("amg::d_encode");
        const int       rb = A.row_block_size(), cb = A.col_block_size(), entries = rb * cb, words = amg_code_words(entries);
        const ptrdiff_t n = ptrdiff_t(A.row_ptr->size()) - 1, blocks = A.col_idx->size();
        const auto      stream = (cudaStream_t)default_device_stream();
        AMGCodes        ret{rb, cb, n, A.block_cols_, A.row_ptr, A.col_idx, d_result<int>(blocks * words), nullptr};
        SFEM_LAUNCH_ITEMS(encode_kernel, blocks, stream, blocks, entries, words, A.values->data(), ret.codes->data());
        if (with_rest) {
            ret.rest = d_result<int>(n * words);
            if (n > 0) {
                rest_kernel<<<(n + REST_ROWS - 1) / REST_ROWS, REST_ROWS * rb, 0, stream>>>(n,
                                                                                            rb,
                                                                                            words,
                                                                                            A.row_ptr->data(),
                                                                                            A.col_idx->data(),
                                                                                            A.values->data(),
                                                                                            ret.codes->data(),
                                                                                            frame ? frame->data() : nullptr,
                                                                                            ret.rest->data());
                SFEM_CHECK_LAUNCH(stream);
            }
        }
        return ret;
    }

    std::shared_ptr<Operator<real_t>> d_product_op(const AMGCodes &A) {
        if (A.row_block == 12 && A.col_block == 12) return make_product<12, 12, false>(A, {});
        switch (A.row_block * 10 + A.col_block) {
            case 22:
                return make_product<2, 2, false>(A, {});
            case 23:
                return make_product<2, 3, false>(A, {});
            case 33:
                return make_product<3, 3, false>(A, {});
            case 36:
                return make_product<3, 6, false>(A, {});
            case 44:
                return make_product<4, 4, false>(A, {});
            case 66:
                return make_product<6, 6, false>(A, {});
            default:
                SFEM_ERROR("AMG: no device product for the codes of blocks of %d x %d\n", A.row_block, A.col_block);
        }
        return nullptr;
    }

    std::shared_ptr<Operator<real_t>> d_transposed_op(const AMGCodes &P, const AMGTranspose &R) {
        switch (P.row_block * 10 + P.col_block) {
            case 23:
                return make_product<2, 3, true>(P, R);
            case 33:
                return make_product<3, 3, true>(P, R);
            case 36:
                return make_product<3, 6, true>(P, R);
            case 66:
                return make_product<6, 6, true>(P, R);
            default:
                SFEM_ERROR("AMG: no device restriction for the codes of blocks of %d x %d\n", P.row_block, P.col_block);
        }
        return nullptr;
    }

}  // namespace sfem
