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

        __global__ void rest_kernel(const ptrdiff_t      n,
                                    const int            entries,
                                    const int            words,
                                    const count_t *const rowptr,
                                    const idx_t *const   colidx,
                                    const float *const   values,
                                    const int *const     codes,
                                    int *const           rest) {
            SFEM_THREAD_ITEM(i, n);
            float left[AMG_MAX_ENTRIES];
            for (int e = 0; e < entries; ++e) left[e] = 0;
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                if (colidx[k] != i) continue;
                const short *const code   = (const short *)&codes[ptrdiff_t(k) * words];
                const float        factor = __int_as_float(int(code[entries]) << 23);
                for (int e = 0; e < entries; ++e) left[e] = values[ptrdiff_t(k) * entries + e] - code[e] * factor;
            }
            encode_block(entries, left, words, &rest[i * words]);
        }

        // y += A x, or A^T x with the blocks `entry` of A in its rows `col`; blocks of B x M. G threads for each row,
        // the rest of a diagonal block the last of its row.
        template <int B, int M, int G, bool TRANSPOSED>
        __global__ void product_kernel(const ptrdiff_t      n,
                                       const count_t *const rowptr,
                                       const idx_t *const   col,
                                       const count_t *const entry,
                                       const int *const     codes,
                                       const int *const     rest,
                                       const real_t *const  x,
                                       real_t *const        y) {
            constexpr int   ENTRIES = B * M, OUT = TRANSPOSED ? M : B, IN = TRANSPOSED ? B : M;
            const ptrdiff_t thread = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x;
            const ptrdiff_t row    = thread / G;
            const int       lane   = int(thread % G);
            const bool      active = row < n;
            real_t          sum[OUT];
#pragma unroll
            for (int o = 0; o < OUT; ++o) sum[o] = 0;
            if (active) {
                const count_t end = rowptr[row + 1];
                for (count_t k = rowptr[row] + lane; k < end + (rest ? 1 : 0); k += G) {
                    const bool       last = k == end;
                    const int *const words =
                            last ? &rest[row * WORDS<ENTRIES>] : &codes[ptrdiff_t(TRANSPOSED ? entry[k] : k) * WORDS<ENTRIES>];
                    const real_t *const xk = &x[(last ? row : ptrdiff_t(col[k])) * IN];
                    real_t              in[IN], part[OUT];
#pragma unroll
                    for (int i = 0; i < IN; ++i) in[i] = xk[i];
#pragma unroll
                    for (int o = 0; o < OUT; ++o) part[o] = 0;
                    int exponent = 0;
#pragma unroll
                    for (int w = 0; w < WORDS<ENTRIES>; ++w) {
                        const int word = words[w];
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const int e = 2 * w + half, code = half ? word >> 16 : int(short(word));
                            if (e < ENTRIES) part[TRANSPOSED ? e % M : e / M] += real_t(code) * in[TRANSPOSED ? e / M : e % M];
                            if (e == ENTRIES) exponent = code;
                        }
                    }
                    const real_t factor = __int_as_float(exponent << 23);
#pragma unroll
                    for (int o = 0; o < OUT; ++o) sum[o] += part[o] * factor;
                }
            }
#pragma unroll
            for (int o = 0; o < OUT; ++o)
#pragma unroll
                for (int s = G / 2; s > 0; s /= 2) sum[o] += __shfl_down_sync(0xffffffffu, sum[o], s, G);
            if (active && lane == 0) {
#pragma unroll
                for (int o = 0; o < OUT; ++o) y[row * OUT + o] += sum[o];
            }
        }

        template <int B, int M, bool TRANSPOSED>
        std::shared_ptr<Operator<real_t>> make_product(const AMGCodes &A, const AMGTranspose &R) {
            const ptrdiff_t n      = TRANSPOSED ? A.block_cols : A.block_rows;
            const auto      rowptr = TRANSPOSED ? R.row_ptr : A.row_ptr;
            const auto      col    = TRANSPOSED ? R.row : A.col_idx;
            const auto      stream = (cudaStream_t)default_device_stream();
            // Threads per row: about two blocks for each.
            const double mean  = double(col->size()) / double(std::max(ptrdiff_t(1), n));
            int          group = 1;
            while (group < 32 && 2 * group < mean) group *= 2;
            return make_op<real_t>(
                    n * (TRANSPOSED ? M : B),
                    TRANSPOSED ? A.block_rows * B : A.block_cols * M,
                    [=, codes = A.codes, rest = A.rest, entry = R.entry](const real_t *const x, real_t *const y) {
                        if (n <= 0) return;
                        const auto run = [&](auto *const kernel) {
                            const int threads = 128;
                            kernel<<<(n * group + threads - 1) / threads, threads, 0, stream>>>(
                                    n,
                                    rowptr->data(),
                                    col->data(),
                                    TRANSPOSED ? entry->data() : nullptr,
                                    codes->data(),
                                    !TRANSPOSED && rest ? rest->data() : nullptr,
                                    x,
                                    y);
                            SFEM_CHECK_LAUNCH(stream);
                        };
                        switch (group) {
                            case 1:
                                return run(product_kernel<B, M, 1, TRANSPOSED>);
                            case 2:
                                return run(product_kernel<B, M, 2, TRANSPOSED>);
                            case 4:
                                return run(product_kernel<B, M, 4, TRANSPOSED>);
                            case 8:
                                return run(product_kernel<B, M, 8, TRANSPOSED>);
                            case 16:
                                return run(product_kernel<B, M, 16, TRANSPOSED>);
                            default:
                                return run(product_kernel<B, M, 32, TRANSPOSED>);
                        }
                    },
                    EXECUTION_SPACE_DEVICE);
        }

    }  // namespace

    AMGCodes d_encode(const AMGMatrix &A, const bool with_rest) {
        SFEM_TRACE_SCOPE("amg::d_encode");
        const int       rb = A.row_block_size(), cb = A.col_block_size(), entries = rb * cb, words = amg_code_words(entries);
        const ptrdiff_t n = ptrdiff_t(A.row_ptr->size()) - 1, blocks = A.col_idx->size();
        const auto      stream = (cudaStream_t)default_device_stream();
        AMGCodes        ret{rb,
                            cb,
                            n,
                            A.block_cols_,
                            A.row_ptr,
                            A.col_idx,
                            create_buffer<int>(blocks * words, EXECUTION_SPACE_DEVICE),
                            nullptr};
        SFEM_LAUNCH_ITEMS(encode_kernel, blocks, stream, blocks, entries, words, A.values->data(), ret.codes->data());
        if (with_rest) {
            ret.rest = create_buffer<int>(n * words, EXECUTION_SPACE_DEVICE);
            SFEM_LAUNCH_ITEMS(rest_kernel,
                              n,
                              stream,
                              n,
                              entries,
                              words,
                              A.row_ptr->data(),
                              A.col_idx->data(),
                              A.values->data(),
                              ret.codes->data(),
                              ret.rest->data());
        }
        return ret;
    }

    std::shared_ptr<Operator<real_t>> d_product_op(const AMGCodes &A) {
        switch (A.row_block * 10 + A.col_block) {
            case 22:
                return make_product<2, 2, false>(A, {});
            case 23:
                return make_product<2, 3, false>(A, {});
            case 33:
                return make_product<3, 3, false>(A, {});
            case 36:
                return make_product<3, 6, false>(A, {});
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
