#include "sfem_amg_cuda.hpp"

#include "sfem_BSR_cuda.hpp"
#include "sfem_cuda_base.hpp"
#include "sfem_device_work.cuh"
#include "sfem_element_level.hpp"
#include "sfem_execution_context.hpp"

#include "mask_cuda.cuh"

namespace sfem {

    namespace {

        // One thread per scalar row.
        template <int N>
        __global__ void block_diagonal_kernel(const ptrdiff_t                  rows,
                                              const float *const SFEM_RESTRICT  D,
                                              const real_t *const SFEM_RESTRICT x,
                                              real_t *const SFEM_RESTRICT       y) {
            const ptrdiff_t i = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= rows) return;
            const ptrdiff_t first = i - i % N;
            real_t          sum   = 0;
#pragma unroll
            for (int c = 0; c < N; ++c) sum += (real_t)D[i * N + c] * x[first + c];
            y[i] += sum;
        }

        // G threads per coarse node.
        template <int G>
        __global__ void transposed_kernel(const ptrdiff_t      nc,
                                          const count_t *const rowptr,
                                          const idx_t *const   row,
                                          const count_t *const entry,
                                          const float *const   values,
                                          const real_t *const  x,
                                          real_t *const        y) {
            const ptrdiff_t t      = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x;
            const ptrdiff_t c      = t / G;
            const int       lane   = int(t % G);
            const bool      active = c < nc;
            real_t          sum    = 0;
            if (active) {
                for (count_t k = rowptr[c] + lane; k < rowptr[c + 1]; k += G) sum += real_t(values[entry[k]]) * x[row[k]];
            }
#pragma unroll
            for (int o = G / 2; o > 0; o /= 2) sum += __shfl_down_sync(0xffffffffu, sum, o, G);
            if (active && lane == 0) y[c] += sum;
        }

        __global__ void add_node_blocks_kernel(const ptrdiff_t      n,
                                               const count_t *const rowptr,
                                               const idx_t *const   colidx,
                                               const real_t *const  blocks,
                                               float *const         values) {
            const ptrdiff_t i = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                if (colidx[k] == i) add_node_block(&blocks[6 * i], &values[ptrdiff_t(k) * 9]);
            }
        }

        __global__ void constrain_kernel(const ptrdiff_t      n,
                                         const int            bs,
                                         const count_t *const rowptr,
                                         const idx_t *const   colidx,
                                         const mask_t *const  constrained,
                                         float *const         values) {
            const ptrdiff_t i = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                const ptrdiff_t j = colidx[k];
                for (int d = 0; d < bs; ++d) {
                    for (int e = 0; e < bs; ++e) {
                        if (!cu_mask_get(j * bs + e, constrained) && !cu_mask_get(i * bs + d, constrained)) continue;
                        values[(ptrdiff_t(k) * bs + d) * bs + e] = i == j && d == e;
                    }
                }
            }
        }

    }  // namespace

    std::shared_ptr<AMGMatrix> d_amg_matrix(const ptrdiff_t              block_rows,
                                            const ptrdiff_t              block_cols,
                                            const int                    row_block,
                                            const int                    col_block,
                                            const SharedBuffer<count_t> &rowptr,
                                            const SharedBuffer<idx_t>   &colidx,
                                            const SharedBuffer<float>   &values) {
        auto ret                        = std::make_shared<AMGMatrix>();
        ret->row_ptr                    = rowptr;
        ret->col_idx                    = colidx;
        ret->values                     = values;
        ret->block_cols_                = block_cols;
        ret->row_block_size_            = row_block;
        ret->col_block_size_            = col_block;
        ret->uniform_pre_output_scaling = 1;
        ret->context_                   = smesh::EXECUTION_SPACE_DEVICE;
        // Threads per block row: about two blocks for each.
        const double mean  = double(colidx->size()) / double(block_rows);
        int          group = 1;
        while (group < 32 && 2 * group < mean) group *= 2;
        void *const stream = default_device_stream();
        ret->apply_        = [=](const real_t *const x, real_t *const y) {
            if (d_bsr_spmv_rectangular<count_t, idx_t, float, real_t>(
                        block_rows, row_block, col_block, rowptr->data(), colidx->data(), values->data(), real_t(1), x, y, group, stream) !=
                SFEM_SUCCESS) {
                SFEM_ERROR("AMG: no device product for blocks of %d x %d\n", row_block, col_block);
            }
        };
        return ret;
    }

    std::shared_ptr<Operator<real_t>> d_transposed_op(const std::shared_ptr<AMGMatrix> &P, const AMGTranspose &R) {
        const ptrdiff_t nc     = R.rows();
        const auto      stream = (cudaStream_t)default_device_stream();
        const bool      wide   = R.row->size() > 32 * size_t(nc);
        return make_op<real_t>(
                nc,
                P->rows(),
                [=](const real_t *const x, real_t *const y) {
                    const auto run = [&](auto *const kernel, const int group) {
                        const int threads = 128;
                        kernel<<<(nc * group + threads - 1) / threads, threads, 0, stream>>>(
                                nc, R.row_ptr->data(), R.row->data(), R.entry->data(), P->values->data(), x, y);
                        SFEM_CHECK_LAUNCH(stream);
                    };
                    if (nc > 0) wide ? run(transposed_kernel<32>, 32) : run(transposed_kernel<8>, 8);
                },
                EXECUTION_SPACE_DEVICE);
    }

    void d_constrain(AMGMatrix &A, const mask_t *const constrained, void *const stream) {
        const ptrdiff_t n = ptrdiff_t(A.row_ptr->size()) - 1;
        if (n <= 0) return;
        const int threads = 256;
        constrain_kernel<<<(n + threads - 1) / threads, threads, 0, (cudaStream_t)stream>>>(
                n, A.block_size(), A.row_ptr->data(), A.col_idx->data(), constrained, A.values->data());
        SFEM_CHECK_LAUNCH(stream);
    }

    void d_add_node_blocks(const ptrdiff_t      n,
                           const count_t *const rowptr,
                           const idx_t *const   colidx,
                           const real_t *const  blocks,
                           float *const         values,
                           void *const          stream) {
        if (n <= 0) return;
        const int threads = 256;
        add_node_blocks_kernel<<<(n + threads - 1) / threads, threads, 0, (cudaStream_t)stream>>>(
                n, rowptr, colidx, blocks, values);
        SFEM_CHECK_LAUNCH(stream);
    }

    int d_block_diagonal_apply(const ptrdiff_t                  n_blocks,
                               const int                        block_size,
                               const float *const SFEM_RESTRICT  D,
                               const real_t *const SFEM_RESTRICT x,
                               real_t *const SFEM_RESTRICT       y,
                               void *const                      stream) {
        const ptrdiff_t rows = n_blocks * block_size;
        if (rows <= 0) return SFEM_SUCCESS;
        const int       threads = 128;
        const ptrdiff_t blocks  = (rows + threads - 1) / threads;
        const auto      s       = (cudaStream_t)stream;
        switch (block_size) {
            case 1: block_diagonal_kernel<1><<<blocks, threads, 0, s>>>(rows, D, x, y); break;
            case 2: block_diagonal_kernel<2><<<blocks, threads, 0, s>>>(rows, D, x, y); break;
            case 3: block_diagonal_kernel<3><<<blocks, threads, 0, s>>>(rows, D, x, y); break;
            case 4:
                block_diagonal_kernel<4><<<blocks, threads, 0, s>>>(rows, D, x, y);
                break;
            case 6: block_diagonal_kernel<6><<<blocks, threads, 0, s>>>(rows, D, x, y); break;
            case 12:
                block_diagonal_kernel<12><<<blocks, threads, 0, s>>>(rows, D, x, y);
                break;
            default: return SFEM_FAILURE;
        }
        SFEM_CHECK_LAUNCH(stream);
        return SFEM_SUCCESS;
    }

    std::shared_ptr<void> d_shared_work() { return DeviceWork::share(default_device_stream()); }
    std::shared_ptr<void> d_held_work() { return DeviceWork::hold(default_device_stream()); }

    template <typename T>
    SharedBuffer<T> d_level_buffer(const ptrdiff_t n) {
        return d_result<T>(n);
    }

    template SharedBuffer<float>  d_level_buffer<float>(const ptrdiff_t);
    template SharedBuffer<double> d_level_buffer<double>(const ptrdiff_t);

    std::shared_ptr<BLAS<real_t>> d_level_blas() {
        const auto ret = GPUBLAS<real_t>::create();
        if (const auto held = DeviceWork::held(default_device_stream())) {
            ret->set_memory([held](const std::size_t bytes) { return held->allocate(bytes); },
                            [held](void *const p) { held->free(p); });
        }
        return ret;
    }

}  // namespace sfem
