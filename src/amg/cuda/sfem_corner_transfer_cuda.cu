#include "sfem_corner_transfer_cuda.hpp"

#include "sfem_amg_cuda.hpp"
#include "sfem_execution_context.hpp"
#include "sfem_sparse_pattern_cuda.cuh"

#include "mask_cuda.cuh"

namespace sfem {

    namespace {

        // The arrays of a CornerTransfer.
        struct Transfer {
            const count_t *corners_begin;
            const idx_t   *corners;
            const count_t *nodes_begin;
            const idx_t   *nodes;
            const mask_t  *held, *held_corners;

            explicit Transfer(const CornerTransfer &t)
                : corners_begin(t.corners_begin->data()),
                  corners(t.corners->data()),
                  nodes_begin(t.nodes_begin->data()),
                  nodes(t.nodes->data()),
                  held(t.held->data()),
                  held_corners(t.held_corners->data()) {}
        };

        // One thread per dof.
        __global__ void prolongate_kernel(const ptrdiff_t     n,
                                          const int           bs,
                                          const Transfer      t,
                                          const real_t *const x,
                                          real_t *const       y) {
            SFEM_THREAD_ITEM(dof, n * bs);
            if (cu_mask_get(dof, t.held)) return;
            const ptrdiff_t i   = dof / bs;
            const count_t   end = t.corners_begin[i + 1], begin = t.corners_begin[i];
            real_t          sum = 0;
            for (count_t k = begin; k < end; ++k) sum += x[ptrdiff_t(t.corners[k]) * bs + dof % bs];
            if (end > begin) y[dof] += sum / real_t(end - begin);
        }

        __global__ void restrict_kernel(const ptrdiff_t     nc,
                                        const int           bs,
                                        const Transfer      t,
                                        const real_t *const x,
                                        real_t *const       y) {
            SFEM_THREAD_ITEM(dof, nc * bs);
            if (cu_mask_get(dof, t.held_corners)) return;
            const ptrdiff_t c   = dof / bs;
            real_t          sum = 0;
            for (count_t k = t.nodes_begin[c]; k < t.nodes_begin[c + 1]; ++k) {
                const ptrdiff_t i  = t.nodes[k];
                const ptrdiff_t at = i * bs + dof % bs;
                if (!cu_mask_get(at, t.held)) sum += x[at] / real_t(t.corners_begin[i + 1] - t.corners_begin[i]);
            }
            y[dof] += sum;
        }

        // Component d of the rows of block row c, one thread each, summed in place: sums is as the values, in
        // double.
        template <int B>
        __global__ void corner_galerkin_kernel(const ptrdiff_t      nc,
                                               const Transfer       t,
                                               const count_t *const a_rowptr,
                                               const idx_t *const   a_colidx,
                                               const float *const   a_values,
                                               const count_t *const rowptr,
                                               const idx_t *const   colidx,
                                               double *const        sums,
                                               float *const         values) {
            SFEM_THREAD_ITEM(dof, nc * B);
            const ptrdiff_t c     = dof / B;
            const int       d     = int(dof % B);
            const count_t   first = rowptr[c], last = rowptr[c + 1];
            for (count_t k = first; k < last; ++k) {
#pragma unroll
                for (int e = 0; e < B; ++e) sums[(ptrdiff_t(k) * B + d) * B + e] = 0;
            }
            const bool out = cu_mask_get(dof, t.held_corners);
            for (count_t s = t.nodes_begin[c]; s < t.nodes_begin[c + 1] && !out; ++s) {
                const ptrdiff_t i    = t.nodes[s];
                const double    mean = 1 / double(t.corners_begin[i + 1] - t.corners_begin[i]);
                if (cu_mask_get(i * B + d, t.held)) continue;  // its row is that of the identity
                for (count_t k = a_rowptr[i]; k < a_rowptr[i + 1]; ++k) {
                    const ptrdiff_t j     = a_colidx[k];
                    const count_t   begin = t.corners_begin[j], end = t.corners_begin[j + 1];
                    const double    w = mean / double(end - begin);
                    double          a[B];
#pragma unroll
                    for (int e = 0; e < B; ++e) a[e] = w * a_values[(ptrdiff_t(k) * B + d) * B + e];
                    count_t at = first;  // the corners ascend, as the columns do
                    for (count_t p = begin; p < end; ++p) {
                        const idx_t to = t.corners[p];
                        count_t     hi = last;
                        while (at < hi) {
                            const count_t mid = at + (hi - at) / 2;
                            if (colidx[mid] < to) {
                                at = mid + 1;
                            } else {
                                hi = mid;
                            }
                        }
#pragma unroll
                        for (int e = 0; e < B; ++e) sums[(ptrdiff_t(at) * B + d) * B + e] += a[e];
                    }
                }
            }
            for (count_t k = first; k < last; ++k) {
                for (int e = 0; e < B; ++e) {
                    const ptrdiff_t at  = (ptrdiff_t(k) * B + d) * B + e;
                    const float     sum = cu_mask_get(ptrdiff_t(colidx[k]) * B + e, t.held_corners) ? 0.f : float(sums[at]);
                    values[at]          = sum == 0 && colidx[k] == c && d == e ? 1.f : sum;
                }
            }
        }

        template <class Kernel>
        std::shared_ptr<Operator<real_t>> transfer_op(const ptrdiff_t                        rows,
                                                      const ptrdiff_t                        cols,
                                                      const std::shared_ptr<CornerTransfer> &transfer,
                                                      const ptrdiff_t                        blocks,
                                                      Kernel *const                          kernel) {
            void *const stream = default_device_stream();
            return make_op<real_t>(
                    rows,
                    cols,
                    [=](const real_t *const x, real_t *const y) {
                        SFEM_LAUNCH_ITEMS(
                                kernel, rows, (cudaStream_t)stream, blocks, transfer->block_size, Transfer(*transfer), x, y);
                    },
                    EXECUTION_SPACE_DEVICE);
        }

    }  // namespace

    std::shared_ptr<Operator<real_t>> d_prolongation_op(const std::shared_ptr<CornerTransfer> &t) {
        return transfer_op(
                t->owned_nodes * t->block_size, t->local_corners * t->block_size, t, t->owned_nodes, prolongate_kernel);
    }

    std::shared_ptr<Operator<real_t>> d_restriction_op(const std::shared_ptr<CornerTransfer> &t) {
        return transfer_op(t->n_corners() * t->block_size, t->n_nodes() * t->block_size, t, t->n_corners(), restrict_kernel);
    }

    std::shared_ptr<AMGMatrix> d_galerkin(const CornerTransfer &transfer, const AMGMatrix &A) {
        SFEM_TRACE_SCOPE("amg::d_corner_galerkin");
        const auto         work = DeviceWork::create(default_device_stream());
        const cudaStream_t s    = work->stream();
        const ptrdiff_t    n = transfer.n_nodes(), nc = transfer.n_corners();
        const int          bs = transfer.block_size;
        // Two corners are coupled where nodes averaged from them are: the pattern of P^T (A P).
        const DevicePattern   R{transfer.nodes_begin->data(), transfer.nodes->data()};
        const DevicePattern   P{transfer.corners_begin->data(), transfer.corners->data()};
        SharedBuffer<count_t> rows, rowptr;
        SharedBuffer<idx_t>   cols, colidx;
        if (!d_product_pattern(work, n, {A.row_ptr->data(), A.col_idx->data()}, P, Keep::WORK, rows, cols) ||
            !d_product_pattern(work, nc, R, {rows->data(), cols->data()}, Keep::RESULT, rowptr, colidx)) {
            return nullptr;
        }
        const ptrdiff_t entries = ptrdiff_t(colidx->size()) * bs * bs;
        const auto      values  = smesh::create_device_buffer<float>(entries);
        const auto      sums    = work->buffer<double>(entries);
        const auto      launch  = [&](auto *const kernel) {
            SFEM_LAUNCH_ITEMS(kernel,
                              nc * bs,
                              s,
                              nc,
                              Transfer(transfer),
                              A.row_ptr->data(),
                              A.col_idx->data(),
                              A.values->data(),
                              rowptr->data(),
                              colidx->data(),
                              sums->data(),
                              values->data());
        };
        switch (bs) {
            case 1:
                launch(corner_galerkin_kernel<1>);
                break;
            case 2:
                launch(corner_galerkin_kernel<2>);
                break;
            default:
                launch(corner_galerkin_kernel<3>);
                break;
        }
        return d_amg_matrix(nc, transfer.local_corners, bs, bs, rowptr, colidx, values);
    }

}  // namespace sfem
