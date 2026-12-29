#include "sfem_corner_transfer_cuda.hpp"

#include "sfem_amg_cuda.hpp"
#include "sfem_device_work.cuh"
#include "sfem_execution_context.hpp"

namespace sfem {

    namespace {

        // One thread per node, and per corner.
        __global__ void prolongate_kernel(const ptrdiff_t     n,
                                          const int           bs,
                                          const CornerView    t,
                                          const real_t *const x,
                                          real_t *const       y) {
            SFEM_THREAD_ITEM(i, n);
            t.prolongate(i, bs, x, y);
        }

        __global__ void restrict_kernel(const ptrdiff_t     nc,
                                        const int           bs,
                                        const CornerView    t,
                                        const real_t *const x,
                                        real_t *const       y) {
            SFEM_THREAD_ITEM(c, nc);
            t.restrict_to(c, bs, x, y);
        }

        __global__ void corner_normals_kernel(const ptrdiff_t    size,
                                              const CornerView   t,
                                              const idx_t *const corners,
                                              real_t *const      normal) {
            SFEM_THREAD_ITEM(k, size);
            real_t n[3];
            t.corner_normal(corners[k], n);
            for (int d = 0; d < 3; ++d) normal[3 * k + d] = n[d];
        }

        // Component d of the rows of block row c, one thread each, summed in place: sums is as the values, in
        // double.
        template <int B>
        __global__ void corner_galerkin_kernel(const ptrdiff_t      nc,
                                               const CornerView     t,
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
            const bool out = t.get(t.held_corners, dof);
            for (count_t s = t.nodes_begin[c]; s < t.nodes_begin[c + 1] && !out; ++s) {
                const ptrdiff_t i    = t.nodes[s];
                const double    mean = 1 / double(t.corners_begin[i + 1] - t.corners_begin[i]);
                if (t.get(t.held, i * B + d)) continue;  // its row is that of the identity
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
                    const float     sum = t.get(t.held_corners, ptrdiff_t(colidx[k]) * B + e) ? 0.f : float(sums[at]);
                    values[at]          = sum == 0 && colidx[k] == c && d == e ? 1.f : sum;
                }
            }
        }

        template <class Kernel>
        std::shared_ptr<Operator<real_t>> transfer_op(const ptrdiff_t                        rows,
                                                      const ptrdiff_t                        cols,
                                                      const std::shared_ptr<CornerTransfer> &transfer,
                                                      const std::shared_ptr<HeldNormals>    &normals,
                                                      Kernel *const                          kernel) {
            void *const stream = default_device_stream();
            const int   bs     = transfer->block_size;
            return make_op<real_t>(
                    rows * bs,
                    cols * bs,
                    [=](const real_t *const x, real_t *const y) {
                        SFEM_LAUNCH_ITEMS(
                                kernel, rows, (cudaStream_t)stream, rows, bs, CornerView(*transfer, normals.get()), x, y);
                    },
                    EXECUTION_SPACE_DEVICE);
        }

    }  // namespace

    std::shared_ptr<Operator<real_t>> d_prolongation_op(const std::shared_ptr<CornerTransfer> &t,
                                                        const std::shared_ptr<HeldNormals>    &normals) {
        return transfer_op(t->owned_nodes, t->local_corners, t, normals, prolongate_kernel);
    }

    std::shared_ptr<Operator<real_t>> d_restriction_op(const std::shared_ptr<CornerTransfer> &t,
                                                       const std::shared_ptr<HeldNormals>    &normals) {
        return transfer_op(t->n_corners(), t->n_nodes(), t, normals, restrict_kernel);
    }

    void d_update_corner_normals(const CornerTransfer &transfer, const HeldNormals &normals, HeldNormals &corners) {
        const ptrdiff_t size = ptrdiff_t(corners.nodes->size());
        SFEM_LAUNCH_ITEMS(corner_normals_kernel,
                          size,
                          (cudaStream_t)default_device_stream(),
                          size,
                          CornerView(transfer, &normals),
                          corners.nodes->data(),
                          corners.normal->data());
    }

    std::shared_ptr<AMGMatrix> d_galerkin(const CornerTransfer &transfer, const AMGMatrix &A) {
        SFEM_TRACE_SCOPE("amg::d_corner_galerkin");
        const auto         work = DeviceWork::create(default_device_stream());
        const cudaStream_t s    = work->stream();
        const ptrdiff_t    nc      = transfer.n_corners();
        const int          bs      = transfer.block_size;
        const ptrdiff_t    entries = ptrdiff_t(transfer.col_idx->size()) * bs * bs;
        const auto         values  = smesh::create_device_buffer<float>(entries);
        const auto         sums    = work->buffer<double>(entries);
        const auto         launch  = [&](auto *const kernel) {
            SFEM_LAUNCH_ITEMS(kernel,
                              nc * bs,
                              s,
                              nc,
                              CornerView(transfer),
                              A.row_ptr->data(),
                              A.col_idx->data(),
                              A.values->data(),
                              transfer.row_ptr->data(),
                              transfer.col_idx->data(),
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
        return d_amg_matrix(nc, transfer.local_corners, bs, bs, transfer.row_ptr, transfer.col_idx, values);
    }

}  // namespace sfem
