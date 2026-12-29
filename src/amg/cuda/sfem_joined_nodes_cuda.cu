#include "sfem_joined_nodes_cuda.hpp"

#include <algorithm>

#include "sfem_affine_aggregation.hpp"
#include "sfem_device_work.cuh"
#include "sfem_execution_context.hpp"
#include "sfem_reduction_scratch_cuda.hpp"

namespace sfem {

    namespace {

        // The strong pairs of each row, a thread for it: their number, and as many as there is room for. Single precision
        // sorts out the rest: all but a few of a matrix.
        template <int B>
        __global__ void strong_pairs_kernel(const ptrdiff_t      n,
                                            const count_t *const rowptr,
                                            const idx_t *const   colidx,
                                            const float *const   values,
                                            const float *const   inverse,
                                            int *const           count,
                                            const int            room,
                                            StrongPair *const    pairs) {
            SFEM_THREAD_ITEM(i, n);
            constexpr double STRONG2 = JoinedNodes::STRONG * JoinedNodes::STRONG;
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                const ptrdiff_t j = colidx[k];
                if (j <= i || j >= n) continue;
                const float *const own = &inverse[i * B * B], *const a = &values[ptrdiff_t(k) * B * B],
                                   *const other = &inverse[j * B * B];
                if (!(joined_coupling2<float>(B, own, a, other) > float(0.99 * STRONG2))) continue;
                const double c = joined_coupling2(B, own, a, other);
                if (!(c > STRONG2)) continue;
                const int at = atomicAdd(count, 1);
                if (at < room) pairs[at] = {idx_t(i), idx_t(j), c};
            }
        }

        __global__ void joined_inverse_kernel(const ptrdiff_t      groups,
                                              const int            b,
                                              const idx_t *const   nodes,
                                              const count_t *const rowptr,
                                              const idx_t *const   colidx,
                                              const float *const   values,
                                              float *const         inverse) {
            SFEM_THREAD_ITEM(g, groups);
            constexpr int MOST = JoinedNodes::MOST;
            joined_inverse(b, &nodes[g * MOST], rowptr, colidx, values, &inverse[g * MOST * MOST * b * b]);
        }

        __global__ void joined_beside_kernel(const ptrdiff_t     groups,
                                             const int           b,
                                             const idx_t *const  nodes,
                                             const float *const  inverse,
                                             const idx_t *const  of_node,
                                             const real_t *const normal,
                                             const float *const  inverse_diagonal,
                                             float *const        beside) {
            SFEM_THREAD_ITEM(g, groups);
            constexpr int   MOST = JoinedNodes::MOST;
            const ptrdiff_t at   = g * MOST * MOST * b * b;
            joined_beside(b, &nodes[g * MOST], &inverse[at], of_node, normal, inverse_diagonal, &beside[at]);
        }

        __global__ void add_joined_kernel(const ptrdiff_t     size,
                                          const int           b,
                                          const idx_t *const  nodes,
                                          const idx_t *const  place,
                                          const float *const  beside,
                                          const real_t *const x,
                                          real_t *const       y) {
            SFEM_THREAD_ITEM(k, size);
            add_joined_node(b, nodes, place[k], beside, x, y);
        }

        cudaStream_t stream_now() { return (cudaStream_t)default_device_stream(); }

    }  // namespace

    std::vector<StrongPair> d_strong_pairs(const AMGMatrix &A, const float *const inverse_diagonal) {
        const ptrdiff_t n      = ptrdiff_t(A.row_ptr->size()) - 1;
        const auto      stream = stream_now();
        const auto      count  = reduction_scratch<int>(1);
        const auto      work   = DeviceWork::create(stream);
        const auto      kernel = A.block_size() == 3   ? strong_pairs_kernel<3>
                                 : A.block_size() == 2 ? strong_pairs_kernel<2>
                                                       : strong_pairs_kernel<1>;
        // LDP25F has one for 100 nodes. Where there are more, once more with room for all.
        for (int room = int(std::max(ptrdiff_t(64), n / 32));;) {
            const auto  found = work->buffer<double>(ptrdiff_t(room) * (sizeof(StrongPair) / sizeof(double)));
            auto *const pairs = reinterpret_cast<StrongPair *>(found->data());
            SFEM_CUDA_CHECK(cudaMemsetAsync(count.device, 0, sizeof(int), stream));
            SFEM_LAUNCH_ITEMS(kernel,
                              n,
                              stream,
                              n,
                              A.row_ptr->data(),
                              A.col_idx->data(),
                              A.values->data(),
                              inverse_diagonal,
                              count.device,
                              room,
                              pairs);
            SFEM_CUDA_CHECK(cudaMemcpyAsync(count.host, count.device, sizeof(int), cudaMemcpyDeviceToHost, stream));
            SFEM_CUDA_CHECK(cudaStreamSynchronize(stream));
            const int all = *count.host;
            if (all > room) {
                room = all;
                continue;
            }
            std::vector<StrongPair> ret(all);
            if (all > 0) {
                SFEM_CUDA_CHECK(cudaMemcpyAsync(ret.data(), pairs, all * sizeof(StrongPair), cudaMemcpyDeviceToHost, stream));
                SFEM_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            return ret;
        }
    }

    void d_joined_inverses(const AMGMatrix &A, JoinedNodes &joined) {
        SFEM_LAUNCH_ITEMS(joined_inverse_kernel,
                          joined.groups(),
                          stream_now(),
                          joined.groups(),
                          joined.block,
                          joined.nodes->data(),
                          A.row_ptr->data(),
                          A.col_idx->data(),
                          A.values->data(),
                          joined.inverse->data());
    }

    void d_hold_joined(JoinedNodes &joined, const HeldNormals *const normals, const float *const inverse_diagonal) {
        SFEM_LAUNCH_ITEMS(joined_beside_kernel,
                          joined.groups(),
                          stream_now(),
                          joined.groups(),
                          joined.block,
                          joined.nodes->data(),
                          joined.inverse->data(),
                          normals ? normals->of_node->data() : nullptr,
                          normals ? normals->normal->data() : nullptr,
                          inverse_diagonal,
                          joined.beside->data());
    }

    void d_add_joined(const JoinedNodes &joined, const real_t *const x, real_t *const y, void *const stream) {
        const ptrdiff_t size = ptrdiff_t(joined.place->size());
        SFEM_LAUNCH_ITEMS(add_joined_kernel,
                          size,
                          (cudaStream_t)stream,
                          size,
                          joined.block,
                          joined.nodes->data(),
                          joined.place->data(),
                          joined.beside->data(),
                          x,
                          y);
    }

}  // namespace sfem
