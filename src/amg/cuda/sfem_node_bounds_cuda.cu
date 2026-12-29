#include "sfem_node_bounds_cuda.hpp"

#include <cstring>

#include "sfem_device_work.cuh"
#include "sfem_execution_context.hpp"

namespace sfem {

    namespace {

        // One thread per bounded node in each.

        __global__ void set_kernel(const ptrdiff_t     size,
                                   const idx_t *const  nodes,
                                   const real_t *const n0,
                                   const real_t *const n1,
                                   const real_t *const n2,
                                   const real_t *const gap,
                                   const mask_t *const mask,
                                   const real_t *const lift,
                                   real_t *const       normal,
                                   real_t *const       bound) {
            SFEM_THREAD_ITEM(k, size);
            constexpr int   BITS = 8 * sizeof(mask_t);
            const ptrdiff_t i    = nodes[k];
            real_t          n[3] = {n0[k], n1[k], n2[k]}, b = gap[k];
            bool            constrained[3];
            for (int d = 0; d < 3; ++d) constrained[d] = (mask[(3 * i + d) / BITS] >> ((3 * i + d) % BITS)) & 1;
            node_bounds::free_bound(constrained, &lift[3 * i], n, &b);
            for (int d = 0; d < 3; ++d) normal[3 * k + d] = n[d];
            bound[k] = b;
        }

        __global__ void clip_kernel(const ptrdiff_t     size,
                                    const idx_t *const  nodes,
                                    const real_t *const normal,
                                    const real_t *const bound,
                                    const mask_t *const blocked,
                                    const real_t *const x,
                                    real_t *const       d) {
            SFEM_THREAD_ITEM(k, size);
            const ptrdiff_t i = 3 * ptrdiff_t(nodes[k]);
            node_bounds::clip(&normal[3 * k], bound[k], blocked[k], &x[i], &d[i]);
        }

        // sums: the nodes held, those of them that were not and the other way round, and what of g takes some of them off.
        __global__ void hold_kernel(const ptrdiff_t     size,
                                    const idx_t *const  nodes,
                                    const real_t *const normal,
                                    const real_t *const bound,
                                    const mask_t *const blocked,
                                    const real_t *const x,
                                    const real_t *const g,
                                    real_t *const       held,
                                    real_t *const       free,
                                    double *const       sums) {
            SFEM_THREAD_ITEM(k, size);
            const ptrdiff_t     i   = 3 * ptrdiff_t(nodes[k]);
            const real_t *const n   = &normal[3 * k];
            const real_t        off = node_bounds::dot(n, &g[i]);
            const bool          now = blocked[k] || (off < 0 && node_bounds::at_bound(n, bound[k], &x[i]));
            if (now) atomicAdd(&sums[0], 1.);
            if (now != node_bounds::is_held(&held[3 * k])) atomicAdd(&sums[1], 1.);
            if (now && off > 0) atomicAdd(&sums[2], double(off) * off);
            for (int d = 0; d < 3; ++d) held[3 * k + d] = now ? n[d] : real_t(0);
            if (now) node_bounds::remove(n, &free[i]);
        }

        __global__ void block_kernel(const ptrdiff_t     size,
                                     const idx_t *const  nodes,
                                     const real_t *const normal,
                                     const real_t *const bound,
                                     const real_t *const held,
                                     const real_t *const x,
                                     const real_t *const d,
                                     const real_t        reach,
                                     mask_t *const       blocked) {
            SFEM_THREAD_ITEM(k, size);
            const ptrdiff_t i = 3 * ptrdiff_t(nodes[k]);
            if (node_bounds::is_blocked(&normal[3 * k], bound[k], &held[3 * k], &x[i], &d[i], reach)) blocked[k] = 1;
        }

        __global__ void block_held_kernel(const ptrdiff_t     size,
                                          const real_t *const normal,
                                          const real_t *const held,
                                          mask_t *const       blocked) {
            SFEM_THREAD_ITEM(k, size);
            blocked[k] = node_bounds::is_held(&held[3 * k]) && node_bounds::is_held(&normal[3 * k]);
        }

        __global__ void remove_held_kernel(const ptrdiff_t     size,
                                           const idx_t *const  nodes,
                                           const real_t *const held,
                                           real_t *const       r) {
            SFEM_THREAD_ITEM(k, size);
            if (node_bounds::is_held(&held[3 * k])) node_bounds::remove(&held[3 * k], &r[3 * ptrdiff_t(nodes[k])]);
        }

        // The least of positive numbers is that of their bits.
        __global__ void first_bound_kernel(const ptrdiff_t     size,
                                           const idx_t *const  nodes,
                                           const real_t *const normal,
                                           const real_t *const bound,
                                           const real_t *const held,
                                           const real_t *const x,
                                           const real_t *const d,
                                           double *const       least) {
            SFEM_THREAD_ITEM(k, size);
            const ptrdiff_t i    = 3 * ptrdiff_t(nodes[k]);
            const real_t    rate = node_bounds::dot(&normal[3 * k], &d[i]);
            if (!(rate > 0) || node_bounds::is_held(&held[3 * k])) return;
            const double t = fmax(0., double(bound[k] - node_bounds::dot(&normal[3 * k], &x[i])) / double(rate));
            atomicMin((unsigned long long *)least, (unsigned long long)__double_as_longlong(t));
        }

        __global__ void hold_normals_kernel(const ptrdiff_t     size,
                                            const idx_t *const  nodes,
                                            const real_t *const held,
                                            const float *const  free_blocks,
                                            float *const        blocks) {
            SFEM_THREAD_ITEM(k, size);
            const ptrdiff_t i = 9 * ptrdiff_t(nodes[k]);
            node_bounds::hold_block(&held[3 * k], &free_blocks[i], &blocks[i]);
        }

        cudaStream_t stream_now() { return (cudaStream_t)default_device_stream(); }

    }  // namespace

    void d_node_bounds_set(NodeBounds                &b,
                           const real_t *const *const normals,
                           const real_t *const        gap,
                           const mask_t *const        mask,
                           const real_t *const        lift) {
        SFEM_LAUNCH_ITEMS(set_kernel,
                          b.size(),
                          stream_now(),
                          b.size(),
                          b.held->nodes->data(),
                          normals[0],
                          normals[1],
                          normals[2],
                          gap,
                          mask,
                          lift,
                          b.normal->data(),
                          b.bound->data());
    }

    void d_node_bounds_clip(const NodeBounds &b, const real_t *const x, real_t *const d) {
        SFEM_LAUNCH_ITEMS(clip_kernel,
                          b.size(),
                          stream_now(),
                          b.size(),
                          b.held->nodes->data(),
                          b.normal->data(),
                          b.bound->data(),
                          b.blocked->data(),
                          x,
                          d);
    }

    NodeBounds::Held d_node_bounds_hold(NodeBounds &b, const real_t *const x, const real_t *const g, real_t *const free) {
        const auto stream = stream_now();
        const auto work   = DeviceWork::create(stream);
        const auto sums   = work->buffer<double>(3);
        double     ret[3] = {0, 0, 0};
        SFEM_CUDA_CHECK(cudaMemsetAsync(sums->data(), 0, sizeof(ret), stream));
        SFEM_LAUNCH_ITEMS(hold_kernel,
                          b.size(),
                          stream,
                          b.size(),
                          b.held->nodes->data(),
                          b.normal->data(),
                          b.bound->data(),
                          b.blocked->data(),
                          x,
                          g,
                          b.held->normal->data(),
                          free,
                          sums->data());
        SFEM_CUDA_CHECK(cudaMemcpyAsync(ret, sums->data(), sizeof(ret), cudaMemcpyDeviceToHost, stream));
        SFEM_CUDA_CHECK(cudaStreamSynchronize(stream));
        return {ptrdiff_t(ret[0]), ptrdiff_t(ret[1]), real_t(sqrt(ret[2]))};
    }

    void d_node_bounds_block(NodeBounds &b, const real_t *const x, const real_t *const d, const real_t reach) {
        SFEM_LAUNCH_ITEMS(block_kernel,
                          b.size(),
                          stream_now(),
                          b.size(),
                          b.held->nodes->data(),
                          b.normal->data(),
                          b.bound->data(),
                          b.held->normal->data(),
                          x,
                          d,
                          reach,
                          b.blocked->data());
    }

    void d_node_bounds_block_held(NodeBounds &b) {
        SFEM_LAUNCH_ITEMS(
                block_held_kernel, b.size(), stream_now(), b.size(), b.normal->data(), b.held->normal->data(), b.blocked->data());
    }

    void d_node_bounds_remove_held(const NodeBounds &b, real_t *const r) {
        SFEM_LAUNCH_ITEMS(remove_held_kernel, b.size(), stream_now(), b.size(), b.held->nodes->data(), b.held->normal->data(), r);
    }

    real_t d_node_bounds_first_bound(const NodeBounds &b, const real_t *const x, const real_t *const d) {
        const auto   stream = stream_now();
        const auto   work   = DeviceWork::create(stream);
        const auto   least  = work->buffer<double>(1);
        const double none   = std::numeric_limits<double>::infinity();
        double       ret    = none;
        SFEM_CUDA_CHECK(cudaMemcpyAsync(least->data(), &none, sizeof(none), cudaMemcpyHostToDevice, stream));
        SFEM_LAUNCH_ITEMS(first_bound_kernel,
                          b.size(),
                          stream,
                          b.size(),
                          b.held->nodes->data(),
                          b.normal->data(),
                          b.bound->data(),
                          b.held->normal->data(),
                          x,
                          d,
                          least->data());
        SFEM_CUDA_CHECK(cudaMemcpyAsync(&ret, least->data(), sizeof(ret), cudaMemcpyDeviceToHost, stream));
        SFEM_CUDA_CHECK(cudaStreamSynchronize(stream));
        return real_t(ret);
    }

    void d_hold_normals(const HeldNormals &held, const float *const free_blocks, float *const blocks) {
        const ptrdiff_t size = ptrdiff_t(held.nodes->size());
        SFEM_LAUNCH_ITEMS(
                hold_normals_kernel, size, stream_now(), size, held.nodes->data(), held.normal->data(), free_blocks, blocks);
    }

}  // namespace sfem
