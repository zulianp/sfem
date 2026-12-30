#include "sfem_ObstacleCycle_cuda.hpp"

#include "sfem_device_work.cuh"
#include "sfem_execution_context.hpp"
#include "sfem_reduction_scratch_cuda.hpp"

namespace sfem {

    namespace {

        // One thread per contact node, or per element, in each.

        __device__ bool bit(const mask_t *const mask, const ptrdiff_t i) {
            constexpr int BITS = 8 * sizeof(mask_t);
            return (mask[i / BITS] >> (i % BITS)) & 1;
        }

        __global__ void sample_kernel(const CycleContact  c,
                                      const real_t *const gap,
                                      const real_t *const n0,
                                      const real_t *const n1,
                                      const real_t *const n2,
                                      const mask_t *const mask,
                                      real_t *const       g) {
            SFEM_THREAD_ITEM(i, c.size);
            const ptrdiff_t at             = 3 * ptrdiff_t(c.node[i]);
            const real_t    normal[3]      = {n0[i], n1[i], n2[i]};
            const bool      constrained[3] = {bit(mask, at), bit(mask, at + 1), bit(mask, at + 2)};
            obstacle_cycle::sample(c, i, gap[i], normal, constrained, g);
        }

        __global__ void add_forces_kernel(const CycleContact c, const real_t scale, real_t *const g) {
            SFEM_THREAD_ITEM(i, c.size);
            obstacle_cycle::add_force(c, i, scale, g);
        }

        __global__ void balance_kernel(const CycleContact c, const bool none, real_t *const g) {
            SFEM_THREAD_ITEM(i, c.size);
            obstacle_cycle::balance(c, i, none, g);
        }

        __global__ void clip_kernel(const CycleContact c, real_t *const step) {
            SFEM_THREAD_ITEM(i, c.size);
            obstacle_cycle::clip(c, i, step);
        }

        __global__ void settle_kernel(const CycleContact c, const real_t *const g) {
            SFEM_THREAD_ITEM(i, c.size);
            obstacle_cycle::settle(c, i, g);
        }

        __global__ void hold_kernel(const CycleContact c, real_t *const held) {
            SFEM_THREAD_ITEM(i, c.size);
            obstacle_cycle::hold(c, i, held);
        }

        __global__ void springs_kernel(const CycleContact c, real_t *const blocks, real_t *const stiffness) {
            SFEM_THREAD_ITEM(i, c.size);
            obstacle_cycle::spring(c, i, blocks, stiffness);
        }

        __global__ void energy_kernel(const CycleContact c, double *const sum) {
            SFEM_THREAD_ITEM(i, c.size);
            const double e = obstacle_cycle::energy(c, i);
            if (e != 0) atomicAdd(sum, e);
        }

        __global__ void collapses_kernel(const CycleCorners         c,
                                         const geom_t *const *const points,
                                         const real_t *const        u,
                                         const real_t *const        v,
                                         int *const                 any) {
            SFEM_THREAD_ITEM(e, c.size);
            if (obstacle_cycle::collapses(c, e, points, u, v)) *any = 1;
        }

        // A type of its own has a scratch of its own: the reductions meanwhile leave it alone.
        struct Collapsed {
            int any;
        };

        cudaStream_t stream_now() { return (cudaStream_t)default_device_stream(); }

        // What `launch` adds to a number that starts at zero.
        template <typename T, typename Launch>
        T collect(const Launch &launch) {
            const auto stream  = stream_now();
            const auto scratch = reduction_scratch<T>(1);
            SFEM_CUDA_CHECK(cudaMemsetAsync(scratch.device, 0, sizeof(T), stream));
            launch(scratch.device);
            SFEM_CUDA_CHECK(cudaMemcpyAsync(scratch.host, scratch.device, sizeof(T), cudaMemcpyDeviceToHost, stream));
            SFEM_CUDA_CHECK(cudaStreamSynchronize(stream));
            return *scratch.host;
        }

    }  // namespace

    void d_cycle_sample(const CycleContact        &c,
                        const real_t *const        gap,
                        const real_t *const *const normals,
                        const mask_t *const        constrained,
                        real_t *const              g) {
        SFEM_LAUNCH_ITEMS(sample_kernel, c.size, stream_now(), c, gap, normals[0], normals[1], normals[2], constrained, g);
    }

    void d_cycle_add_forces(const CycleContact &c, const real_t scale, real_t *const g) {
        SFEM_LAUNCH_ITEMS(add_forces_kernel, c.size, stream_now(), c, scale, g);
    }

    void d_cycle_balance(const CycleContact &c, const bool none, real_t *const g) {
        SFEM_LAUNCH_ITEMS(balance_kernel, c.size, stream_now(), c, none, g);
    }

    void d_cycle_clip(const CycleContact &c, real_t *const step) {
        SFEM_LAUNCH_ITEMS(clip_kernel, c.size, stream_now(), c, step);
    }

    void d_cycle_settle(const CycleContact &c, const real_t *const g) {
        SFEM_LAUNCH_ITEMS(settle_kernel, c.size, stream_now(), c, g);
    }

    void d_cycle_hold(const CycleContact &c, real_t *const held) {
        SFEM_LAUNCH_ITEMS(hold_kernel, c.size, stream_now(), c, held);
    }

    void d_cycle_springs(const CycleContact &c, real_t *const blocks, real_t *const stiffness) {
        SFEM_LAUNCH_ITEMS(springs_kernel, c.size, stream_now(), c, blocks, stiffness);
    }

    double d_cycle_energy(const CycleContact &c) {
        return collect<double>([&](double *const sum) { SFEM_LAUNCH_ITEMS(energy_kernel, c.size, stream_now(), c, sum); });
    }

    void d_cycle_ask_collapses(const CycleCorners *const  corners,
                               const int                  count,
                               const geom_t *const *const points,
                               const real_t *const        u,
                               const real_t *const        v) {
        const auto stream = stream_now();
        const auto answer = reduction_scratch<Collapsed>(1);
        SFEM_CUDA_CHECK(cudaMemsetAsync(answer.device, 0, sizeof(Collapsed), stream));
        for (int b = 0; b < count; ++b) {
            SFEM_LAUNCH_ITEMS(collapses_kernel, corners[b].size, stream, corners[b], points, u, v, &answer.device->any);
        }
        SFEM_CUDA_CHECK(cudaMemcpyAsync(answer.host, answer.device, sizeof(Collapsed), cudaMemcpyDeviceToHost, stream));
    }

    bool d_cycle_collapsed(const bool wait) {
        if (wait) SFEM_CUDA_CHECK(cudaStreamSynchronize(stream_now()));
        return reduction_scratch<Collapsed>(1).host->any != 0;
    }

}  // namespace sfem
