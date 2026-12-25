#ifndef SFEM_CUDA_REDUCTION_SCRATCH_HPP
#define SFEM_CUDA_REDUCTION_SCRATCH_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>

#include "sfem_cuda_base.hpp"
#include "sfem_device_thread_scratch.hpp"

namespace sfem {

    /// The blocks of a reduction over n entries. Each block adds its sum to the one word, and the
    /// blocks' atomics on one address serialise: a few blocks per compute unit (SM), the kernel's loop
    /// striding over the rest (SFEM_DOT_BLOCKS_PER_UNIT, 0 for no cap). MI300A, the coarse level's
    /// 307 k dofs: 12.2 us against 42.5; GH200, MaMAL 136 M's fine-level dots: 344 us against 1121.
    inline std::ptrdiff_t reduction_blocks(const std::ptrdiff_t n, const int block_size) {
        static const std::ptrdiff_t max_blocks = [] {
            int SFEM_DOT_BLOCKS_PER_UNIT = 4;
            SFEM_READ_ENV(SFEM_DOT_BLOCKS_PER_UNIT, atoi);
            if (SFEM_DOT_BLOCKS_PER_UNIT <= 0) return PTRDIFF_MAX;
            int device = 0, units = 0;
            cudaGetDevice(&device);
            cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, device);
            return std::ptrdiff_t(SFEM_DOT_BLOCKS_PER_UNIT) * std::max(1, units);
        }();
        return std::min(max_blocks, std::max(std::ptrdiff_t(1), (n + block_size - 1) / block_size));
    }

    /// Where a device reduction leaves its partial results and reads them back: a device array and
    /// a pinned host array of T.
    template <typename T>
    struct ReductionScratch {
        T* device;
        T* host;
    };

    /// The calling thread's reduction scratch, at least `n` entries (and at least 1024, the most
    /// block partials a reduction here produces), allocated at the first reduction that needs it
    /// and reused by every later one, so a reduction allocates nothing in steady state (each
    /// allocation also synchronises the device). A reduction completes before it returns, so one
    /// scratch per thread serves them all. Kept for the life of the process: freeing at thread exit
    /// can follow the driver's own shutdown.
    /// The slot owns its arrays (device_thread_scratch): freed when its thread ends, at exit for a
    /// thread still running then, and under chipStar by the smesh context's destructor.
    template <typename T>
    struct ReductionScratchSlot {
        T*             device{nullptr};
        T*             host{nullptr};
        std::ptrdiff_t size{0};

        ReductionScratchSlot() = default;
        ReductionScratchSlot(const ReductionScratchSlot&)            = delete;
        ReductionScratchSlot& operator=(const ReductionScratchSlot&) = delete;
        ReductionScratchSlot& operator=(ReductionScratchSlot&& other) noexcept {
            if (this != &other) {
                release();
                std::swap(device, other.device);
                std::swap(host, other.host);
                std::swap(size, other.size);
            }
            return *this;
        }
        ~ReductionScratchSlot() { release(); }

        void release() {
            if (device) cudaFree(device);
            if (host) cudaFreeHost(host);
            device = nullptr;
            host   = nullptr;
            size   = 0;
        }
    };

    template <typename T>
    inline ReductionScratch<T> reduction_scratch(const std::ptrdiff_t n) {
        ReductionScratchSlot<T>& slot = device_thread_scratch<ReductionScratchSlot<T>>();
        if (slot.size < n) {
            if (slot.device) {
                SFEM_CUDA_CHECK(cudaFree(slot.device));
                SFEM_CUDA_CHECK(cudaFreeHost(slot.host));
                slot.device = nullptr;
                slot.host   = nullptr;
                slot.size   = 0;
            }
            const std::ptrdiff_t size = std::max<std::ptrdiff_t>(n, 1024);
            SFEM_CUDA_CHECK(cudaMalloc((void**)&slot.device, size * sizeof(T)));
            SFEM_CUDA_CHECK(cudaMallocHost((void**)&slot.host, size * sizeof(T)));
            slot.size = size;
            device_thread_scratch_allocated<ReductionScratchSlot<T>>("reduction_scratch");
        }
        return {slot.device, slot.host};
    }

}  // namespace sfem

#endif  // SFEM_CUDA_REDUCTION_SCRATCH_HPP
