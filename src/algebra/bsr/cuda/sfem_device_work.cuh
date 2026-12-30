#ifndef SFEM_DEVICE_WORK_CUH
#define SFEM_DEVICE_WORK_CUH

// CUB's own NVTX ranges are NVTX 3, which cannot share a translation unit with the older NVTX
// SFEM's trace scopes include: they are turned off for CUB alone.
#define NVTX_DISABLE
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#undef NVTX_DISABLE

#include <algorithm>
#include <cstdint>
#include <memory>

#include "sfem_aliases.hpp"
#include "sfem_cuda_base.hpp"
#include "sfem_execution_context.hpp"
#include "smesh_device_buffer.hpp"

namespace sfem {

    /// Work memory of a computation on the device, ordered on its stream: from a pool of its own, which
    /// allocates in microseconds and gives everything back to the device once the last buffer is gone.
    class DeviceWork : public std::enable_shared_from_this<DeviceWork> {
    public:
        /// The calling thread's shared one on this stream, if there is one.
        static std::shared_ptr<DeviceWork> create(void *const stream) {
            const auto now = shared().lock();
            if (now && now->stream_ == (cudaStream_t)stream && now->device_ == current_device()) return now;
            return std::shared_ptr<DeviceWork>(new DeviceWork((cudaStream_t)stream));
        }

        /// What `create` returns to the calling thread for as long as this is held: the steps of a computation then take
        /// their memory from one pool. Each pool costs a tenth of a millisecond, and the first use of its memory more.
        static std::shared_ptr<DeviceWork> share(void *const stream) {
            const auto ret = create(stream);
            shared()       = ret;
            return ret;
        }

        /// While this is held what the computations of the calling thread leave (d_result) comes from the shared pool, too,
        /// which lives on between them: for one that is repeated with the same sizes. An allocation of its own costs a
        /// tenth of a millisecond each time, and a cudaFree waits for the device besides.
        static std::shared_ptr<void> hold(void *const stream) {
            const auto work = share(stream);
            ++work->holders_;
            return std::shared_ptr<void>(work.get(), [work](void *) {
                --work->holders_;
                work->trim();
            });
        }

        /// The calling thread's one on this stream that is held, or null.
        static std::shared_ptr<DeviceWork> held(void *const stream) {
            const auto now = shared().lock();
            return now && now->holders_ > 0 && now->stream_ == (cudaStream_t)stream && now->device_ == current_device() ? now
                                                                                                                       : nullptr;
        }

        DeviceWork(const DeviceWork &)            = delete;
        DeviceWork &operator=(const DeviceWork &) = delete;

        ~DeviceWork() {
#if !defined(__HIP_PLATFORM_SPIRV__)
            cudaStreamSynchronize(stream_);
            cudaMemPoolDestroy(pool_);
#endif
        }

        cudaStream_t stream() const { return stream_; }

        /// n entries, of any value.
        template <typename T>
        SharedBuffer<T> buffer(const ptrdiff_t n) {
            const auto self = shared_from_this();
            return smesh::Buffer<T>::own(
                    size_t(n),
                    static_cast<T *>(allocate(std::max(ptrdiff_t(1), n) * sizeof(T))),
                    [self](void *const q) { self->free(q); },
                    smesh::MEMORY_SPACE_DEVICE);
        }

        void *allocate(const size_t bytes) {
            void *p = nullptr;
#if defined(__HIP_PLATFORM_SPIRV__)
            SFEM_CUDA_CHECK(cudaMallocAsync(&p, bytes, stream_));  // chipStar has no pools
#else
            SFEM_CUDA_CHECK(cudaMallocFromPoolAsync(&p, bytes, pool_, stream_));
#endif
#ifndef NDEBUG
            // Whoever reads what nobody has written gets a NaN.
            SFEM_CUDA_CHECK(cudaMemsetAsync(p, 0xff, bytes, stream_));
#endif
            return p;
        }

        void free(void *const p) { SFEM_CUDA_CHECK(cudaFreeAsync(p, stream_)); }

        /// *p on the device, after the work issued so far.
        template <typename T>
        T read(const T *const p) {
            T ret;
            SFEM_CUDA_CHECK(cudaMemcpyAsync(&ret, p, sizeof(T), cudaMemcpyDeviceToHost, stream_));
            SFEM_CUDA_CHECK(cudaStreamSynchronize(stream_));
            return ret;
        }

        /// Runs a CUB algorithm: call(temporary storage, its bytes), first without storage for the bytes.
        template <class Call>
        void run(Call &&call) {
            size_t bytes = 0;
            SFEM_CUDA_CHECK(call(nullptr, bytes));
            const auto storage = buffer<uint8_t>(ptrdiff_t(bytes));
            SFEM_CUDA_CHECK(call(storage->data(), bytes));
        }

    private:
        static std::weak_ptr<DeviceWork> &shared() {
            static thread_local std::weak_ptr<DeviceWork> ret;
            return ret;
        }

        static int current_device() {
            int ret = 0;
            SFEM_CUDA_CHECK(cudaGetDevice(&ret));
            return ret;
        }

        explicit DeviceWork(const cudaStream_t stream) : stream_(stream), device_(current_device()) {
#if !defined(__HIP_PLATFORM_SPIRV__)
            cudaMemPoolProps props = {};
            props.allocType        = cudaMemAllocationTypePinned;
            props.location.type    = cudaMemLocationTypeDevice;
            props.location.id      = device_;
            SFEM_CUDA_CHECK(cudaMemPoolCreate(&pool_, &props));
            uint64_t keep = UINT64_MAX;
            SFEM_CUDA_CHECK(cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &keep));
#endif
        }

        // What is not in use goes back to the device.
        void trim() {
#if !defined(__HIP_PLATFORM_SPIRV__)
            cudaStreamSynchronize(stream_);
            cudaMemPoolTrimTo(pool_, 0);
#endif
        }

        int           holders_{0};
        cudaStream_t  stream_{nullptr};
        int           device_{0};
        cudaMemPool_t pool_{};
    };

    /// n entries, of any value, for what outlives a computation on the default stream: of the pool where one is held
    /// (DeviceWork::hold), else an allocation of their own.
    template <typename T>
    SharedBuffer<T> d_result(const ptrdiff_t n) {
        const auto held = DeviceWork::held(default_device_stream());
        return held ? held->buffer<T>(n) : smesh::create_device_buffer<T>(n);
    }

    /// Threads per block of the kernels with one thread per item, and their blocks for n items.
    constexpr int ITEM_THREADS = 256;
    inline int    item_blocks(const ptrdiff_t n) { return int((n + ITEM_THREADS - 1) / ITEM_THREADS); }

/// The item of the calling thread; returns from the kernel where there is none.
#define SFEM_THREAD_ITEM(i, n)                                            \
    const ptrdiff_t i = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x; \
    if (i >= (n)) return

/// Launches a kernel with one thread per item, for n > 0 items.
#define SFEM_LAUNCH_ITEMS(kernel, n, stream, ...)                               \
    do {                                                                        \
        if ((n) > 0) {                                                          \
            kernel<<<item_blocks(n), ITEM_THREADS, 0, (stream)>>>(__VA_ARGS__); \
            SFEM_CHECK_LAUNCH(stream);                                          \
        }                                                                       \
    } while (0)

}  // namespace sfem

#endif  // SFEM_DEVICE_WORK_CUH
