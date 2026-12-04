#include "sfem_execution_context.hpp"

#include "sfem_config.h"

#ifdef SFEM_ENABLE_CUDA
#include <cuda_runtime_api.h>

#include "sfem_device_thread_scratch.hpp"
#endif

namespace sfem {

    void* default_device_stream() {
#ifdef SFEM_ENABLE_CUDA
        return (void*)cudaStreamPerThread;
#else
        return nullptr;
#endif
    }

    void order_after(const ExecutionContext& waiting, const ExecutionContext& on) {
        if (waiting.space() != smesh::EXECUTION_SPACE_DEVICE || on.space() != smesh::EXECUTION_SPACE_DEVICE ||
            waiting.stream() == on.stream()) {
            return;
        }
#ifdef SFEM_ENABLE_CUDA
        // One event per thread: a wait takes the event as recorded when it is enqueued, so the
        // next record can reuse it.
        // Owned by device_thread_scratch, created at the thread's first wait.
        struct OwnedEvent {
            cudaEvent_t e{nullptr};
            OwnedEvent()                             = default;
            OwnedEvent(const OwnedEvent&)            = delete;
            OwnedEvent& operator=(const OwnedEvent&) = delete;
            OwnedEvent& operator=(OwnedEvent&& other) noexcept {
                if (this != &other) {
                    if (e) cudaEventDestroy(e);
                    e       = other.e;
                    other.e = nullptr;
                }
                return *this;
            }
            ~OwnedEvent() {
                if (e) cudaEventDestroy(e);
            }
        };
        OwnedEvent& owned = device_thread_scratch<OwnedEvent>();
        if (!owned.e) {
            cudaEventCreateWithFlags(&owned.e, cudaEventDisableTiming);
            device_thread_scratch_allocated<OwnedEvent>("order_after event");
        }
        const cudaEvent_t event = owned.e;
        cudaEventRecord(event, static_cast<cudaStream_t>(on.stream()));
        cudaStreamWaitEvent(static_cast<cudaStream_t>(waiting.stream()), event, 0);
#endif
    }

}  // namespace sfem
