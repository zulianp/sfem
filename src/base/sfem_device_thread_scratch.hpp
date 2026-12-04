#ifndef SFEM_DEVICE_THREAD_SCRATCH_HPP
#define SFEM_DEVICE_THREAD_SCRATCH_HPP

#include <cstdlib>

#include "smesh_thread_scratch.hpp"

#if defined(__HIP_PLATFORM_SPIRV__)
#include "smesh_context.hpp"
#endif

namespace sfem {

    /// The calling thread's Payload of device resources (pinned or device memory, events), kept
    /// across calls. smesh::ThreadScratch frees a thread's payload when the thread ends (the main
    /// thread's at exit, before any exit handler). The payloads of threads still running at exit
    /// (OpenMP's workers) are freed by an exit handler that device_thread_scratch_allocated
    /// registers after the payload's first allocation, so after the runtime's own and run before
    /// its teardown; ThreadScratch's static would be destroyed too late if it were made before
    /// the runtime started. Under chipStar, which cannot free device memory after main returns,
    /// the smesh context's destructor frees them instead (smesh::at_context_teardown).
    /// Both go through ThreadScratch::release_all, which must leave a payload another thread is
    /// using alone. Nothing here calls the runtime: a first use may come during a stream capture.
    ///
    /// Payload is default constructible and holds nothing until it is first used; assigning a
    /// default one frees what it holds. Its destructor and that assignment free unchecked: a thread
    /// that ends after the runtime finds its memory already gone.
    template <class Payload>
    inline Payload& device_thread_scratch() {
        return smesh::ThreadScratch<Payload>::get();
    }

    /// Called by a payload of device_thread_scratch after each allocation (`what` names it): the
    /// first registers the release of every thread's Payload (see device_thread_scratch). Under
    /// chipStar it fails unless a smesh context is alive to free the allocation
    /// (smesh::require_context_teardown).
    template <class Payload>
    inline void device_thread_scratch_allocated(const char* const what) {
#if defined(__HIP_PLATFORM_SPIRV__)
        smesh::require_context_teardown(what);
        static const bool released = (smesh::at_context_teardown(&smesh::ThreadScratch<Payload>::release_all), true);
#else
        (void)what;
        static const bool released = (std::atexit(&smesh::ThreadScratch<Payload>::release_all), true);
#endif
        (void)released;
    }

}  // namespace sfem

#endif  // SFEM_DEVICE_THREAD_SCRATCH_HPP
