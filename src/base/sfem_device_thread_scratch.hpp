#ifndef SFEM_DEVICE_THREAD_SCRATCH_HPP
#define SFEM_DEVICE_THREAD_SCRATCH_HPP

#include "smesh_thread_scratch.hpp"

#if defined(__HIP_PLATFORM_SPIRV__)
#include "smesh_context.hpp"
#endif

namespace sfem {

    /// Called by a payload of device_thread_scratch before it allocates. Under chipStar it fails
    /// unless a smesh context is alive to free the allocation (smesh::require_context_teardown);
    /// elsewhere it does nothing.
    inline void device_thread_scratch_allocates(const char* const payload) {
#if defined(__HIP_PLATFORM_SPIRV__)
        smesh::require_context_teardown(payload);
#else
        (void)payload;
#endif
    }

    /// The calling thread's Payload of device resources (pinned or device memory, events), kept
    /// across calls and freed by smesh::ThreadScratch: when the thread ends, or for a thread still
    /// running at exit (OpenMP's workers), by a static's destructor at exit. That static is made at
    /// the first use, which follows the runtime's start (its caller works on device arrays or
    /// streams already made), so it is destroyed before the runtime's teardown. Nothing here calls
    /// the runtime: a first use may come during a stream capture. Under chipStar, which cannot
    /// free device memory after main returns, the smesh context's destructor frees every thread's
    /// payload instead (smesh::at_context_teardown, device_thread_scratch_allocates).
    ///
    /// Payload is default constructible and holds nothing until it is first used; assigning a
    /// default one frees what it holds. Its destructor and that assignment free unchecked: a thread
    /// that ends after the runtime finds its memory already gone.
    template <class Payload>
    inline Payload& device_thread_scratch() {
#if defined(__HIP_PLATFORM_SPIRV__)
        static const bool released_at_teardown = (smesh::at_context_teardown(&smesh::ThreadScratch<Payload>::release_all), true);
        (void)released_at_teardown;
#endif
        return smesh::ThreadScratch<Payload>::get();
    }

}  // namespace sfem

#endif  // SFEM_DEVICE_THREAD_SCRATCH_HPP
