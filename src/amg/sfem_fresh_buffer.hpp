#ifndef SFEM_FRESH_BUFFER_HPP
#define SFEM_FRESH_BUFFER_HPP

#include <cstddef>

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

#ifdef __linux__
#include <sys/mman.h>
#endif

#ifdef SFEM_ENABLE_CUDA
#include "smesh_device_arrays.hpp"
#endif

namespace sfem {

    /// create_host_buffer (zeros, no page touched yet) for an array the threads fill once, side by side.
    /// Of a transparent huge page the first thread there zeroes all of it while the others wait, and on
    /// Grace one has 512 MB: a large array gets pages of the ordinary size.
    template <typename T>
    SharedBuffer<T> create_fresh_buffer(const ptrdiff_t n) {
#if defined(__linux__) && defined(MADV_NOHUGEPAGE)
        const size_t bytes = size_t(n) * sizeof(T);
        if (bytes >= (size_t(32) << 20)) {
            void *const p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
                madvise(p, bytes, MADV_NOHUGEPAGE);
                return smesh::Buffer<T>::own(
                        size_t(n), static_cast<T *>(p), [bytes](void *const q) { munmap(q, bytes); }, smesh::MEMORY_SPACE_HOST);
            }
        }
#endif
        return create_host_buffer<T>(n);
    }

    /// The buffer itself where it is on the host, else a copy there.
    template <typename T>
    SharedBuffer<T> copy_to_host(const SharedBuffer<T> &buffer) {
#ifdef SFEM_ENABLE_CUDA
        if (buffer->mem_space() == smesh::MEMORY_SPACE_DEVICE) {
            const ptrdiff_t n   = buffer->size();
            auto            ret = create_fresh_buffer<T>(n);
            T *const        to  = ret->data();
            // The pages, by all threads: the copy would fault them in one after the other.
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) to[i] = 0;
            smesh::device::device_to_host(n, buffer->data(), to);
            return ret;
        }
#endif
        return buffer;
    }

}  // namespace sfem

#endif  // SFEM_FRESH_BUFFER_HPP
