#ifndef SFEM_FRESH_BUFFER_HPP
#define SFEM_FRESH_BUFFER_HPP

#include <cstddef>

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

#ifdef __linux__
#include <sys/mman.h>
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

}  // namespace sfem

#endif  // SFEM_FRESH_BUFFER_HPP
