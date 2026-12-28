#pragma once

#include <cstddef>
#include <cstdint>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef SFEM_INLINE
#define SFEM_INLINE inline
#endif

namespace sfem {
namespace codegen {

// The calling thread's share [begin, end) of a region's elements, whole blocks of GRAIN of them.
//
// An atomic addition costs as much as the arithmetic of a node of a linear element, and most nodes are only
// ever added to by one thread: with the elements along a curve, all but those on the surface of the shares.
// `shared_nodes` marks these, a byte per node, for the shares of `sharing_threads` threads; without it, or
// in a region of another number of threads, any node may be shared.
struct ElementShare {
  static constexpr ptrdiff_t GRAIN = 8;

  ptrdiff_t begin{0}, end{0};

  static constexpr ptrdiff_t n_grains(const ptrdiff_t n) { return (n + GRAIN - 1) / GRAIN; }

  ElementShare(const ptrdiff_t first, const ptrdiff_t last, const int sharing_threads = 0,
               const uint8_t *const shared_nodes = nullptr) {
    int nt = 1, t = 0;
#ifdef _OPENMP
    nt = omp_get_num_threads();
    t = omp_get_thread_num();
#endif
    const ptrdiff_t grains = n_grains(last - first);
    begin = first + grains * t / nt * GRAIN;
    end = first + grains * (t + 1) / nt * GRAIN;
    if (end > last) end = last;
    marked_ = nt == 1 || (sharing_threads == nt && shared_nodes);
    shared_ = nt == 1 ? nullptr : shared_nodes;
  }

  // Whether another thread may add to the node too.
  SFEM_INLINE bool shares(const ptrdiff_t node) const { return !marked_ || (shared_ && shared_[node]); }

 private:
  bool marked_;
  const uint8_t *shared_;
};

}  // namespace codegen
}  // namespace sfem
