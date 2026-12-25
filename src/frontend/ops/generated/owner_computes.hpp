#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef SFEM_RESTRICT
#define SFEM_RESTRICT __restrict__
#endif
#ifndef RSTR
#define RSTR SFEM_RESTRICT
#endif

namespace sfem {
namespace codegen {

// body(element, owned): owned has bit a set where node a of the element is a row of the calling thread.
// The elements of a node are ascending in n2e_idx, one that has the node twice (a wedge as HEX8) is there twice.
template <int NS, typename C, typename I, typename E, typename Body>
inline void owner_computes(const ptrdiff_t nnodes, I **const RSTR elements, const C *const RSTR rowptr,
                           const C *const RSTR n2e_ptr, const E *const RSTR n2e_idx, Body &&body) {
  static_assert(NS <= 64, "an element's nodes as the bits of one word");
  // The rows with blocks lie in [r0, r1), their first elements in [begin, end).
  const ptrdiff_t r0 = std::upper_bound(rowptr, rowptr + nnodes + 1, rowptr[0]) - rowptr - 1;
  const ptrdiff_t r1 = std::lower_bound(rowptr, rowptr + nnodes + 1, rowptr[nnodes]) - rowptr;
  // The first element of each row, -1 where it has no blocks or no element
  E *const starts = (E *)std::malloc(sizeof(E) * (size_t)std::max(r1 - r0, ptrdiff_t(1)));
  ptrdiff_t begin = PTRDIFF_MAX, end = 0, nbuckets = 0;
  int shift = 0;
  bool gaps = false;  // Whether no row starts in some bucket
  int64_t *counts = nullptr;  // The rows' elements by bucket, for each thread
  ptrdiff_t *cuts = nullptr;
#pragma omp parallel
  {
    int nt = 1, t = 0;
#ifdef _OPENMP
    nt = omp_get_num_threads();
    t = omp_get_thread_num();
#endif
#pragma omp for schedule(static) reduction(min : begin) reduction(max : end)
    for (ptrdiff_t n = r0; n < r1; ++n) {
      starts[n - r0] = E(-1);
      if (rowptr[n] == rowptr[n + 1] || n2e_ptr[n] == n2e_ptr[n + 1]) continue;
      const ptrdiff_t first = (ptrdiff_t)(starts[n - r0] = n2e_idx[n2e_ptr[n]]);
      begin = std::min(begin, first);
      end = std::max(end, first + 1);
    }
#pragma omp single
    if (begin < end) {
      while (((end - begin - 1) >> shift) >= 128 * (ptrdiff_t)nt) ++shift;
      nbuckets = ((end - begin - 1) >> shift) + 1;
      counts = (int64_t *)std::malloc(sizeof(int64_t) * (size_t)(nt * nbuckets));
      cuts = (ptrdiff_t *)std::malloc(sizeof(ptrdiff_t) * (size_t)(nt + 1));
    }
    if (nbuckets) {
      int64_t *const mine = counts + t * nbuckets;
      std::fill(mine, mine + nbuckets, int64_t(0));
#pragma omp for schedule(static)
      for (ptrdiff_t n = r0; n < r1; ++n) {
        const E first = starts[n - r0];
        if (first != E(-1)) mine[((ptrdiff_t)first - begin) >> shift] += n2e_ptr[n + 1] - n2e_ptr[n];
      }
#pragma omp for schedule(static)
      for (ptrdiff_t b = 0; b < nbuckets; ++b) {
        int64_t sum = 0;
        for (int k = 0; k < nt; ++k) sum += counts[k * nbuckets + b];
        counts[b] = NS * std::min(sum, int64_t(1) << shift) + 3 * sum;
      }
#pragma omp single
      {
        int64_t total = 0, before = 0;
        for (ptrdiff_t b = 0; b < nbuckets; ++b) {
          total += counts[b];
          gaps = gaps || !counts[b];
        }
        int k = 0;
        for (ptrdiff_t b = 0; b < nbuckets; ++b) {
          for (; k <= nt && before * nt >= total * k; ++k) cuts[k] = begin + (b << shift);
          before += counts[b];
        }
        for (; k <= nt; ++k) cuts[k] = end;
      }
      const ptrdiff_t e0 = cuts[t], e1 = cuts[t + 1];
      auto is_mine = [&](const ptrdiff_t n) {
        return n >= r0 && n < r1 && (ptrdiff_t)starts[n - r0] >= e0 && (ptrdiff_t)starts[n - r0] < e1;
      };
      // The elements visited one after the other: of the range, in the buckets where a row starts
      auto is_walked = [&](const ptrdiff_t e) { return e < e1 && (!gaps || counts[(e - begin) >> shift]); };
      for (ptrdiff_t e = e0; e < e1; ++e) {
        if (gaps && !counts[(e - begin) >> shift]) {
          e = begin + ((((e - begin) >> shift) + 1) << shift) - 1;
          continue;
        }
        const E self = (E)e;
        // The element, then the elements of its nodes that are not walked and are met here first
        for (int a = -1; a < NS; ++a) {
          const E *p = &self, *last = p + 1;
          ptrdiff_t row = -1;
          if (a >= 0) {
            row = (ptrdiff_t)elements[a][e];
            if (!is_mine(row) || (ptrdiff_t)starts[row - r0] != e) continue;
            last = n2e_idx + n2e_ptr[row + 1];
            if (!gaps && (ptrdiff_t)last[-1] < e1) continue;
            bool again = false;
            for (int b = 0; b < a; ++b) again = again || (ptrdiff_t)elements[b][e] == row;
            if (again) continue;
            p = n2e_idx + n2e_ptr[row];
            if (!gaps) p = std::lower_bound(p, last, (E)e1);
          }
          for (const E *const first = p; p < last; ++p) {
            const ptrdiff_t element = (ptrdiff_t)*p;
            if (a >= 0 && (is_walked(element) || (p != first && p[-1] == *p))) continue;
            uint64_t owned = 0;
            bool least = true;  // An element that is not walked is visited at its least row.
            for (int b = 0; b < NS; ++b) {
              const ptrdiff_t n = (ptrdiff_t)elements[b][element];
              if (!is_mine(n)) continue;
              owned |= uint64_t(1) << b;
              least = least && n >= row;
            }
            if (owned && least) body(element, owned);
          }
        }
      }
    }
  }
  std::free(counts);
  std::free(cuts);
  std::free(starts);
}

}  // namespace codegen
}  // namespace sfem
