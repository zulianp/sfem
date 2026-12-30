#ifndef SFEM_MULTIGRID_CUDA_HPP
#define SFEM_MULTIGRID_CUDA_HPP

#include <cstddef>

namespace sfem {

    /// The most blocks of a sum. Each leaves its part, and whoever reads the sum adds them, always in the same order.
    constexpr int KRYLOV_PARTS = 64;
    /// Multigrid::KrylovSteps::n_sums
    constexpr ptrdiff_t KRYLOV_SUMS = 5 * KRYLOV_PARTS;

    /// Multigrid::KrylovSteps on the device, in the order of the stream.
    template <typename T>
    void d_krylov_first(const ptrdiff_t n, const T *const x, const T *const Ax, T *const b, T *const sums, void *const stream);

    template <typename T>
    void d_krylov_second(const ptrdiff_t n,
                         const T *const  d,
                         const T *const  Ax,
                         const T *const  Ad,
                         const T *const  b,
                         T *const        x,
                         T *const        sums,
                         void *const     stream);

}  // namespace sfem

#endif  // SFEM_MULTIGRID_CUDA_HPP
