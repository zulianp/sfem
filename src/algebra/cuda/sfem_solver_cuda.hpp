#ifndef SFEM_CUDA_SOLVER_HPP
#define SFEM_CUDA_SOLVER_HPP

#include "sfem_Chebyshev3.hpp"
#include "sfem_Multigrid.hpp"
#include "sfem_bcgs.hpp"
#include "sfem_cg.hpp"
#include "sfem_BLAS_cuda.hpp"
#include "sfem_Chebyshev3_cuda.hpp"
#include "sfem_ConjugateGradientKernels_cuda.hpp"
#include "sfem_Multigrid_cuda.hpp"

#include <map>
#include <memory>

namespace sfem {

    template <typename T>
    std::shared_ptr<ConjugateGradient<T>> d_cg(const ExecutionContext& context = ExecutionContext::device()) {
        auto cg              = std::make_shared<ConjugateGradient<T>>();
        cg->blas             = GPUBLAS<T>::create(context);
        GPUConjugateGradientKernels<T>::build(cg->impl, context);
        return cg;
    }

    template <typename T>
    std::shared_ptr<BiCGStab<T>> d_bcgs() {
        auto cg = std::make_shared<BiCGStab<T>>();
        cg->blas = GPUBLAS<T>::create();
        return cg;
    }

    template <typename T>
    std::shared_ptr<Chebyshev3<T>> d_cheb3(const std::shared_ptr<Operator<T>>& op) {
        auto ret = std::make_shared<Chebyshev3<T>>();
        ret->n_dofs = op->rows();
        ret->set_op(op);

        ret->blas = GPUBLAS<T>::create();
        ret->block_step = [stream = ret->blas->context().stream()](const ptrdiff_t   n_blocks,
                                                                   const void *const blocks,
                                                                   const int         scalar_bytes,
                                                                   const T           alpha,
                                                                   const T           beta,
                                                                   const T *const    rhs,
                                                                   const T *const    Ax,
                                                                   T *const          p,
                                                                   T *const          x) {
            d_chebyshev_block_step<T>(n_blocks, blocks, scalar_bytes, alpha, beta, rhs, Ax, p, x, stream);
        };
        ret->ensure_power_method();
        return ret;
    }

    template <typename T>
    std::shared_ptr<Multigrid<T>> d_mg() {
        auto mg = std::make_shared<Multigrid<T>>();
        mg->blas() = GPUBLAS<T>::create();
        void *const stream = mg->blas()->context().stream();
        mg->krylov_steps.n_sums = KRYLOV_SUMS;
        mg->krylov_steps.first  = [stream](const ptrdiff_t n, const T *const x, const T *const Ax, T *const b, T *const sums) {
            d_krylov_first<T>(n, x, Ax, b, sums, stream);
        };
        mg->krylov_steps.second = [stream](const ptrdiff_t n,
                                           const T *const  d,
                                           const T *const  Ax,
                                           const T *const  Ad,
                                           const T *const  b,
                                           T *const        x,
                                           T *const        sums) { d_krylov_second<T>(n, d, Ax, Ad, b, x, sums, stream); };
        return mg;
    }
    
}  // namespace sfem

#endif
