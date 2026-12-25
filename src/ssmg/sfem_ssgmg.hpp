#ifndef SFEM_SSGMG_HPP
#define SFEM_SSGMG_HPP

#include "sfem_Multigrid.hpp"
#include "sfem_Function.hpp"
#include "sfem_SSGMGOptions.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_BLAS_cuda.hpp"
#endif

namespace sfem {

    /// Geometric multigrid over the levels of f's semi-structured mesh: each halves the macro elements'
    /// refinement, down to the elements themselves. Hexahedra, tetrahedra and quadrilaterals, in one
    /// or several blocks, over the mesh's ranks on the host. The problem is linear.
    std::shared_ptr<Multigrid<real_t>> create_ssgmg(const std::shared_ptr<Function> &f,
                                                    const enum ExecutionSpace        es,
                                                    const SSGMGOptions              &options = SSGMGOptions::from_env());
}  // namespace sfem

#endif  // SFEM_SSGMG_HPP
