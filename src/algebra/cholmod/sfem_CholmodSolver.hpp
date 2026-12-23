#ifndef SFEM_CHOLMOD_SOLVER_HPP
#define SFEM_CHOLMOD_SOLVER_HPP

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

#include <memory>

namespace sfem {

    /// Sparse direct solver (CHOLMOD) for a symmetric matrix given by its full CRS pattern (both triangles;
    /// CHOLMOD reads the upper one). `analyse` orders the pattern once; then per matrix either
    /// - `factorise_cholesky`: supernodal LL^T, false as soon as the matrix is not positive definite
    ///   (the negative-curvature test of a Newton loop), or
    /// - `factorise_ldlt`: simplicial LDL^T without pivoting on the same ordering, also for indefinite
    ///   matrices, false only on a zero pivot.
    /// `solve` uses the last successful factorisation.
    class CholmodSolver {
    public:
        CholmodSolver();
        ~CholmodSolver();

        static std::shared_ptr<CholmodSolver> create();

        int  analyse(const ptrdiff_t n, const SharedBuffer<count_t>& rowptr, const SharedBuffer<idx_t>& colidx);
        bool factorise_cholesky(const real_t* const SFEM_RESTRICT values);
        bool factorise_ldlt(const real_t* const SFEM_RESTRICT values);

        /// The matrix's values in CHOLMOD's own array, in the order of the analysed pattern: filled
        /// there by the caller (a conversion from another format), then factorised without a copy.
        real_t* values();
        bool    factorise_cholesky();
        bool    factorise_ldlt();
        int  solve(const real_t* const SFEM_RESTRICT b, real_t* const SFEM_RESTRICT x);
        /// DEBUG(hexfine): negative pivots of the last successful LDL^T (its inertia), -1 after a Cholesky
        ptrdiff_t negative_pivots() const;

    private:
        class Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace sfem

#endif  // SFEM_CHOLMOD_SOLVER_HPP
