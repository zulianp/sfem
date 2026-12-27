#ifndef SFEM_SSGMG_OPTIONS_HPP
#define SFEM_SSGMG_OPTIONS_HPP

#include <string>

#include "sfem_defs.hpp"
#include "sfem_precision.hpp"

namespace sfem {

    /// What create_ssgmg builds, and when its cycles stop.
    struct SSGMGOptions {
        /// "chebyshev", the polynomial of the operator with Jacobi as its preconditioner (block Jacobi for a
        /// vector problem), or "jacobi", damped. Both estimate the largest eigenvalue on every level. At as
        /// many steps the polynomial took no more cycles on any problem measured, down to a third on flat
        /// elements.
        std::string smoother{"chebyshev"};
        /// Its sweeps before and after each coarse correction.
        int smoothing_steps{5};
        /// The visits to the coarser level per pass: 1 a V-cycle, 2 a W-cycle.
        int cycle{1};
        /// An `op_type`: the operator of the coarsest level, the mesh's own elements, which CG solves. The
        /// finer levels are matrix-free.
        std::string coarse_format{op_type::MATRIX_FREE};
        /// At most so many cycles, to a residual below atol or below rtol times that of the initial guess.
        int    max_it{40};
        real_t atol{by_precision<real_t>(1e-10, 1e-5)};
        real_t rtol{0};
        bool   verbose{true};

        /// The defaults, or what SFEM_MG_SMOOTHING_STEPS, SFEM_MG_MAX_IT and SFEM_MG_ATOL say.
        static SSGMGOptions from_env();
    };

}  // namespace sfem

#endif  // SFEM_SSGMG_OPTIONS_HPP
