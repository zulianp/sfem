#ifndef SFEM_AMG_STEPS_HPP
#define SFEM_AMG_STEPS_HPP

#include <algorithm>
#include <cmath>
#include <memory>

#include "sfem_aggregation.hpp"
#include "sfem_amg_halo.hpp"
#include "sfem_smoothed_aggregation.hpp"

namespace sfem {

    /// What smoothed_aggregation does to one level, for matrices in the memory of the implementation:
    /// the host's, or the device's (sfem_amg_steps_cuda.hpp). Both give the same aggregates and patterns,
    /// and the same values up to rounding.
    class AMGSteps {
    public:
        virtual ~AMGSteps() = default;

        virtual SharedBuffer<float> inverse_diagonal_blocks(const AMGMatrix &A) = 0;
        /// The largest eigenvalue of D^-1 A, estimated from below (largest_eigenvalue); of all ranks with `halo`. With
        /// `held`, a bit per dof, on the others: a matrix-free A has the rows of the identity there, and its columns still.
        /// `joined`: with what it adds to D^-1.
        virtual double largest_eigenvalue(Operator<real_t>           &A,
                                          const SharedBuffer<float>  &inverse_diagonal,
                                          const AMGHalo *const        halo   = nullptr,
                                          const SharedBuffer<mask_t> &held   = nullptr,
                                          const JoinedNodes *const    joined = nullptr) = 0;
        /// Of the nodes owned here.
        virtual StrongGraph strong_graph(const AMGMatrix &A, const float strength)                             = 0;
        virtual Aggregates  aggregate(const StrongGraph &graph)                                                = 0;
        /// Fills in the level's prolongation and restriction and returns the next level's matrix; `space`
        /// becomes that level's. Null, and nothing changed, where the implementation cannot. With a halo in `level`
        /// `coarse_halo` becomes that of the next.
        virtual std::shared_ptr<AMGMatrix> coarsen(AMGLevel                       &level,
                                                   const StrongGraph              &graph,
                                                   const Aggregates               &aggregates,
                                                   NearNullSpace                  &space,
                                                   const double                    damping,
                                                   std::shared_ptr<AMGHalo> *const coarse_halo = nullptr) = 0;

        /// P^T A P is formed for windows of its rows one after the other, four at the most, with about so many
        /// bytes of the values of A P that a window needs. Whole they are the largest array of the set-up, 1.4 GB
        /// for TET4 elasticity with 3.1M dofs. The rows that two windows need are formed twice: three windows
        /// cost 3% of the time.
        size_t product_window{size_t(1) << 29};
    };

    inline ptrdiff_t product_windows(const size_t bytes, const size_t window, const ptrdiff_t coarse_rows) {
        return std::max(ptrdiff_t(1), std::min(coarse_rows, ptrdiff_t(std::min(size_t(4), (bytes + window - 1) / window))));
    }

    std::unique_ptr<AMGSteps> create_host_steps();

    inline ptrdiff_t block_rows(const AMGMatrix &A) { return ptrdiff_t(A.row_ptr->size()) - 1; }

    /// The eigenvalue estimates are from below: what the smoother and the prolongation take is above.
    constexpr double AMG_LAMBDA_SAFETY = 1.05;

    /// The largest eigenvalue of D^-1 A, from the Lanczos coefficients of CG with D on a random right hand
    /// side: from below, by a few percent at the most after 12 steps. A may be indefinite, as a tangent far
    /// from the solution: below the largest eigenvalue the smoother is positive definite whatever A is, above
    /// it is not. Where no eigenvalue is positive it is a bound of their size. Vectors: start() sets r to random
    /// entries, zero where held, z = D^-1 r and returns z.r; direction(beta) p = z + beta p, returns p.Ap;
    /// residual(alpha) r -= alpha Ap, z = D^-1 r, returns z.r.
    template <class Vectors>
    double largest_eigenvalue(Vectors &&v) {
        constexpr int STEPS = 12;
        double        diagonal[STEPS], off[STEPS + 1] = {0};
        double        rz = v.start(), alpha_old = 1, beta = 0;
        int           steps = 0;
        for (; steps < STEPS && rz > 0; ++steps) {
            const double pAp = v.direction(beta);
            if (!std::isfinite(pAp)) break;
            diagonal[steps] = pAp / rz + beta / alpha_old;
            if (pAp == 0) {  // as on the kernel of a singular A: no next step, but this one counts
                ++steps;
                break;
            }
            const double alpha = rz / pAp;
            const double next  = v.residual(alpha);
            beta               = next / rz;
            off[steps + 1]     = std::sqrt(std::max(0., beta)) / std::abs(alpha);
            alpha_old          = alpha;
            rz                 = next;
        }
        // Bisection with Sturm's count on the tridiagonal matrix.
        double hi = 0, size = 0;
        for (int k = 0; k < steps; ++k) {
            const double beside = off[k] + (k + 1 < steps ? off[k + 1] : 0);
            hi                  = std::max(hi, diagonal[k] + beside);
            size                = std::max(size, std::abs(diagonal[k]) + beside);
        }
        double lo = 0;
        for (int it = 0; it < 40; ++it) {
            const double mid   = 0.5 * (lo + hi);
            bool         below = true;  // every eigenvalue below mid
            double       d     = 1;
            for (int k = 0; k < steps && below; ++k) {
                d     = diagonal[k] - mid - (k ? off[k] * off[k] / d : 0);
                below = d < 0;
            }
            (below ? hi : lo) = mid;
        }
        return hi > 1e-6 * size ? hi : size;
    }

}  // namespace sfem

#endif  // SFEM_AMG_STEPS_HPP
