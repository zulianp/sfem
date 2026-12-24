#ifndef SFEM_MPRGP_CONTROL_HPP
#define SFEM_MPRGP_CONTROL_HPP

#include <cmath>

#include "sfem_base.hpp"

namespace sfem {

    /// What a step along the current direction does, decided from the curvature pass. UNBOUNDED:
    /// none, the energy falls without end along it (negative curvature, or none and no bound).
    enum class MPRGPMove : int { STEP = 0, EXPAND = 1, UNBOUNDED = 2 };

    /// Which decision the curvature pass makes once its sums are final.
    enum class MPRGPDecision : int { NONE = 0, CG = 1, PROPORTIONING = 2 };

    /// How a run of CG steps ended, on the host's team or the device: before a proportioning step
    /// (the chopped gradient grew), at a CG decision that is not a step (its record and A p stand,
    /// for the expansion), or with the solve over (converged, or max_it).
    enum class MPRGPExit : int { PROPORTIONING = 1, NOT_A_STEP = 2, DONE = 3 };

    /// The scalars of one MPRGP iteration, in the execution space of its vectors: the reductions of
    /// the curvature and the step passes and the decisions taken from them. The passes read the
    /// step length and the next direction's coefficient from here, so on one device the iteration
    /// returns to the host once, to read the record.
    template <typename T>
    struct MPRGPControl {
        // The curvature pass along d: d.Ad, d.d, g.d, the longest feasible step.
        T dAd, dd, gd, alpha_feas;
        // The step pass at the iterate it reaches: Ad.gf, |gf|^2, |gc|^2, |w (gf + gc)|^2.
        T Adgf, gf2, gc2, gp2;
        // The step along d (MPRGPMove::STEP), or the expansion's step to the bound.
        T alpha;
        // The CG step along d, infty on a direction without curvature.
        T alpha_cg;
        // The next direction gf - beta d after a CG step.
        T beta;
        // MPRGPMove, held as a T so that the record is an array of T.
        T move;
    };

    template <typename T>
    constexpr int mprgp_control_size() {
        return int(sizeof(MPRGPControl<T>) / sizeof(T));
    }

    /// The constants the decisions take.
    template <typename T>
    struct MPRGPParams {
        T max_eig;    // of the operator (bound or estimate)
        T alpha_bar;  // the expansion's gradient step
        T infty;      // stands for no bound
        T epsilon;    // the machine epsilon of T
    };

    /// Whether direction d (d.d = dd, d.Ad = dAd) sees no curvature to rounding: on a singular or
    /// indefinite operator (a body free to move) the energy does not rise along it, and only a
    /// bound ends the step.
    template <typename T>
    SFEM_DEVICE_INLINE bool mprgp_no_curvature(const T dAd, const T dd, const MPRGPParams<T>& p) {
        return dd > 0 && dAd <= 64 * p.epsilon * p.max_eig * dd;
    }

    /// Whether d sees negative curvature beyond rounding: the operator is indefinite, and the
    /// energy falls without end along d past every bound that stops one step (a bound only on the
    /// normal of a contact node, the tangential motion free). Within rounding of zero d is flat.
    template <typename T>
    SFEM_DEVICE_INLINE bool mprgp_negative_curvature(const T dAd, const T dd, const MPRGPParams<T>& p) {
        return dd > 0 && dAd < -64 * p.epsilon * p.max_eig * dd;
    }

    /// Whether the projected gradient has risen past growth times its least value in the solve.
    /// MPRGP's energy falls at every step, and on a convex QP the projected gradient falls with it,
    /// rising after a change of the active set by a small factor. A far larger rise is the energy
    /// falling without end along negative curvature that the bounds stop step by step, expansion
    /// after expansion, and that no conjugate direction meets. growth 0: no test.
    template <typename T>
    SFEM_DEVICE_INLINE bool mprgp_diverging(const T norm_gp, const T least_norm_gp, const T growth) {
        return growth > 0 && norm_gp > growth * least_norm_gp;
    }

    /// Whether no bound stops a step of alpha_feas along d (d.d = dd): none limits it (infty), or
    /// only the bounds that stand for none (infty) do.
    template <typename T>
    SFEM_DEVICE_INLINE bool mprgp_unbounded(const T alpha_feas, const T dd, const MPRGPParams<T>& p) {
        using std::sqrt;
        return alpha_feas >= p.infty || alpha_feas * sqrt(dd) >= p.infty / 2;
    }

    /// The step along a direction without curvature: to the first bound, but no longer than the
    /// expansion step's alpha_bar. The energy falls along all of it; a bound far away (a free
    /// body's rigid motion barely touching one) would otherwise send the iterate as far.
    template <typename T>
    SFEM_DEVICE_INLINE T mprgp_flat_step(const T alpha_feas, const MPRGPParams<T>& p) {
        return (p.alpha_bar < alpha_feas) ? p.alpha_bar : alpha_feas;
    }

    /// Along the conjugate direction: the CG step if it stays feasible, else the expansion to the
    /// bound; unbounded where the direction has no curvature and no bound stops it, or negative
    /// curvature.
    template <typename T>
    SFEM_DEVICE_INLINE void mprgp_decide_cg(MPRGPControl<T>& c, const MPRGPParams<T>& p) {
        const bool flat = mprgp_no_curvature(c.dAd, c.dd, p);
        if (mprgp_negative_curvature(c.dAd, c.dd, p) || (flat && mprgp_unbounded(c.alpha_feas, c.dd, p))) {
            c.move  = T(MPRGPMove::UNBOUNDED);
            c.alpha = 0;
            return;
        }
        c.alpha_cg = flat ? p.infty : c.gd / c.dAd;
        if (c.alpha_cg <= c.alpha_feas) {
            c.move  = T(MPRGPMove::STEP);
            c.alpha = c.alpha_cg;
        } else {
            c.move  = T(MPRGPMove::EXPAND);
            c.alpha = flat ? mprgp_flat_step(c.alpha_feas, p) : c.alpha_feas;
        }
    }

    /// Along the chopped gradient: the CG step, no longer than to the first bound (a dof leaving one
    /// bound may meet the other), or to that bound where it has no curvature; unbounded where no
    /// bound stops it either, or where its curvature is negative.
    template <typename T>
    SFEM_DEVICE_INLINE void mprgp_decide_proportioning(MPRGPControl<T>& c, const MPRGPParams<T>& p) {
        if (mprgp_no_curvature(c.dAd, c.dd, p)) {
            if (mprgp_negative_curvature(c.dAd, c.dd, p) || mprgp_unbounded(c.alpha_feas, c.dd, p)) {
                c.move  = T(MPRGPMove::UNBOUNDED);
                c.alpha = 0;
                return;
            }
            c.alpha = mprgp_flat_step(c.alpha_feas, p);
        } else {
            const T alpha_cg = c.gd / c.dAd;
            c.alpha          = (c.alpha_feas < alpha_cg) ? c.alpha_feas : alpha_cg;
        }
        c.alpha_cg = c.alpha;
        c.move     = T(MPRGPMove::STEP);
    }

    template <typename T>
    SFEM_DEVICE_INLINE void mprgp_decide(MPRGPControl<T>& c, const MPRGPDecision decision, const MPRGPParams<T>& p) {
        if (decision == MPRGPDecision::CG) {
            mprgp_decide_cg(c, p);
        } else if (decision == MPRGPDecision::PROPORTIONING) {
            mprgp_decide_proportioning(c, p);
        }
    }

    /// After a CG step: the coefficient of the next direction gf - beta d.
    template <typename T>
    SFEM_DEVICE_INLINE void mprgp_after_cg_step(MPRGPControl<T>& c) {
        c.beta = c.Adgf / c.dAd;
    }

}  // namespace sfem

#endif  // SFEM_MPRGP_CONTROL_HPP
