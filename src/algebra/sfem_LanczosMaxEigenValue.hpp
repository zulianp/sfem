#ifndef SFEM_LANCZOS_MAX_EIGEN_VALUE_HPP
#define SFEM_LANCZOS_MAX_EIGEN_VALUE_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <utility>

#include "sfem_SolverExec.hpp"

namespace sfem {

    /// The largest Ritz value of D^-1 A, and how far from an eigenvalue it can be.
    struct RitzValue {
        double value{0};
        double residual{0};
    };

    /// The largest eigenvalue of the symmetric tridiagonal matrix of diagonal a[0..n) and off-diagonal
    /// b[0..n-1), and b[n-1] times the last entry of its unit eigenvector.
    inline RitzValue tridiagonal_max_eigen_value(const double *const a, const double *const b, const int n) {
        double low = a[0], high = a[0];
        for (int i = 0; i < n; ++i) {
            const double r = (i > 0 ? std::abs(b[i - 1]) : 0) + (i + 1 < n ? std::abs(b[i]) : 0);
            low            = std::max(low, a[i]);
            high           = std::max(high, a[i] + r);
        }
        // The largest diagonal entry is no larger than the eigenvalue, the largest Gershgorin disc's end no
        // smaller. No eigenvalue is above x where all the pivots of T - x are negative.
        while (high - low > 4 * std::numeric_limits<double>::epsilon() * std::abs(high)) {
            const double x = low + (high - low) / 2;
            if (!(x > low && x < high)) break;
            double pivot = a[0] - x;
            int    i     = 1;
            for (; i < n && pivot < 0; ++i) pivot = a[i] - x - b[i - 1] * b[i - 1] / pivot;
            (pivot < 0 ? high : low) = x;
        }

        RitzValue ret;
        ret.value     = high;
        double before = 0, v = 1, sum = 1;
        for (int i = 0; i + 1 < n; ++i) {
            const double next = ((high - a[i]) * v - (i > 0 ? b[i - 1] * before : 0)) / b[i];
            before            = v;
            v                 = next;
            sum += v * v;
        }
        ret.residual = b[n - 1] * std::abs(v) / std::sqrt(sum);
        return ret;
    }

    /// The largest eigenvalue of D^-1 A by `steps` steps of the Lanczos iteration in the inner product of D: A is
    /// symmetric, D_inv symmetric positive definite and adding to its output, as a Jacobi does. `r` starts it, of
    /// the operator's allocation, and is overwritten. Per step one product with each and two reductions.
    ///
    /// As many products of the power method miss an eigenvalue whose vector lives on a few elements: it grows by
    /// the ratio of the eigenvalues per product, here by exp(2 sqrt(ratio - 1)) and more.
    ///
    /// The value is 0 where D_inv is not positive definite or a product is not finite, on every rank.
    template <typename T>
    RitzValue lanczos_max_eigen_value(BlasExec<T> &e, Operator<T> &A, Operator<T> &D_inv, const int steps, T *r) {
        static constexpr int MAX_STEPS = 64;

        auto &blas = e.blas();
        auto  make = [&]() {
            return std::unique_ptr<T, std::function<void(T *)>>(blas.allocate(e.allocation()),
                                                                [&blas](T *p) { blas.destroy(p); });
        };
        auto z_ = make(), w_ = make(), before_ = make();
        T   *z = z_.get(), *w = w_.get(), *before = before_.get();

        // r = b_k q_k, z = D^-1 r with q_k^T D^-1 q_k = 1.
        double    a[MAX_STEPS], b[MAX_STEPS], scale = 0;
        int       n    = 0;
        const int last = std::min(steps, MAX_STEPS);
        e.apply(D_inv, r, z, false);
        double beta = std::sqrt(double(e.dot(r, z)));
        if (!(beta > 0) || !std::isfinite(beta)) return {};
        while (n < last) {
            blas.scal(e.size(), T(1 / beta), r);
            blas.scal(e.size(), T(1 / beta), z);
            e.apply(A, z, w, false);
            a[n] = double(e.dot(z, w));
            if (n > 0) e.axpby(T(-beta), before, T(1), w);
            e.axpby(T(-a[n]), r, T(1), w);
            std::swap(before, r);
            std::swap(r, w);
            e.apply(D_inv, r, z, false);
            const double square = double(e.dot(r, z));
            if (!std::isfinite(a[n]) || !std::isfinite(square)) return {};
            scale = std::max(scale, std::abs(a[n]) + beta * (n > 0));
            beta  = std::sqrt(std::max(square, 0.));
            b[n]  = beta;
            ++n;
            // The start's invariant space is exhausted: its largest eigenvalue is exact.
            if (!(beta > 100 * double(std::numeric_limits<T>::epsilon()) * scale)) {
                b[n - 1] = 0;
                break;
            }
        }
        return tridiagonal_max_eigen_value(a, b, n);
    }

}  // namespace sfem

#endif  // SFEM_LANCZOS_MAX_EIGEN_VALUE_HPP
