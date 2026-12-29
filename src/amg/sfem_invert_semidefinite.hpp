#ifndef SFEM_INVERT_SEMIDEFINITE_HPP
#define SFEM_INVERT_SEMIDEFINITE_HPP

#include "sfem_base.hpp"

namespace sfem {

    /// The inverse of a symmetric positive semidefinite n x n matrix `a`, n up to 12 (Gauss-Jordan on the
    /// diagonal pivots; `a` is overwritten), zero in the rows and columns whose pivot vanishes.
    template <typename T>
    SFEM_HOST_DEVICE inline void invert_semidefinite(const int n, double *const a, T *const inverse) {
        double scale[12];
        bool   used[12];
        for (int k = 0; k < n; ++k) scale[k] = a[k * n + k];
        for (int k = 0; k < n; ++k) {
            const double pivot = a[k * n + k];
            used[k]            = pivot > 1e-6 * scale[k] && pivot > 0;
            if (!used[k]) continue;
            const double by = 1 / pivot;
            for (int j = 0; j < n; ++j) a[k * n + j] *= by;
            a[k * n + k] = by;
            for (int i = 0; i < n; ++i) {
                if (i == k) continue;
                const double f = a[i * n + k];
                for (int j = 0; j < n; ++j) {
                    if (j != k) a[i * n + j] -= f * a[k * n + j];
                }
                a[i * n + k] = -f * by;
            }
        }
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                inverse[i * n + j] = used[i] && used[j] ? T(0.5 * (a[i * n + j] + a[j * n + i])) : T(0);
            }
        }
    }

}  // namespace sfem

#endif  // SFEM_INVERT_SEMIDEFINITE_HPP
