#ifndef SFEM_NEAR_NULL_SPACE_HPP
#define SFEM_NEAR_NULL_SPACE_HPP

#include <cmath>

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

namespace sfem {

    class AMGHalo;

    /// The modes of a NearNullSpace as a loop or a kernel reads them.
    struct Modes {
        const geom_t *const *points{nullptr};
        const mask_t        *held{nullptr};
        const real_t        *stored{nullptr};
        double               center[3]{0, 0, 0};

        /// v[component * M + mode] at node i.
        template <int B, int M>
        SFEM_HOST_DEVICE void at(const ptrdiff_t i, double (&v)[B * M]) const {
            if (stored) {
                for (int e = 0; e < B * M; ++e) v[e] = stored[i * B * M + e];
                return;
            }
            for (int e = 0; e < B * M; ++e) v[e] = 0;
            for (int d = 0; d < B; ++d) v[d * M + d] = 1;
            // Rotations of the plane (a, b).
            for (int r = 0; r < M - B; ++r) {
                const int a = r, b = (r + 1) % B;
                v[a * M + B + r] = -(double(points[b][i]) - center[b]);
                v[b * M + B + r] = double(points[a][i]) - center[a];
            }
            if (!held) return;
            constexpr int BITS = 8 * sizeof(mask_t);
            for (int d = 0; d < B; ++d) {
                const ptrdiff_t dof = i * B + d;
                if (!((held[dof / BITS] >> (dof % BITS)) & 1)) continue;
                for (int m = 0; m < M; ++m) v[d * M + m] = 0;
            }
        }
    };

    /// The vectors a matrix maps to nearly zero: the constant for a scalar, the rigid body modes for a
    /// displacement (3 in 2D, 6 in 3D), zero at the held dofs. Those of a mesh are evaluated from its
    /// coordinates where they are read; a coarse level stores a block for each of its nodes.
    struct NearNullSpace {
        int                    modes{1};
        SharedBuffer<geom_t *> points;  ///< null for a scalar
        double                 center[3]{0, 0, 0};
        SharedBuffer<mask_t>   held;    ///< a bit per dof; null: none is
        SharedBuffer<real_t>   stored;  ///< [node][component][mode], of a coarse level

        Modes view() const {
            Modes ret;
            if (stored) {
                ret.stored = stored->data();
                return ret;
            }
            if (points) ret.points = points->data();
            if (held) ret.held = held->data();
            for (int d = 0; d < 3; ++d) ret.center[d] = center[d];
            return ret;
        }
    };

    /// Of a field of `components` on nodes at `points` (on the host; not read for a scalar); with `halo` of a field over
    /// the ranks.
    NearNullSpace near_null_space(const int                     components,
                                  const SharedBuffer<geom_t *> &points,
                                  const SharedBuffer<mask_t>   &held = nullptr,
                                  const AMGHalo *const          halo = nullptr);

    /// All of it, [node][component][mode], for a small level on the host.
    SharedBuffer<double> evaluate(const NearNullSpace &space, const ptrdiff_t n_nodes, const int components);

    /// The same on the host.
    NearNullSpace copy_to_host(const NearNullSpace &space);

    /// G = V^T V (upper triangle) of the M modes V on an aggregate: R (upper triangular, row by row) and its
    /// inverse U with V = (V U) R and V U orthonormal. A mode that depends on those before it on the
    /// aggregate has a zero column in U and a zero row in R.
    template <int M>
    SFEM_HOST_DEVICE inline void orthonormal_factor(const double (&G)[M * M],
                                                    const double tolerance,
                                                    double (&R)[M * M],
                                                    double (&U)[M * M]) {
        bool used[M];
        for (int e = 0; e < M * M; ++e) R[e] = U[e] = 0;
        for (int q = 0; q < M; ++q) {
            double left = G[q * M + q];
            for (int p = 0; p < q; ++p) {
                if (!used[p]) continue;
                double sum = G[p * M + q];
                for (int k = 0; k < p; ++k) sum -= R[k * M + p] * R[k * M + q];
                R[p * M + q] = sum / R[p * M + p];
                left -= R[p * M + q] * R[p * M + q];
            }
            used[q] = left > tolerance * G[q * M + q] && left > 0;
            if (!used[q]) continue;
            R[q * M + q] = std::sqrt(left);
            // Column q of the inverse.
            U[q * M + q] = 1 / R[q * M + q];
            for (int p = 0; p < q; ++p) {
                double sum = 0;
                for (int k = p; k < q; ++k) sum += U[p * M + k] * R[k * M + q];
                U[p * M + q] = -sum * U[q * M + q];
            }
        }
    }

    /// Of the squared length of a mode on an aggregate, what the modes before it must leave of it.
    constexpr double DEPENDENT_MODE = 1e-10;

}  // namespace sfem

#endif  // SFEM_NEAR_NULL_SPACE_HPP
