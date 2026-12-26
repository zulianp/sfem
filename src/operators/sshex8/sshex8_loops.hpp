#ifndef SSHEX8_LOOPS_HPP
#define SSHEX8_LOOPS_HPP

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "hex8_inline_cpu.hpp"
#include "line_quadrature.hpp"
#include "packed_elements.hpp"
#include "sfem_base.hpp"
#include "sfem_defs.hpp"
#include "sshex8.hpp"

// What the refined HEX8 operators share: the macro element a thread works on, its nodal values, and
// the quadrature points of its micro elements. The functions named _team are called by every thread
// of a region.

/// The nodes of a thread's macro element
struct SSHex8Nodes {
    const int nxe;
    int       corners[8];  // in HEX8's order
    idx_t    *ev;

    explicit SSHex8Nodes(const int level)
        : nxe(sshex8_nxe(level)),
          corners{// Bottom
                  sshex8_lidx(level, 0, 0, 0),
                  sshex8_lidx(level, level, 0, 0),
                  sshex8_lidx(level, level, level, 0),
                  sshex8_lidx(level, 0, level, 0),
                  // Top
                  sshex8_lidx(level, 0, 0, level),
                  sshex8_lidx(level, level, 0, level),
                  sshex8_lidx(level, level, level, level),
                  sshex8_lidx(level, 0, level, level)},
          ev((idx_t *)malloc(nxe * sizeof(idx_t))) {}
    ~SSHex8Nodes() { free(ev); }
    SSHex8Nodes(const SSHex8Nodes &)            = delete;
    SSHex8Nodes &operator=(const SSHex8Nodes &) = delete;

    SFEM_INLINE void gather(idx_t **const SFEM_RESTRICT elements, const ptrdiff_t e) {
        const int                  n    = nxe;
        idx_t *const SFEM_RESTRICT node = ev;
        for (int d = 0; d < n; d++) {
            node[d] = elements[d][e];
        }
    }

    SFEM_INLINE void coordinates(geom_t **const SFEM_RESTRICT  points,
                                 scalar_t *const SFEM_RESTRICT x,
                                 scalar_t *const SFEM_RESTRICT y,
                                 scalar_t *const SFEM_RESTRICT z) const {
        for (int d = 0; d < 8; d++) {
            x[d] = points[0][ev[corners[d]]];
            y[d] = points[1][ev[corners[d]]];
            z[d] = points[2][ev[corners[d]]];
        }
    }
};

/// N values at every node of a thread's macro element. The loops copy the pointers and the size: read
/// from the object they are loaded again after every write and atomic.
template <typename T, int N>
struct SSHex8Values {
    const int nxe;
    T        *data[N];

    explicit SSHex8Values(const int level) : nxe(sshex8_nxe(level)) {
        for (int c = 0; c < N; c++) {
            data[c] = (T *)malloc(nxe * sizeof(T));
        }
    }
    ~SSHex8Values() {
        for (int c = 0; c < N; c++) {
            free(data[c]);
        }
    }
    SSHex8Values(const SSHex8Values &)            = delete;
    SSHex8Values &operator=(const SSHex8Values &) = delete;

    /// The N vectors `in` at the element's nodes
    template <typename... In>
    SFEM_INLINE void gather(const SSHex8Nodes &nodes, const ptrdiff_t stride, const In *const... in) {
        static_assert(sizeof...(In) == N);
        const int          n    = nxe;
        const idx_t *const node = nodes.ev;
        T                 *to[N];
        for (int c = 0; c < N; c++) {
            to[c] = data[c];
        }
        for (int d = 0; d < n; d++) {
            const ptrdiff_t idx = node[d] * stride;
            int             c   = 0;
            ((to[c++][d] = in[idx]), ...);
        }
    }

    SFEM_INLINE void clear() {
        for (int c = 0; c < N; c++) {
            memset(data[c], 0, nxe * sizeof(T));
        }
    }

    /// Adds the values to the N vectors `out`
    template <typename... Out>
    SFEM_INLINE void scatter(const SSHex8Nodes &nodes, const ptrdiff_t stride, Out *const... out) const {
        static_assert(sizeof...(Out) == N);
        const int          n    = nxe;
        const idx_t *const node = nodes.ev;
        const T           *from[N];
        for (int c = 0; c < N; c++) {
            from[c] = data[c];
        }
        for (int d = 0; d < n; d++) {
            const ptrdiff_t idx = node[d] * stride;
            int             c   = 0;
            (add(out[idx], from[c++][d]), ...);
        }
    }

    /// The values of the micro element with nodes `lev`: the first of its 8 nodes, then the second
    SFEM_INLINE void gather_micro(const int *const SFEM_RESTRICT lev, scalar_t *const SFEM_RESTRICT element) const {
        for (int d = 0; d < 8; d++) {
            for (int c = 0; c < N; c++) {
                element[c * 8 + d] = data[c][lev[d]];
            }
        }
    }

    SFEM_INLINE void add_micro(const int *const SFEM_RESTRICT lev, const accumulator_t *const SFEM_RESTRICT element) {
        for (int d = 0; d < 8; d++) {
            for (int c = 0; c < N; c++) {
                data[c][lev[d]] += element[c * 8 + d];
            }
        }
    }

private:
    static SFEM_INLINE void add(real_t &out, const T value) {
#pragma omp atomic update
        out += value;
    }
};

/// kernel(adjugate, determinant, qx, qy, qz, qw) at the quadrature points of the micro element
/// (xi, yi, zi): the micro element's Jacobian there, from the macro element's corners x, y, z.
template <typename Kernel>
static SFEM_INLINE void sshex8_at_micro_points(const scalar_t                      h,
                                               const scalar_t *const SFEM_RESTRICT x,
                                               const scalar_t *const SFEM_RESTRICT y,
                                               const scalar_t *const SFEM_RESTRICT z,
                                               const int                           xi,
                                               const int                           yi,
                                               const int                           zi,
                                               const int                           n_qp,
                                               const scalar_t *const SFEM_RESTRICT qx,
                                               const scalar_t *const SFEM_RESTRICT qw,
                                               const Kernel                       &kernel) {
    scalar_t adjugate[9];
    scalar_t determinant = 0;
    scalar_t sub_adjugate[9];
    scalar_t sub_determinant;
    for (int kz = 0; kz < n_qp; kz++) {
        for (int ky = 0; ky < n_qp; ky++) {
            for (int kx = 0; kx < n_qp; kx++) {
                hex8_adjugate_and_det(
                        x, y, z, (xi + qx[kx]) * h, (yi + qx[ky]) * h, (zi + qx[kz]) * h, adjugate, &determinant);
                assert(determinant == determinant);
                assert(determinant != 0);

                hex8_sub_adj_0(adjugate, determinant, h, sub_adjugate, &sub_determinant);
                kernel(sub_adjugate, sub_determinant, qx[kx], qx[ky], qx[kz], qw[kx] * qw[ky] * qw[kz]);
            }
        }
    }
}

/// The micro elements' Jacobian where the macro element's is taken constant, from its centre
static SFEM_INLINE void sshex8_affine_micro_jacobian(const int                           level,
                                                     const scalar_t *const SFEM_RESTRICT x,
                                                     const scalar_t *const SFEM_RESTRICT y,
                                                     const scalar_t *const SFEM_RESTRICT z,
                                                     scalar_t *const SFEM_RESTRICT       sub_adjugate,
                                                     scalar_t *const SFEM_RESTRICT       sub_determinant) {
    scalar_t adjugate[9];
    scalar_t determinant;
    hex8_adjugate_and_det(x, y, z, 0.5, 0.5, 0.5, adjugate, &determinant);
    hex8_sub_adj_0(adjugate, determinant, (scalar_t)1. / level, sub_adjugate, sub_determinant);
}

/// out += A in with one symmetric 24 x 24 matrix per macro element for all its micro elements:
/// matrix(e, nodes, work) returns it, computed in work or stored.
template <typename Matrix>
static int sshex8_symmetric_matrix_apply_team(const int                         level,
                                              const ptrdiff_t                   nelements,
                                              const ptrdiff_t                   stride,
                                              idx_t **const SFEM_RESTRICT       elements,
                                              const ptrdiff_t                   in_stride,
                                              const real_t *const SFEM_RESTRICT inx,
                                              const real_t *const SFEM_RESTRICT iny,
                                              const real_t *const SFEM_RESTRICT inz,
                                              const ptrdiff_t                   out_stride,
                                              real_t *const SFEM_RESTRICT       outx,
                                              real_t *const SFEM_RESTRICT       outy,
                                              real_t *const SFEM_RESTRICT       outz,
                                              const Matrix                     &matrix) {
    SSHex8Nodes                    nodes(level);
    SSHex8Values<scalar_t, 3>      ein(level);
    SSHex8Values<accumulator_t, 3> v(level);
    scalar_t                       work[24 * 24];

#ifdef SFEM_ENABLE_BLAS
    const int txe = sshex8_txe(level);
    scalar_t *X   = (scalar_t *)malloc(txe * 24 * sizeof(scalar_t));
    scalar_t *Y   = (scalar_t *)malloc(txe * 24 * sizeof(scalar_t));
#endif

#pragma omp for
    for (ptrdiff_t e = 0; e < nelements; ++e) {
        nodes.gather(elements, e * stride);
        ein.gather(nodes, in_stride, inx, iny, inz);
        v.clear();

        const scalar_t *const SFEM_RESTRICT element_matrix = matrix(e, nodes, work);

#ifdef SFEM_ENABLE_BLAS
        sshex8_SoA_pack_elements(level, ein.data, X);
        packed_elements_matmul_sym(24, txe, 24, element_matrix, X, Y);
        sshex8_SoA_unpack_add_elements(level, Y, v.data);
#else
        sshex8_micro_elements(level, [&](const int, const int, const int, const int *const SFEM_RESTRICT lev) {
            scalar_t      element_in[24];
            accumulator_t element_out[24] = {0};
            ein.gather_micro(lev, element_in);

            for (int i = 0; i < 24; i++) {
                const scalar_t *const SFEM_RESTRICT col = &element_matrix[i * 24];
                const scalar_t                      ui  = element_in[i];
#pragma omp simd
                for (int j = 0; j < 24; j++) {
                    element_out[j] += ui * col[j];
                }
            }

            v.add_micro(lev, element_out);
        });
#endif

        v.scatter(nodes, out_stride, outx, outy, outz);
    }

#ifdef SFEM_ENABLE_BLAS
    free(X);
    free(Y);
#endif
    return SFEM_SUCCESS;
}

/// out[s] += the energy at u + steps[s] inc, 1e10 where it is not a number:
/// energy(adjugate, determinant, qx, qy, qz, qw, ux, uy, uz, &sum) adds a quadrature point's.
template <typename Energy>
static int sshex8_objective_steps(const int                         level,
                                  const ptrdiff_t                   nelements,
                                  const ptrdiff_t                   stride,
                                  idx_t **const SFEM_RESTRICT       elements,
                                  geom_t **const SFEM_RESTRICT      points,
                                  const ptrdiff_t                   u_stride,
                                  const real_t *const SFEM_RESTRICT ux,
                                  const real_t *const SFEM_RESTRICT uy,
                                  const real_t *const SFEM_RESTRICT uz,
                                  const ptrdiff_t                   inc_stride,
                                  const real_t *const SFEM_RESTRICT incx,
                                  const real_t *const SFEM_RESTRICT incy,
                                  const real_t *const SFEM_RESTRICT incz,
                                  const int                         nsteps,
                                  const real_t *const SFEM_RESTRICT steps,
                                  real_t *const SFEM_RESTRICT       out,
                                  const Energy                     &energy) {
    const scalar_t h = 1. / level;

#pragma omp parallel
    {
        SSHex8Nodes               nodes(level);
        SSHex8Values<scalar_t, 3> eu(level);
        SSHex8Values<scalar_t, 3> einc(level);
        scalar_t                 *out_local = (scalar_t *)calloc(nsteps, sizeof(scalar_t));

        scalar_t x[8];
        scalar_t y[8];
        scalar_t z[8];

#pragma omp for
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            nodes.gather(elements, e * stride);
            nodes.coordinates(points, x, y, z);
            eu.gather(nodes, u_stride, ux, uy, uz);
            einc.gather(nodes, inc_stride, incx, incy, incz);

            sshex8_micro_elements(level, [&](const int xi, const int yi, const int zi, const int *const SFEM_RESTRICT lev) {
                scalar_t element_u[24];
                scalar_t element_inc[24];
                scalar_t element_moved[24];
                eu.gather_micro(lev, element_u);
                einc.gather_micro(lev, element_inc);

                for (int s = 0; s < nsteps; s++) {
                    for (int d = 0; d < 24; d++) {
                        element_moved[d] = element_u[d] + element_inc[d] * steps[s];
                    }

                    sshex8_at_micro_points(h,
                                           x,
                                           y,
                                           z,
                                           xi,
                                           yi,
                                           zi,
                                           line_q2_n,
                                           line_q2_x,
                                           line_q2_w,
                                           [&](const scalar_t *const SFEM_RESTRICT adjugate,
                                               const scalar_t                      determinant,
                                               const scalar_t                      qx,
                                               const scalar_t                      qy,
                                               const scalar_t                      qz,
                                               const scalar_t                      qw) {
                                               energy(adjugate,
                                                      determinant,
                                                      qx,
                                                      qy,
                                                      qz,
                                                      qw,
                                                      &element_moved[0],
                                                      &element_moved[8],
                                                      &element_moved[16],
                                                      &out_local[s]);
                                           });
                }
            });
        }

        for (int s = 0; s < nsteps; s++) {
#pragma omp atomic update
            out[s] += out_local[s];
        }

        free(out_local);
    }

    for (int s = 0; s < nsteps; s++) {
        if (isnan(out[s])) {
            out[s] = 1e10;
        }
    }

    return SFEM_SUCCESS;
}

#endif  // SSHEX8_LOOPS_HPP
