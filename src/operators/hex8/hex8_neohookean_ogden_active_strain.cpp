#include "hex8_neohookean_ogden_active_strain.hpp"

#include <assert.h>
#include <math.h>
#include <stdio.h>



#include "sfem_macros.hpp"
#include "sfem_vec.hpp"
#include "sfem_sortreduce.hpp"

#include "generic_hyperelasticity.hpp"
#include "hex8_hyperelasticity_inline.hpp"

#include "hex8_neohookean_ogden_active_strain_local.hpp"
#include "hex8_partial_assembly_neohookean_ogden_active_strain_inline.hpp"

int hex8_neohookean_ogden_active_strain_objective(const ptrdiff_t                    nelements,
                                                  const ptrdiff_t                    stride,
                                                  const ptrdiff_t                    /*nnodes*/,
                                                  idx_t **const SFEM_RESTRICT        elements,
                                                  geom_t **const SFEM_RESTRICT       points,
                                                  const real_t                       mu,
                                                  const real_t                       lambda,
                                                  const ptrdiff_t                    Fa_stride,
                                                  const real_t **const SFEM_RESTRICT Fa,
                                                  const ptrdiff_t                    u_stride,
                                                  const real_t *const SFEM_RESTRICT  ux,
                                                  const real_t *const SFEM_RESTRICT  uy,
                                                  const real_t *const SFEM_RESTRICT  uz,
                                                  const int                          is_element_wise,
                                                  real_t *const SFEM_RESTRICT        out) {
    return sfem::Hyperelasticity3::objective<8>(
            [=](const ptrdiff_t       i,
                const scalar_t *const lx,
                const scalar_t *const ly,
                const scalar_t *const lz,
                const scalar_t *const eux,
                const scalar_t *const euy,
                const scalar_t *const euz,
                scalar_t *const       value) {
                const Hex8ActiveStrain Fa_e(Fa, i * Fa_stride);
                hex8_neohookean_ogden_active_strain_objective_integral(
                        lx, ly, lz, line_q2_n, line_q2_x, line_q2_w, mu, lambda, Fa_e.inv, Fa_e.J, eux, euy, euz, value);
            },
            nelements,
            stride,
            elements,
            points,
            u_stride,
            ux,
            uy,
            uz,
            is_element_wise,
            out);
}

int hex8_neohookean_ogden_active_strain_objective_steps(const ptrdiff_t                    nelements,
                                                        const ptrdiff_t                    stride,
                                                        const ptrdiff_t                    /*nnodes*/,
                                                        idx_t **const SFEM_RESTRICT        elements,
                                                        geom_t **const SFEM_RESTRICT       points,
                                                        const real_t                       mu,
                                                        const real_t                       lambda,
                                                        const ptrdiff_t                    Fa_stride,
                                                        const real_t **const SFEM_RESTRICT Fa,
                                                        const ptrdiff_t                    u_stride,
                                                        const real_t *const SFEM_RESTRICT  ux,
                                                        const real_t *const SFEM_RESTRICT  uy,
                                                        const real_t *const SFEM_RESTRICT  uz,
                                                        const ptrdiff_t                    inc_stride,
                                                        const real_t *const SFEM_RESTRICT  incx,
                                                        const real_t *const SFEM_RESTRICT  incy,
                                                        const real_t *const SFEM_RESTRICT  incz,
                                                        const int                          nsteps,
                                                        const real_t *const                steps,
                                                        real_t *const SFEM_RESTRICT        out) {
    return sfem::Hyperelasticity3::objective_steps<8>(
            [=](const ptrdiff_t       i,
                const scalar_t *const lx,
                const scalar_t *const ly,
                const scalar_t *const lz,
                const scalar_t *const eux,
                const scalar_t *const euy,
                const scalar_t *const euz,
                const scalar_t *const eincx,
                const scalar_t *const eincy,
                const scalar_t *const eincz,
                const int,
                const real_t *const,
                scalar_t *const values) {
                const Hex8ActiveStrain Fa_e(Fa, i * Fa_stride);
                hex8_neohookean_ogden_active_strain_objective_steps_integral(lx,
                                                                             ly,
                                                                             lz,
                                                                             line_q2_n,
                                                                             line_q2_x,
                                                                             line_q2_w,
                                                                             mu,
                                                                             lambda,
                                                                             Fa_e.inv,
                                                                             Fa_e.J,
                                                                             eux,
                                                                             euy,
                                                                             euz,
                                                                             eincx,
                                                                             eincy,
                                                                             eincz,
                                                                             nsteps,
                                                                             steps,
                                                                             values);
            },
            nelements,
            stride,
            elements,
            points,
            u_stride,
            ux,
            uy,
            uz,
            inc_stride,
            incx,
            incy,
            incz,
            nsteps,
            steps,
            out);
}

int hex8_neohookean_ogden_active_strain_gradient(const ptrdiff_t                    nelements,
                                                 const ptrdiff_t                    stride,
                                                 const ptrdiff_t                    /*nnodes*/,
                                                 idx_t **const SFEM_RESTRICT        elements,
                                                 geom_t **const SFEM_RESTRICT       points,
                                                 const real_t                       mu,
                                                 const real_t                       lambda,
                                                 const ptrdiff_t                    Fa_stride,
                                                 const real_t **const SFEM_RESTRICT Fa,
                                                 const ptrdiff_t                    u_stride,
                                                 const real_t *const SFEM_RESTRICT  ux,
                                                 const real_t *const SFEM_RESTRICT  uy,
                                                 const real_t *const SFEM_RESTRICT  uz,
                                                 const ptrdiff_t                    out_stride,
                                                 real_t *const SFEM_RESTRICT        outx,
                                                 real_t *const SFEM_RESTRICT        outy,
                                                 real_t *const SFEM_RESTRICT        outz) {
    return sfem::Hyperelasticity3::gradient<8>(
            [=](const ptrdiff_t       i,
                const scalar_t *const lx,
                const scalar_t *const ly,
                const scalar_t *const lz,
                const scalar_t *const eux,
                const scalar_t *const euy,
                const scalar_t *const euz,
                accumulator_t *const  ex,
                accumulator_t *const  ey,
                accumulator_t *const  ez) {
                const Hex8ActiveStrain Fa_e(Fa, i * Fa_stride);
                hex8_at_gauss_points(
                        lx,
                        ly,
                        lz,
                        [&](const scalar_t *const adjugate,
                            const scalar_t        det,
                            const scalar_t        qx,
                            const scalar_t        qy,
                            const scalar_t        qz,
                            const scalar_t        qw) {
                            hex8_neohookean_ogden_active_strain_grad(
                                    adjugate, det, qx, qy, qz, qw, mu, lambda, Fa_e.inv, Fa_e.J, eux, euy, euz, ex, ey, ez);
                        });
            },
            nelements,
            stride,
            elements,
            points,
            u_stride,
            ux,
            uy,
            uz,
            out_stride,
            outx,
            outy,
            outz);
}

int hex8_neohookean_ogden_active_strain_apply_team(const ptrdiff_t                    nelements,
                                              const ptrdiff_t                    stride,
                                              idx_t **const SFEM_RESTRICT        elements,
                                              geom_t **const SFEM_RESTRICT       points,
                                              const real_t                       mu,
                                              const real_t                       lambda,
                                              const ptrdiff_t                    Fa_stride,
                                              const real_t **const               Fa,
                                              const ptrdiff_t                    u_stride,
                                              const real_t *const SFEM_RESTRICT  ux,
                                              const real_t *const SFEM_RESTRICT  uy,
                                              const real_t *const SFEM_RESTRICT  uz,
                                              const ptrdiff_t                    h_stride,
                                              const real_t *const SFEM_RESTRICT  hx,
                                              const real_t *const SFEM_RESTRICT  hy,
                                              const real_t *const SFEM_RESTRICT  hz,
                                              const ptrdiff_t                    out_stride,
                                              real_t *const SFEM_RESTRICT        outx,
                                              real_t *const SFEM_RESTRICT        outy,
                                              real_t *const SFEM_RESTRICT        outz) {
    const geom_t *const x = points[0];
    const geom_t *const y = points[1];
    const geom_t *const z = points[2];

    static const int       n_qp = line_q2_n;
    static const scalar_t *qx   = line_q2_x;
    static const scalar_t *qw   = line_q2_w;

#pragma omp for
    for (ptrdiff_t i = 0; i < nelements; ++i) {
        scalar_t element_matrix[(3 * 8) * (3 * 8)] = {0};
        idx_t    ev[8];

        scalar_t lx[8];
        scalar_t ly[8];
        scalar_t lz[8];

        scalar_t edispx[8];
        scalar_t edispy[8];
        scalar_t edispz[8];

        scalar_t element_h[3 * 8];
        accumulator_t eout[3 * 8] = {0};

        scalar_t *const element_hx = &element_h[0 * 8];
        scalar_t *const element_hy = &element_h[1 * 8];
        scalar_t *const element_hz = &element_h[2 * 8];

        accumulator_t *const eoutx = &eout[0 * 8];
        accumulator_t *const eouty = &eout[1 * 8];
        accumulator_t *const eoutz = &eout[2 * 8];

        for (int v = 0; v < 8; ++v) {
            ev[v] = elements[v][i * stride];
        }

        for (int v = 0; v < 8; ++v) {
            lx[v] = x[ev[v]];
            ly[v] = y[ev[v]];
            lz[v] = z[ev[v]];
        }

        for (int v = 0; v < 8; ++v) {
            const ptrdiff_t uidx = ev[v] * u_stride;
            edispx[v]            = ux[uidx];
            edispy[v]            = uy[uidx];
            edispz[v]            = uz[uidx];

            const ptrdiff_t hidx = ev[v] * h_stride;
            element_hx[v]        = hx[hidx];
            element_hy[v]        = hy[hidx];
            element_hz[v]        = hz[hidx];
        }

        const Hex8ActiveStrain Fa_e(Fa, i * Fa_stride);

        scalar_t jacobian_adjugate[9];
        scalar_t jacobian_determinant;

        for (int kz = 0; kz < n_qp; kz++) {
            for (int ky = 0; ky < n_qp; ky++) {
                for (int kx = 0; kx < n_qp; kx++) {
                    hex8_adjugate_and_det(lx, ly, lz, qx[kx], qx[ky], qx[kz], jacobian_adjugate, &jacobian_determinant);

                    hex8_neohookean_ogden_active_strain_hessian(jacobian_adjugate,
                                                                jacobian_determinant,
                                                                qx[kx],
                                                                qx[ky],
                                                                qx[kz],
                                                                qw[kx] * qw[ky] * qw[kz],
                                                                mu,
                                                                lambda,
                                                                Fa_e.inv,
                                                                Fa_e.J,
                                                                edispx,
                                                                edispy,
                                                                edispz,
                                                                element_matrix);
                }
            }
        }

        for (int row = 0; row < 3 * 8; ++row) {
            const scalar_t *const element_row = &element_matrix[row * (3 * 8)];
            for (int col = 0; col < 3 * 8; ++col) {
                eout[row] += element_row[col] * element_h[col];
            }
        }

        for (int edof_i = 0; edof_i < 8; ++edof_i) {
            const ptrdiff_t idx = ev[edof_i] * out_stride;

#pragma omp atomic update
            outx[idx] += eoutx[edof_i];

#pragma omp atomic update
            outy[idx] += eouty[edof_i];

#pragma omp atomic update
            outz[idx] += eoutz[edof_i];
        }
    }

    return SFEM_SUCCESS;
}

// The plain entry point: one region around hex8_neohookean_ogden_active_strain_apply_team.
int hex8_neohookean_ogden_active_strain_apply(const ptrdiff_t                    nelements,
                                              const ptrdiff_t                    stride,
                                              idx_t **const SFEM_RESTRICT        elements,
                                              geom_t **const SFEM_RESTRICT       points,
                                              const real_t                       mu,
                                              const real_t                       lambda,
                                              const ptrdiff_t                    Fa_stride,
                                              const real_t **const               Fa,
                                              const ptrdiff_t                    u_stride,
                                              const real_t *const SFEM_RESTRICT  ux,
                                              const real_t *const SFEM_RESTRICT  uy,
                                              const real_t *const SFEM_RESTRICT  uz,
                                              const ptrdiff_t                    h_stride,
                                              const real_t *const SFEM_RESTRICT  hx,
                                              const real_t *const SFEM_RESTRICT  hy,
                                              const real_t *const SFEM_RESTRICT  hz,
                                              const ptrdiff_t                    out_stride,
                                              real_t *const SFEM_RESTRICT        outx,
                                              real_t *const SFEM_RESTRICT        outy,
                                              real_t *const SFEM_RESTRICT        outz) {
    int ret = SFEM_SUCCESS;
#pragma omp parallel
    {
        const int err = hex8_neohookean_ogden_active_strain_apply_team(nelements, stride, elements, points, mu, lambda, Fa_stride, Fa, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}


int hex8_neohookean_ogden_active_strain_hessian_partial_assembly(const ptrdiff_t                      nelements,
                                                                 const ptrdiff_t                      stride,
                                                                 idx_t **const SFEM_RESTRICT          elements,
                                                                 geom_t **const SFEM_RESTRICT         points,
                                                                 const real_t                         mu,
                                                                 const real_t                         lambda,
                                                                 const ptrdiff_t                      Fa_stride,
                                                                 const real_t **const SFEM_RESTRICT   Fa,
                                                                 const ptrdiff_t                      u_stride,
                                                                 const real_t *const SFEM_RESTRICT    ux,
                                                                 const real_t *const SFEM_RESTRICT    uy,
                                                                 const real_t *const SFEM_RESTRICT    uz,
                                                                 metric_tensor_t *const SFEM_RESTRICT partial_assembly) {
    return sfem::Hyperelasticity3::hessian_partial_assembly<8, HEX8_S_IKMN_SIZE>(
            [=](const ptrdiff_t        i,
                const scalar_t *const  lx,
                const scalar_t *const  ly,
                const scalar_t *const  lz,
                const scalar_t *const  eux,
                const scalar_t *const  euy,
                const scalar_t *const  euz,
                metric_tensor_t *const out) {
                const Hex8ActiveStrain Fa_e(Fa, i * Fa_stride);
                scalar_t               S_ikmn[HEX8_S_IKMN_SIZE] = {0};
                hex8_at_gauss_points(lx,
                                     ly,
                                     lz,
                                     [&](const scalar_t *const adjugate,
                                         const scalar_t        det,
                                         const scalar_t        qx,
                                         const scalar_t        qy,
                                         const scalar_t        qz,
                                         const scalar_t        qw) {
                                         scalar_t F[9] = {0};
                                         hex8_F(adjugate, det, qx, qy, qz, eux, euy, euz, F);
                                         hex8_S_ikmn_neohookean_ogden_active_strain_add(
                                                 adjugate, det, qx, qy, qz, qw, F, mu, lambda, Fa_e.inv, Fa_e.J, S_ikmn);
                                     });
                for (int k = 0; k < HEX8_S_IKMN_SIZE; k++) {
                    assert(S_ikmn[k] == S_ikmn[k]);
                    out[k] = S_ikmn[k];
                }
            },
            nelements,
            stride,
            elements,
            points,
            u_stride,
            ux,
            uy,
            uz,
            partial_assembly);
}

int hex8_neohookean_ogden_active_strain_partial_assembly_apply_team(const ptrdiff_t                            nelements,
                                                               const ptrdiff_t                            stride,
                                                               idx_t **const SFEM_RESTRICT                elements,
                                                               const metric_tensor_t *const SFEM_RESTRICT partial_assembly,
                                                               const ptrdiff_t                            h_stride,
                                                               const real_t *const                        hx,
                                                               const real_t *const                        hy,
                                                               const real_t *const                        hz,
                                                               const ptrdiff_t                            out_stride,
                                                               real_t *const                              outx,
                                                               real_t *const                              outy,
                                                               real_t *const                              outz) {
    return sfem::Hyperelasticity3::partial_assembly_apply_team<8, HEX8_S_IKMN_SIZE>(
            Hex8SdotHdotG{}, nelements, stride, elements, partial_assembly, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
}

// The plain entry point: one region around hex8_neohookean_ogden_active_strain_partial_assembly_apply_team.
int hex8_neohookean_ogden_active_strain_partial_assembly_apply(const ptrdiff_t                            nelements,
                                                               const ptrdiff_t                            stride,
                                                               idx_t **const SFEM_RESTRICT                elements,
                                                               const metric_tensor_t *const SFEM_RESTRICT partial_assembly,
                                                               const ptrdiff_t                            h_stride,
                                                               const real_t *const                        hx,
                                                               const real_t *const                        hy,
                                                               const real_t *const                        hz,
                                                               const ptrdiff_t                            out_stride,
                                                               real_t *const                              outx,
                                                               real_t *const                              outy,
                                                               real_t *const                              outz) {
    int ret = SFEM_SUCCESS;
#pragma omp parallel
    {
        const int err = hex8_neohookean_ogden_active_strain_partial_assembly_apply_team(nelements, stride, elements, partial_assembly, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}


int hex8_neohookean_ogden_active_strain_elasticity_diag(const ptrdiff_t                   nelements,
                                                        const ptrdiff_t                   stride,
                                                        const ptrdiff_t                   /*nnodes*/,
                                                        idx_t **const SFEM_RESTRICT       elements,
                                                        geom_t **const SFEM_RESTRICT      points,
                                                        const real_t                      mu,
                                                        const real_t                      lambda,
                                                        const ptrdiff_t                   Fa_stride,
                                                        const real_t **const              Fa,
                                                        const ptrdiff_t                   u_stride,
                                                        const real_t *const SFEM_RESTRICT ux,
                                                        const real_t *const SFEM_RESTRICT uy,
                                                        const real_t *const SFEM_RESTRICT uz,
                                                        const ptrdiff_t                   out_stride,
                                                        real_t *const SFEM_RESTRICT       outx,
                                                        real_t *const SFEM_RESTRICT       outy,
                                                        real_t *const SFEM_RESTRICT       outz) {
    return sfem::Hyperelasticity3::gradient<8>(
            [=](const ptrdiff_t       i,
                const scalar_t *const lx,
                const scalar_t *const ly,
                const scalar_t *const lz,
                const scalar_t *const eux,
                const scalar_t *const euy,
                const scalar_t *const euz,
                accumulator_t *const  ex,
                accumulator_t *const  ey,
                accumulator_t *const  ez) {
                const Hex8ActiveStrain Fa_e(Fa, i * Fa_stride);
                hex8_at_gauss_points(
                        lx,
                        ly,
                        lz,
                        [&](const scalar_t *const adjugate,
                            const scalar_t        det,
                            const scalar_t        qx,
                            const scalar_t        qy,
                            const scalar_t        qz,
                            const scalar_t        qw) {
                            hex8_neohookean_ogden_active_strain_hessian_diag(
                                    adjugate, det, qx, qy, qz, qw, mu, lambda, Fa_e.inv, Fa_e.J, eux, euy, euz, ex, ey, ez);
                        });
            },
            nelements,
            stride,
            elements,
            points,
            u_stride,
            ux,
            uy,
            uz,
            out_stride,
            outx,
            outy,
            outz);
}

int hex8_neohookean_ogden_active_strain_bsr(const ptrdiff_t                    nelements,
                                            const ptrdiff_t                    stride,
                                            idx_t **const SFEM_RESTRICT        elements,
                                            geom_t **const SFEM_RESTRICT       points,
                                            const real_t                       mu,
                                            const real_t                       lambda,
                                            const ptrdiff_t                    Fa_stride,
                                            const real_t **const               Fa,
                                            const ptrdiff_t                    u_stride,
                                            const real_t *const SFEM_RESTRICT  ux,
                                            const real_t *const SFEM_RESTRICT  uy,
                                            const real_t *const SFEM_RESTRICT  uz,
                                            const count_t *const SFEM_RESTRICT rowptr,
                                            const idx_t *const SFEM_RESTRICT   colidx,
                                            real_t *const SFEM_RESTRICT        values) {
    return sfem::Hyperelasticity3::hessian<8>(
            [=](const ptrdiff_t       i,
                const scalar_t *const lx,
                const scalar_t *const ly,
                const scalar_t *const lz,
                const scalar_t *const eux,
                const scalar_t *const euy,
                const scalar_t *const euz,
                accumulator_t *const  element_matrix) {
                const Hex8ActiveStrain Fa_e(Fa, i * Fa_stride);
                hex8_at_gauss_points(
                        lx,
                        ly,
                        lz,
                        [&](const scalar_t *const adjugate,
                            const scalar_t        det,
                            const scalar_t        qx,
                            const scalar_t        qy,
                            const scalar_t        qz,
                            const scalar_t        qw) {
                            hex8_neohookean_ogden_active_strain_hessian(
                                    adjugate, det, qx, qy, qz, qw, mu, lambda, Fa_e.inv, Fa_e.J, eux, euy, euz, element_matrix);
                        });
            },
            [&](const idx_t *const ev, const accumulator_t *const element_matrix) {
                hex8_local_to_global_bsr3(ev, element_matrix, rowptr, colidx, values);
            },
            nelements,
            stride,
            elements,
            points,
            u_stride,
            ux,
            uy,
            uz);
}

