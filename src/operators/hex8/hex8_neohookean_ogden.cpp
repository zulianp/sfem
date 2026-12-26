#include "hex8_neohookean_ogden.hpp"

#include <assert.h>
#include <math.h>
#include <stdio.h>

#include "sfem_macros.hpp"
#include "sfem_vec.hpp"
#include "sfem_sortreduce.hpp"

#include "generic_hyperelasticity.hpp"
#include "hex8_hyperelasticity_inline.hpp"

#include "hex8_neohookean_ogden_local.hpp"
#include "hex8_partial_assembly_neohookean_inline.hpp"

int hex8_neohookean_ogden_objective(const ptrdiff_t                   nelements,
                                    const ptrdiff_t                   stride,
                                    const ptrdiff_t                   /*nnodes*/,
                                    idx_t **const SFEM_RESTRICT       elements,
                                    geom_t **const SFEM_RESTRICT      points,
                                    const real_t                      mu,
                                    const real_t                      lambda,
                                    const ptrdiff_t                   u_stride,
                                    const real_t *const SFEM_RESTRICT ux,
                                    const real_t *const SFEM_RESTRICT uy,
                                    const real_t *const SFEM_RESTRICT uz,
                                    const int                         is_element_wise,
                                    real_t *const SFEM_RESTRICT       out) {
    return sfem::Hyperelasticity3::objective<8>(
            [=](const ptrdiff_t,
                const scalar_t *const lx,
                const scalar_t *const ly,
                const scalar_t *const lz,
                const scalar_t *const eux,
                const scalar_t *const euy,
                const scalar_t *const euz,
                scalar_t *const       value) {
                hex8_neohookean_ogden_objective_integral(
                        lx, ly, lz, line_q2_n, line_q2_x, line_q2_w, mu, lambda, eux, euy, euz, value);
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

int hex8_neohookean_ogden_objective_steps(const ptrdiff_t                   nelements,
                                          const ptrdiff_t                   stride,
                                          const ptrdiff_t                   /*nnodes*/,
                                          idx_t **const SFEM_RESTRICT       elements,
                                          geom_t **const SFEM_RESTRICT      points,
                                          const real_t                      mu,
                                          const real_t                      lambda,
                                          const ptrdiff_t                   u_stride,
                                          const real_t *const SFEM_RESTRICT ux,
                                          const real_t *const SFEM_RESTRICT uy,
                                          const real_t *const SFEM_RESTRICT uz,
                                          const ptrdiff_t                   inc_stride,
                                          const real_t *const SFEM_RESTRICT incx,
                                          const real_t *const SFEM_RESTRICT incy,
                                          const real_t *const SFEM_RESTRICT incz,
                                          const int                         nsteps,
                                          const real_t *const               steps,
                                          real_t *const SFEM_RESTRICT       out) {
    return sfem::Hyperelasticity3::objective_steps<8>(
            [=](const ptrdiff_t,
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
                hex8_neohookean_ogden_objective_steps_integral(lx,
                                                               ly,
                                                               lz,
                                                               line_q2_n,
                                                               line_q2_x,
                                                               line_q2_w,
                                                               mu,
                                                               lambda,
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

int hex8_neohookean_ogden_gradient(const ptrdiff_t                   nelements,
                                   const ptrdiff_t                   stride,
                                   const ptrdiff_t                   /*nnodes*/,
                                   idx_t **const SFEM_RESTRICT       elements,
                                   geom_t **const SFEM_RESTRICT      points,
                                   const real_t                      mu,
                                   const real_t                      lambda,
                                   const ptrdiff_t                   u_stride,
                                   const real_t *const SFEM_RESTRICT ux,
                                   const real_t *const SFEM_RESTRICT uy,
                                   const real_t *const SFEM_RESTRICT uz,
                                   const ptrdiff_t                   out_stride,
                                   real_t *const SFEM_RESTRICT       outx,
                                   real_t *const SFEM_RESTRICT       outy,
                                   real_t *const SFEM_RESTRICT       outz) {
    return sfem::Hyperelasticity3::gradient<8>(
            [=](const ptrdiff_t,
                const scalar_t *const lx,
                const scalar_t *const ly,
                const scalar_t *const lz,
                const scalar_t *const eux,
                const scalar_t *const euy,
                const scalar_t *const euz,
                accumulator_t *const  ex,
                accumulator_t *const  ey,
                accumulator_t *const  ez) {
                hex8_at_gauss_points(lx,
                                     ly,
                                     lz,
                                     [&](const scalar_t *const adjugate,
                                         const scalar_t        det,
                                         const scalar_t        qx,
                                         const scalar_t        qy,
                                         const scalar_t        qz,
                                         const scalar_t        qw) {
                                         hex8_neohookean_ogden_grad(
                                                 adjugate, det, qx, qy, qz, qw, mu, lambda, eux, euy, euz, ex, ey, ez);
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

int hex8_neohookean_ogden_hessian_partial_assembly(const ptrdiff_t                      nelements,
                                                   const ptrdiff_t                      stride,
                                                   idx_t **const SFEM_RESTRICT          elements,
                                                   geom_t **const SFEM_RESTRICT         points,
                                                   const real_t                         mu,
                                                   const real_t                         lambda,
                                                   const ptrdiff_t                      u_stride,
                                                   const real_t *const SFEM_RESTRICT    ux,
                                                   const real_t *const SFEM_RESTRICT    uy,
                                                   const real_t *const SFEM_RESTRICT    uz,
                                                   metric_tensor_t *const SFEM_RESTRICT partial_assembly) {
    return sfem::Hyperelasticity3::hessian_partial_assembly<8, HEX8_S_IKMN_SIZE>(
            [=](const ptrdiff_t,
                const scalar_t *const  lx,
                const scalar_t *const  ly,
                const scalar_t *const  lz,
                const scalar_t *const  eux,
                const scalar_t *const  euy,
                const scalar_t *const  euz,
                metric_tensor_t *const out) {
                scalar_t S_ikmn[HEX8_S_IKMN_SIZE] = {0};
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
                                         neohookean_ogden_S_ikmn_add(adjugate, det, qw, F, mu, lambda, S_ikmn);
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

int hex8_neohookean_ogden_partial_assembly_apply_team(const ptrdiff_t                            nelements,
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

// The plain entry point: one region around hex8_neohookean_ogden_partial_assembly_apply_team.
int hex8_neohookean_ogden_partial_assembly_apply(const ptrdiff_t                            nelements,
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
        const int err = hex8_neohookean_ogden_partial_assembly_apply_team(nelements, stride, elements, partial_assembly, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}


// Apply partially assembled operator
int hex8_neohookean_ogden_compressed_partial_assembly_apply_team(const ptrdiff_t                         nelements,
                                                            const ptrdiff_t                         stride,
                                                            idx_t **const SFEM_RESTRICT             elements,
                                                            const compressed_t *const SFEM_RESTRICT partial_assembly,
                                                            const scaling_t *const SFEM_RESTRICT    scaling,
                                                            const ptrdiff_t                         h_stride,
                                                            const real_t *const                     hx,
                                                            const real_t *const                     hy,
                                                            const real_t *const                     hz,
                                                            const ptrdiff_t                         out_stride,
                                                            real_t *const                           outx,
                                                            real_t *const                           outy,
                                                            real_t *const                           outz) {
    return sfem::Hyperelasticity3::compressed_partial_assembly_apply_team<8, HEX8_S_IKMN_SIZE>(Hex8SdotHdotG{},
                                                                                               nelements,
                                                                                               stride,
                                                                                               elements,
                                                                                               partial_assembly,
                                                                                               scaling,
                                                                                               h_stride,
                                                                                               hx,
                                                                                               hy,
                                                                                               hz,
                                                                                               out_stride,
                                                                                               outx,
                                                                                               outy,
                                                                                               outz);
}

// The plain entry point: one region around hex8_neohookean_ogden_compressed_partial_assembly_apply_team.
int hex8_neohookean_ogden_compressed_partial_assembly_apply(const ptrdiff_t                         nelements,
                                                            const ptrdiff_t                         stride,
                                                            idx_t **const SFEM_RESTRICT             elements,
                                                            const compressed_t *const SFEM_RESTRICT partial_assembly,
                                                            const scaling_t *const SFEM_RESTRICT    scaling,
                                                            const ptrdiff_t                         h_stride,
                                                            const real_t *const                     hx,
                                                            const real_t *const                     hy,
                                                            const real_t *const                     hz,
                                                            const ptrdiff_t                         out_stride,
                                                            real_t *const                           outx,
                                                            real_t *const                           outy,
                                                            real_t *const                           outz) {
    int ret = SFEM_SUCCESS;
#pragma omp parallel
    {
        const int err = hex8_neohookean_ogden_compressed_partial_assembly_apply_team(nelements, stride, elements, partial_assembly, scaling, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}


int hex8_neohookean_ogden_partial_assembly_diag(const ptrdiff_t                   nelements,
                                                const ptrdiff_t                   stride,
                                                idx_t **const SFEM_RESTRICT       elements,
                                                geom_t **const SFEM_RESTRICT      points,
                                                const real_t                      mu,
                                                const real_t                      lambda,
                                                const ptrdiff_t                   u_stride,
                                                const real_t *const SFEM_RESTRICT ux,
                                                const real_t *const SFEM_RESTRICT uy,
                                                const real_t *const SFEM_RESTRICT uz,
                                                const ptrdiff_t                   out_stride,
                                                real_t *const SFEM_RESTRICT       outx,
                                                real_t *const SFEM_RESTRICT       outy,
                                                real_t *const SFEM_RESTRICT       outz) {
    return sfem::Hyperelasticity3::gradient<8>(
            [=](const ptrdiff_t,
                const scalar_t *const lx,
                const scalar_t *const ly,
                const scalar_t *const lz,
                const scalar_t *const eux,
                const scalar_t *const euy,
                const scalar_t *const euz,
                accumulator_t *const  ex,
                accumulator_t *const  ey,
                accumulator_t *const  ez) {
                // Sample at the centroid
                static const scalar_t sample = 0.5;
                scalar_t              adjugate[9];
                scalar_t              det = 0;
                hex8_adjugate_and_det(lx, ly, lz, sample, sample, sample, adjugate, &det);
                hex8_neohookean_ogden_hessian_diag(
                        adjugate, det, sample, sample, sample, 1, mu, lambda, eux, euy, euz, ex, ey, ez);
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

int hex8_neohookean_ogden_elasticity_diag(const ptrdiff_t                   nelements,
                                          const ptrdiff_t                   stride,
                                          const ptrdiff_t                   /*nnodes*/,
                                          idx_t **const SFEM_RESTRICT       elements,
                                          geom_t **const SFEM_RESTRICT      points,
                                          const real_t                      mu,
                                          const real_t                      lambda,
                                          const ptrdiff_t                   u_stride,
                                          const real_t *const SFEM_RESTRICT ux,
                                          const real_t *const SFEM_RESTRICT uy,
                                          const real_t *const SFEM_RESTRICT uz,
                                          const ptrdiff_t                   out_stride,
                                          real_t *const SFEM_RESTRICT       outx,
                                          real_t *const SFEM_RESTRICT       outy,
                                          real_t *const SFEM_RESTRICT       outz) {
    return sfem::Hyperelasticity3::gradient<8>(
            [=](const ptrdiff_t,
                const scalar_t *const lx,
                const scalar_t *const ly,
                const scalar_t *const lz,
                const scalar_t *const eux,
                const scalar_t *const euy,
                const scalar_t *const euz,
                accumulator_t *const  ex,
                accumulator_t *const  ey,
                accumulator_t *const  ez) {
                hex8_at_gauss_points(lx,
                                     ly,
                                     lz,
                                     [&](const scalar_t *const adjugate,
                                         const scalar_t        det,
                                         const scalar_t        qx,
                                         const scalar_t        qy,
                                         const scalar_t        qz,
                                         const scalar_t        qw) {
                                         hex8_neohookean_ogden_hessian_diag(
                                                 adjugate, det, qx, qy, qz, qw, mu, lambda, eux, euy, euz, ex, ey, ez);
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

int hex8_neohookean_ogden_bsr(const ptrdiff_t                    nelements,
                              const ptrdiff_t                    stride,
                              idx_t **const SFEM_RESTRICT        elements,
                              geom_t **const SFEM_RESTRICT       points,
                              const real_t                       mu,
                              const real_t                       lambda,
                              const ptrdiff_t                    u_stride,
                              const real_t *const SFEM_RESTRICT  ux,
                              const real_t *const SFEM_RESTRICT  uy,
                              const real_t *const SFEM_RESTRICT  uz,
                              const count_t *const SFEM_RESTRICT rowptr,
                              const idx_t *const SFEM_RESTRICT   colidx,
                              real_t *const SFEM_RESTRICT        values) {
    return sfem::Hyperelasticity3::hessian<8>(
            [=](const ptrdiff_t,
                const scalar_t *const lx,
                const scalar_t *const ly,
                const scalar_t *const lz,
                const scalar_t *const eux,
                const scalar_t *const euy,
                const scalar_t *const euz,
                accumulator_t *const  element_matrix) {
                hex8_at_gauss_points(lx,
                                     ly,
                                     lz,
                                     [&](const scalar_t *const adjugate,
                                         const scalar_t        det,
                                         const scalar_t        qx,
                                         const scalar_t        qy,
                                         const scalar_t        qz,
                                         const scalar_t        qw) {
                                         hex8_neohookean_ogden_hessian(
                                                 adjugate, det, qx, qy, qz, qw, mu, lambda, eux, euy, euz, element_matrix);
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

