#include "sshex8_neohookean_ogden.hpp"

#include "sfem_defs.hpp"
#include "sfem_unroll.hpp"

#include "hex8_inline_cpu.hpp"
#include "hex8_linear_elasticity_inline_cpu.hpp"
// #include "hex8_quadrature.hpp"
#include "line_quadrature.hpp"
#include "sshex8.hpp"
#include "sshex8_loops.hpp"

#include "hex8_neohookean_ogden_local.hpp"

#include <string.h>

int sshex8_neohookean_ogden_objective(int                               level,
                                      const ptrdiff_t                   nelements,
                                      const ptrdiff_t                   stride,
                                      const ptrdiff_t                   nnodes,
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
    if (is_element_wise) {
        SFEM_ERROR("sshex8_neohookean_ogden_objective: no element-wise energy\n");
        return SFEM_FAILURE;
    }

    // The step of length zero.
    const real_t step = 0;
    return sshex8_neohookean_ogden_objective_steps(level,
                                                   nelements,
                                                   stride,
                                                   nnodes,
                                                   elements,
                                                   points,
                                                   mu,
                                                   lambda,
                                                   u_stride,
                                                   ux,
                                                   uy,
                                                   uz,
                                                   u_stride,
                                                   ux,
                                                   uy,
                                                   uz,
                                                   1,
                                                   &step,
                                                   out);
}

int sshex8_neohookean_ogden_objective_steps(int                               level,
                                            const ptrdiff_t                   nelements,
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
                                            const real_t *const SFEM_RESTRICT steps,
                                            real_t *const SFEM_RESTRICT       out) {
    return sshex8_objective_steps(
            level,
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
            out,
            [&](const scalar_t *const SFEM_RESTRICT adjugate,
                const scalar_t                      determinant,
                const scalar_t                      qx,
                const scalar_t                      qy,
                const scalar_t                      qz,
                const scalar_t                      qw,
                const scalar_t *const SFEM_RESTRICT element_ux,
                const scalar_t *const SFEM_RESTRICT element_uy,
                const scalar_t *const SFEM_RESTRICT element_uz,
                scalar_t *const SFEM_RESTRICT       sum) {
                hex8_neohookean_ogden_objective_at_qp(
                        adjugate, determinant, qx, qy, qz, qw, mu, lambda, element_ux, element_uy, element_uz, sum);
            });
}

// out += the sum over the quadrature points of kernel(adjugate, determinant, qx, qy, qz, qw, u, out)
// on every micro element
template <typename Kernel>
static int sshex8_nodal_sum(const int                         level,
                            const ptrdiff_t                   nelements,
                            const ptrdiff_t                   stride,
                            idx_t **const SFEM_RESTRICT       elements,
                            geom_t **const SFEM_RESTRICT      points,
                            const ptrdiff_t                   u_stride,
                            const real_t *const SFEM_RESTRICT ux,
                            const real_t *const SFEM_RESTRICT uy,
                            const real_t *const SFEM_RESTRICT uz,
                            const ptrdiff_t                   out_stride,
                            real_t *const SFEM_RESTRICT       outx,
                            real_t *const SFEM_RESTRICT       outy,
                            real_t *const SFEM_RESTRICT       outz,
                            const Kernel                     &kernel) {
    const scalar_t h = 1. / level;

#pragma omp parallel
    {
        SSHex8Nodes                    nodes(level);
        SSHex8Values<scalar_t, 3>      eu(level);
        SSHex8Values<accumulator_t, 3> v(level);
        scalar_t                       x[8];
        scalar_t                       y[8];
        scalar_t                       z[8];

#pragma omp for
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            nodes.gather(elements, e * stride);
            nodes.coordinates(points, x, y, z);
            eu.gather(nodes, u_stride, ux, uy, uz);
            v.clear();

            sshex8_micro_elements(level, [&](const int xi, const int yi, const int zi, const int *const SFEM_RESTRICT lev) {
                scalar_t      element_u[24];
                accumulator_t element_out[24] = {0};
                eu.gather_micro(lev, element_u);
                sshex8_at_micro_points(
                        h,
                        x,
                        y,
                        z,
                        xi,
                        yi,
                        zi,
                        line_q2_n,
                        line_q2_x,
                        line_q2_w,
                        [&](const scalar_t *const SFEM_RESTRICT sub_adjugate,
                            const scalar_t                      sub_determinant,
                            const scalar_t                      px,
                            const scalar_t                      py,
                            const scalar_t                      pz,
                            const scalar_t w) { kernel(sub_adjugate, sub_determinant, px, py, pz, w, element_u, element_out); });
                v.add_micro(lev, element_out);
            });

            v.scatter(nodes, out_stride, outx, outy, outz);
        }
    }

    return SFEM_SUCCESS;
}

int sshex8_neohookean_ogden_gradient(int                               level,
                                     const ptrdiff_t                   nelements,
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
    return sshex8_nodal_sum(level,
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
                            outz,
                            [&](const scalar_t *const SFEM_RESTRICT adjugate,
                                const scalar_t                      determinant,
                                const scalar_t                      qx,
                                const scalar_t                      qy,
                                const scalar_t                      qz,
                                const scalar_t                      qw,
                                const scalar_t *const SFEM_RESTRICT element_u,
                                accumulator_t *const SFEM_RESTRICT  element_out) {
                                hex8_neohookean_ogden_grad(adjugate,
                                                           determinant,
                                                           qx,
                                                           qy,
                                                           qz,
                                                           qw,
                                                           mu,
                                                           lambda,
                                                           &element_u[0],
                                                           &element_u[8],
                                                           &element_u[16],
                                                           &element_out[0],
                                                           &element_out[8],
                                                           &element_out[16]);
                            });
}

int sshex8_neohookean_ogden_diag(int                               level,
                                 const ptrdiff_t                   nelements,
                                 const ptrdiff_t                   stride,
                                 const ptrdiff_t                   nnodes,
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
    SFEM_UNUSED(nnodes);
    return sshex8_nodal_sum(level,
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
                            outz,
                            [&](const scalar_t *const SFEM_RESTRICT adjugate,
                                const scalar_t                      determinant,
                                const scalar_t                      qx,
                                const scalar_t                      qy,
                                const scalar_t                      qz,
                                const scalar_t                      qw,
                                const scalar_t *const SFEM_RESTRICT element_u,
                                accumulator_t *const SFEM_RESTRICT  element_out) {
                                hex8_neohookean_ogden_hessian_diag(adjugate,
                                                                   determinant,
                                                                   qx,
                                                                   qy,
                                                                   qz,
                                                                   qw,
                                                                   mu,
                                                                   lambda,
                                                                   &element_u[0],
                                                                   &element_u[8],
                                                                   &element_u[16],
                                                                   &element_out[0],
                                                                   &element_out[8],
                                                                   &element_out[16]);
                            });
}

int sshex8_neohookean_ogden_hessian_partial_assembly(int                                  level,
                                                     const ptrdiff_t                      nelements,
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
    const scalar_t h  = 1. / level;
    const scalar_t h3 = h * h * h;

#pragma omp parallel
    {
        SSHex8Nodes               nodes(level);
        SSHex8Values<scalar_t, 3> eu(level);
        scalar_t                  x[8];
        scalar_t                  y[8];
        scalar_t                  z[8];

#pragma omp for
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            nodes.gather(elements, e * stride);
            nodes.coordinates(points, x, y, z);
            eu.gather(nodes, u_stride, ux, uy, uz);

            metric_tensor_t *const pai = &partial_assembly[e * HEX8_S_IKMN_SIZE];
            for (int d = 0; d < HEX8_S_IKMN_SIZE; d++) {
                pai[d] = 0;
            }

            sshex8_micro_elements(level, [&](const int xi, const int yi, const int zi, const int *const SFEM_RESTRICT lev) {
                scalar_t element_u[24];
                eu.gather_micro(lev, element_u);
                sshex8_at_micro_points(
                        h,
                        x,
                        y,
                        z,
                        xi,
                        yi,
                        zi,
                        line_q2_n,
                        line_q2_x,
                        line_q2_w,
                        [&](const scalar_t *const SFEM_RESTRICT sub_adjugate,
                            const scalar_t                      sub_determinant,
                            const scalar_t                      px,
                            const scalar_t                      py,
                            const scalar_t                      pz,
                            const scalar_t                      w) {
                            scalar_t F[9] = {0};
                            hex8_F(sub_adjugate, sub_determinant, px, py, pz, &element_u[0], &element_u[8], &element_u[16], F);

                            scalar_t partial_assembly_local[HEX8_S_IKMN_SIZE] = {0};
                            neohookean_ogden_S_ikmn_add(sub_adjugate, sub_determinant, w, F, mu, lambda, partial_assembly_local);

                            for (int d = 0; d < HEX8_S_IKMN_SIZE; d++) {
                                pai[d] += partial_assembly_local[d] * h3;
                            }
                        });
            });
        }
    }

    return SFEM_SUCCESS;
}

int sshex8_neohookean_ogden_partial_assembly_apply_team(int                                        level,
                                                   const ptrdiff_t                            nelements,
                                                   const ptrdiff_t                            stride,
                                                   idx_t **const SFEM_RESTRICT                elements,
                                                   const metric_tensor_t *const SFEM_RESTRICT partial_assembly,
                                                   const ptrdiff_t                            h_stride,
                                                   const real_t *const SFEM_RESTRICT          hx,
                                                   const real_t *const SFEM_RESTRICT          hy,
                                                   const real_t *const SFEM_RESTRICT          hz,
                                                   const ptrdiff_t                            out_stride,
                                                   real_t *const SFEM_RESTRICT                outx,
                                                   real_t *const SFEM_RESTRICT                outy,
                                                   real_t *const SFEM_RESTRICT                outz) {
    scalar_t Wimpn_compressed[10];
    hex8_Wimpn_compressed(Wimpn_compressed);

    return sshex8_symmetric_matrix_apply_team(
            level,
            nelements,
            stride,
            elements,
            h_stride,
            hx,
            hy,
            hz,
            out_stride,
            outx,
            outy,
            outz,
            [&](const ptrdiff_t e, const SSHex8Nodes &, scalar_t *const SFEM_RESTRICT element_matrix) {
                hex8_neohookean_hessian_from_S_ikmn(&partial_assembly[e * HEX8_S_IKMN_SIZE], Wimpn_compressed, element_matrix);
                return element_matrix;
            });
}

// The plain entry point: one region around sshex8_neohookean_ogden_partial_assembly_apply_team.
int sshex8_neohookean_ogden_partial_assembly_apply(int                                        level,
                                                   const ptrdiff_t                            nelements,
                                                   const ptrdiff_t                            stride,
                                                   idx_t **const SFEM_RESTRICT                elements,
                                                   const metric_tensor_t *const SFEM_RESTRICT partial_assembly,
                                                   const ptrdiff_t                            h_stride,
                                                   const real_t *const SFEM_RESTRICT          hx,
                                                   const real_t *const SFEM_RESTRICT          hy,
                                                   const real_t *const SFEM_RESTRICT          hz,
                                                   const ptrdiff_t                            out_stride,
                                                   real_t *const SFEM_RESTRICT                outx,
                                                   real_t *const SFEM_RESTRICT                outy,
                                                   real_t *const SFEM_RESTRICT                outz) {
    int ret = SFEM_SUCCESS;
#pragma omp parallel
    {
        const int err = sshex8_neohookean_ogden_partial_assembly_apply_team(level, nelements, stride, elements, partial_assembly, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}


int sshex8_neohookean_ogden_compressed_partial_assembly_apply(int                                     /*level*/,
                                                              const ptrdiff_t                         /*nelements*/,
                                                              const ptrdiff_t                         /*stride*/,
                                                              idx_t **const SFEM_RESTRICT             /*elements*/,
                                                              const compressed_t *const SFEM_RESTRICT /*partial_assembly*/,
                                                              const scaling_t *const SFEM_RESTRICT    /*scaling*/,
                                                              const ptrdiff_t                         /*h_stride*/,
                                                              const real_t *const SFEM_RESTRICT       /*hx*/,
                                                              const real_t *const SFEM_RESTRICT       /*hy*/,
                                                              const real_t *const SFEM_RESTRICT       /*hz*/,
                                                              const ptrdiff_t                         /*out_stride*/,
                                                              real_t *const SFEM_RESTRICT             /*outx*/,
                                                              real_t *const SFEM_RESTRICT             /*outy*/,
                                                              real_t *const SFEM_RESTRICT             /*outz*/) {
    SFEM_IMPLEMENT_ME();
    return SFEM_FAILURE;
}
