#include "tet10_neohookean_ogden.hpp"

#include <assert.h>
#include <math.h>
#include <stdio.h>



#include "sfem_macros.hpp"
#include "sfem_vec.hpp"
#include "sfem_sortreduce.hpp"

#include "generic_hyperelasticity.hpp"
#include "tet10_inline_cpu.hpp"

#include "tet10_neohookean_ogden_local.hpp"
#include "tet10_partial_assembly_neohookean_ogden_inline.hpp"

#define TET_QUAD_NQP 35
static scalar_t tet_qw[TET_QUAD_NQP] = {
        0.0021900463965388, 0.0021900463965388, 0.0021900463965388, 0.0021900463965388, 0.0143395670177665, 0.0143395670177665,
        0.0143395670177665, 0.0143395670177665, 0.0143395670177665, 0.0143395670177665, 0.0143395670177665, 0.0143395670177665,
        0.0143395670177665, 0.0143395670177665, 0.0143395670177665, 0.0143395670177665, 0.0250305395686746, 0.0250305395686746,
        0.0250305395686746, 0.0250305395686746, 0.0250305395686746, 0.0250305395686746, 0.0479839333057554, 0.0479839333057554,
        0.0479839333057554, 0.0479839333057554, 0.0479839333057554, 0.0479839333057554, 0.0479839333057554, 0.0479839333057554,
        0.0479839333057554, 0.0479839333057554, 0.0479839333057554, 0.0479839333057554, 0.0931745731195340};

static scalar_t tet_qx[TET_QUAD_NQP] = {
        0.0267367755543735, 0.9197896733368801, 0.0267367755543735, 0.0267367755543735, 0.7477598884818091, 0.1740356302468940,
        0.0391022406356488, 0.0391022406356488, 0.0391022406356488, 0.0391022406356488, 0.1740356302468940, 0.7477598884818091,
        0.1740356302468940, 0.7477598884818091, 0.0391022406356488, 0.0391022406356488, 0.4547545999844830, 0.0452454000155172,
        0.0452454000155172, 0.4547545999844830, 0.4547545999844830, 0.0452454000155172, 0.2232010379623150, 0.5031186450145980,
        0.2232010379623150, 0.2232010379623150, 0.5031186450145980, 0.2232010379623150, 0.0504792790607720, 0.0504792790607720,
        0.0504792790607720, 0.5031186450145980, 0.2232010379623150, 0.2232010379623150, 0.2500000000000000};

static scalar_t tet_qy[TET_QUAD_NQP] = {
        0.0267367755543735, 0.0267367755543735, 0.9197896733368801, 0.0267367755543735, 0.0391022406356488, 0.0391022406356488,
        0.7477598884818091, 0.1740356302468940, 0.0391022406356488, 0.0391022406356488, 0.7477598884818091, 0.1740356302468940,
        0.0391022406356488, 0.0391022406356488, 0.1740356302468940, 0.7477598884818091, 0.0452454000155172, 0.4547545999844830,
        0.0452454000155172, 0.4547545999844830, 0.0452454000155172, 0.4547545999844830, 0.2232010379623150, 0.2232010379623150,
        0.5031186450145980, 0.0504792790607720, 0.0504792790607720, 0.0504792790607720, 0.2232010379623150, 0.5031186450145980,
        0.2232010379623150, 0.2232010379623150, 0.5031186450145980, 0.2232010379623150, 0.2500000000000000};

static scalar_t tet_qz[TET_QUAD_NQP] = {
        0.0267367755543735, 0.0267367755543735, 0.0267367755543735, 0.9197896733368801, 0.0391022406356488, 0.0391022406356488,
        0.0391022406356488, 0.0391022406356488, 0.7477598884818091, 0.1740356302468940, 0.0391022406356488, 0.0391022406356488,
        0.7477598884818091, 0.1740356302468940, 0.7477598884818091, 0.1740356302468940, 0.0452454000155172, 0.0452454000155172,
        0.4547545999844830, 0.0452454000155172, 0.4547545999844830, 0.4547545999844830, 0.0504792790607720, 0.0504792790607720,
        0.0504792790607720, 0.2232010379623150, 0.2232010379623150, 0.5031186450145980, 0.2232010379623150, 0.2232010379623150,
        0.5031186450145980, 0.2232010379623150, 0.2232010379623150, 0.5031186450145980, 0.2500000000000000};

/// kernel(jacobian_adjugate, jacobian_determinant, qx, qy, qz, qw) at each point of the rule
template <typename Kernel>
static SFEM_INLINE void tet10_at_quadrature_points(const scalar_t *const SFEM_RESTRICT lx,
                                                   const scalar_t *const SFEM_RESTRICT ly,
                                                   const scalar_t *const SFEM_RESTRICT lz,
                                                   const Kernel                       &kernel) {
    scalar_t jacobian_adjugate[9];
    scalar_t jacobian_determinant = 0;
    for (int k = 0; k < TET_QUAD_NQP; k++) {
        tet10_adjugate_and_det(lx, ly, lz, tet_qx[k], tet_qy[k], tet_qz[k], jacobian_adjugate, &jacobian_determinant);
        assert(jacobian_determinant == jacobian_determinant);
        assert(jacobian_determinant != 0);
        kernel(jacobian_adjugate, jacobian_determinant, tet_qx[k], tet_qy[k], tet_qz[k], tet_qw[k]);
    }
}

namespace {
    struct Tet10SdotHdotG {
        scalar_t Wimpn_compressed[10];

        SFEM_INLINE Tet10SdotHdotG() { tet10_Wimpn_compressed(Wimpn_compressed); }

        SFEM_INLINE void operator()(const scalar_t *const S_ikmn,
                                    const scalar_t *const hx,
                                    const scalar_t *const hy,
                                    const scalar_t *const hz,
                                    scalar_t *const       outx,
                                    scalar_t *const       outy,
                                    scalar_t *const       outz) const {
            tet10_SdotHdotG(S_ikmn, Wimpn_compressed, hx, hy, hz, outx, outy, outz);
        }
    };
}  // namespace

int tet10_neohookean_ogden_objective(const ptrdiff_t                   nelements,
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
    return sfem::Hyperelasticity3::objective<10>(
            [=](const ptrdiff_t,
                const scalar_t *const lx,
                const scalar_t *const ly,
                const scalar_t *const lz,
                const scalar_t *const eux,
                const scalar_t *const euy,
                const scalar_t *const euz,
                scalar_t *const       value) {
                tet10_neohookean_ogden_objective_integral(
                        lx, ly, lz, TET_QUAD_NQP, tet_qx, tet_qy, tet_qz, tet_qw, mu, lambda, eux, euy, euz, value);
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

int tet10_neohookean_ogden_objective_steps(const ptrdiff_t                   nelements,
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
    return sfem::Hyperelasticity3::objective_steps<10>(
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
                tet10_neohookean_ogden_objective_steps_integral(lx,
                                                                ly,
                                                                lz,
                                                                TET_QUAD_NQP,
                                                                tet_qx,
                                                                tet_qy,
                                                                tet_qz,
                                                                tet_qw,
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

int tet10_neohookean_ogden_gradient(const ptrdiff_t                   nelements,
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
    return sfem::Hyperelasticity3::gradient<10>(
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
                tet10_at_quadrature_points(lx,
                                           ly,
                                           lz,
                                           [&](const scalar_t *const adjugate,
                                               const scalar_t        det,
                                               const scalar_t        qx,
                                               const scalar_t        qy,
                                               const scalar_t        qz,
                                               const scalar_t        qw) {
                                               tet10_neohookean_ogden_grad(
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

int tet10_neohookean_ogden_hessian_partial_assembly(const ptrdiff_t                      nelements,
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
    return sfem::Hyperelasticity3::hessian_partial_assembly<10, TET10_S_IKMN_SIZE>(
            [=](const ptrdiff_t,
                const scalar_t *const  lx,
                const scalar_t *const  ly,
                const scalar_t *const  lz,
                const scalar_t *const  eux,
                const scalar_t *const  euy,
                const scalar_t *const  euz,
                metric_tensor_t *const out) {
                scalar_t S_ikmn[TET10_S_IKMN_SIZE] = {0};
                tet10_at_quadrature_points(lx,
                                           ly,
                                           lz,
                                           [&](const scalar_t *const adjugate,
                                               const scalar_t        det,
                                               const scalar_t        qx,
                                               const scalar_t        qy,
                                               const scalar_t        qz,
                                               const scalar_t        qw) {
                                               scalar_t F[9] = {0};
                                               tet10_F(adjugate, det, qx, qy, qz, eux, euy, euz, F);
                                               neohookean_ogden_S_ikmn_add(
                                                       adjugate, det, (1.0 / 6.0) * qw, F, mu, lambda, S_ikmn);
                                           });
                for (int k = 0; k < TET10_S_IKMN_SIZE; k++) {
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

int tet10_neohookean_ogden_partial_assembly_apply_team(const ptrdiff_t                            nelements,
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
    return sfem::Hyperelasticity3::partial_assembly_apply_team<10, TET10_S_IKMN_SIZE>(
            Tet10SdotHdotG{}, nelements, stride, elements, partial_assembly, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
}

// The plain entry point: one region around tet10_neohookean_ogden_partial_assembly_apply_team.
int tet10_neohookean_ogden_partial_assembly_apply(const ptrdiff_t                            nelements,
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
        const int err = tet10_neohookean_ogden_partial_assembly_apply_team(nelements, stride, elements, partial_assembly, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}


// Apply partially assembled operator
int tet10_neohookean_ogden_compressed_partial_assembly_apply_team(const ptrdiff_t                         nelements,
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
    return sfem::Hyperelasticity3::compressed_partial_assembly_apply_team<10, TET10_S_IKMN_SIZE>(Tet10SdotHdotG{},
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

// The plain entry point: one region around tet10_neohookean_ogden_compressed_partial_assembly_apply_team.
int tet10_neohookean_ogden_compressed_partial_assembly_apply(const ptrdiff_t                         nelements,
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
        const int err = tet10_neohookean_ogden_compressed_partial_assembly_apply_team(nelements, stride, elements, partial_assembly, scaling, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}


int tet10_neohookean_ogden_bsr(const ptrdiff_t                    nelements,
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
    return sfem::Hyperelasticity3::hessian<10>(
            [=](const ptrdiff_t,
                const scalar_t *const lx,
                const scalar_t *const ly,
                const scalar_t *const lz,
                const scalar_t *const eux,
                const scalar_t *const euy,
                const scalar_t *const euz,
                accumulator_t *const  element_matrix) {
                tet10_at_quadrature_points(lx,
                                           ly,
                                           lz,
                                           [&](const scalar_t *const adjugate,
                                               const scalar_t        det,
                                               const scalar_t        qx,
                                               const scalar_t        qy,
                                               const scalar_t        qz,
                                               const scalar_t        qw) {
                                               tet10_neohookean_ogden_hessian(
                                                       adjugate, det, qx, qy, qz, qw, mu, lambda, eux, euy, euz, element_matrix);
                                           });
            },
            [&](const idx_t *const ev, const accumulator_t *const element_matrix) {
                tet10_local_to_global_bsr3(ev, element_matrix, rowptr, colidx, values);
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