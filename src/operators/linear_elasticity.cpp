#include "linear_elasticity.hpp"

#include "sfem_team.h"

#include "hex8_linear_elasticity.hpp"
#include "sfem_defs.hpp"
#include "sshex8_linear_elasticity.hpp"
#include "sstet4_linear_elasticity.hpp"

#include "macro_tet4_linear_elasticity.hpp"
#include "tet10_linear_elasticity.hpp"
#include "tet4_linear_elasticity.hpp"
#include "tri3_linear_elasticity.hpp"

#include "smesh_elem_type.hpp"

#include <mpi.h>
#include <stdio.h>

int linear_elasticity_is_opt(smesh::ElemType element_type) {
    return element_type == smesh::HEX8 || (sfem::is_semistructured_type(element_type) && smesh::is_hex_ss_family(element_type));
}

static int linear_elasticity_ss_not_implemented(const char *const fn, const smesh::ElemType element_type) {
    if (smesh::is_wedge_ss_family(element_type)) {
        SFEM_ERROR(
                "%s: no kernel for WEDGE family (%s); hex-dominant apply is not implemented\n", fn, type_to_string(element_type));
    } else if (smesh::is_pyramid_ss_family(element_type)) {
        SFEM_ERROR("%s: no kernel for PYRAMID family (%s); hex-dominant apply is not implemented\n",
                   fn,
                   type_to_string(element_type));
    } else {
        SFEM_ERROR("%s not implemented for semi-structured element type %s\n", fn, type_to_string(element_type));
    }
    return SFEM_FAILURE;
}

int linear_elasticity_has_kernel(smesh::ElemType element_type) {
    if (sfem::is_semistructured_type(element_type)) {
        return smesh::is_hex_ss_family(element_type) || smesh::is_tet_ss_family(element_type) ||
               smesh::is_quad_ss_family(element_type);
    }

    switch (element_type) {
        case smesh::TRI3:
        case smesh::TET4:
        case smesh::TET10:
        case smesh::MACRO_TET4:
        case smesh::HEX8:
            return 1;
        default:
            return 0;
    }
}

int linear_elasticity_assemble_value_soa(const smesh::ElemType              element_type,
                                         const ptrdiff_t                    nelements,
                                         const ptrdiff_t                    nnodes,
                                         idx_t **const SFEM_RESTRICT        elements,
                                         geom_t **const SFEM_RESTRICT       points,
                                         const real_t                       mu,
                                         const real_t                       lambda,
                                         const real_t **const SFEM_RESTRICT u,
                                         real_t *const SFEM_RESTRICT        value) {
    switch (element_type) {
        case smesh::TRI3: {
            return tri3_linear_elasticity_value(nelements, nnodes, elements, points, mu, lambda, 1, u[0], u[1], value);
        }
        // case smesh::TET4: {
        //     return tet4_linear_elasticity_assemble_value_soa(
        //         nelements, nnodes, elements, points, mu, lambda, u, value);
        //
        // }
        default: {
            SFEM_ERROR("linear_elasticity_assemble_value_soa not implemented for type %s\n", type_to_string(element_type));
        }
    }

    return SFEM_FAILURE;
}

int linear_elasticity_apply_soa(const smesh::ElemType              element_type,
                                const ptrdiff_t                    nelements,
                                const ptrdiff_t                    nnodes,
                                idx_t **const SFEM_RESTRICT        elements,
                                geom_t **const SFEM_RESTRICT       points,
                                const real_t                       mu,
                                const real_t                       lambda,
                                const real_t **const SFEM_RESTRICT u,
                                real_t **const SFEM_RESTRICT       values) {
    if (sfem::is_semistructured_type(element_type)) {
        SFEM_ERROR(
                "linear_elasticity_apply_soa not implemented for semi-structured element type %s (use "
                "linear_elasticity_apply_aos)\n",
                type_to_string(element_type));
        return SFEM_FAILURE;
    }

    switch (element_type) {
        case smesh::TRI3: {
            return tri3_linear_elasticity_apply(
                    nelements, nnodes, elements, points, mu, lambda, 1, u[0], u[1], 1, values[0], values[1]);
        }
        case smesh::TET4: {
            return tet4_linear_elasticity_apply(
                    nelements, nnodes, elements, points, mu, lambda, 1, u[0], u[1], u[2], 1, values[0], values[1], values[2]);
        }
        case smesh::HEX8: {
            return hex8_linear_elasticity_apply(
                    nelements, nnodes, elements, points, mu, lambda, 1, u[0], u[1], u[2], 1, values[0], values[1], values[2]);
        }
        default: {
            SFEM_ERROR("linear_elasticity_apply_soa not implemented for type %s\n", type_to_string(element_type));
        }
    }

    return SFEM_FAILURE;
}

int linear_elasticity_assemble_value_aos(const smesh::ElemType             element_type,
                                         const ptrdiff_t                   nelements,
                                         const ptrdiff_t                   nnodes,
                                         idx_t **const SFEM_RESTRICT       elements,
                                         geom_t **const SFEM_RESTRICT      points,
                                         const real_t                      mu,
                                         const real_t                      lambda,
                                         const real_t *const SFEM_RESTRICT u,
                                         real_t *const SFEM_RESTRICT       value) {
    switch (element_type) {
        case smesh::TRI3: {
            return tri3_linear_elasticity_value(nelements, nnodes, elements, points, mu, lambda, 2, &u[0], &u[1], value);
        }
        case smesh::TET4: {
            return tet4_linear_elasticity_value(nelements, nnodes, elements, points, mu, lambda, 3, &u[0], &u[1], &u[2], value);
        }
        case smesh::HEX8: {
            const real_t step = 0;
            return hex8_linear_elasticity_objective_steps(nelements,
                                                          1,
                                                          nnodes,
                                                          elements,
                                                          points,
                                                          mu,
                                                          lambda,
                                                          3,
                                                          &u[0],
                                                          &u[1],
                                                          &u[2],
                                                          3,
                                                          &u[0],
                                                          &u[1],
                                                          &u[2],
                                                          1,
                                                          &step,
                                                          value);
        }
        default: {
            SFEM_ERROR("linear_elasticity_assemble_value_aos not implemented for type %s\n", type_to_string(element_type));
        }
    }

    return SFEM_FAILURE;
}

int linear_elasticity_assemble_gradient_aos(const smesh::ElemType             element_type,
                                            const ptrdiff_t                   nelements,
                                            const ptrdiff_t                   nnodes,
                                            idx_t **const SFEM_RESTRICT       elements,
                                            geom_t **const SFEM_RESTRICT      points,
                                            const real_t                      mu,
                                            const real_t                      lambda,
                                            const real_t *const SFEM_RESTRICT u,
                                            real_t *const SFEM_RESTRICT       values) {
    return linear_elasticity_apply_aos(element_type, nelements, nnodes, elements, points, mu, lambda, u, values);
}

int linear_elasticity_crs_aos(const smesh::ElemType              element_type,
                              const ptrdiff_t                    nelements,
                              const ptrdiff_t                    nnodes,
                              idx_t **const SFEM_RESTRICT        elements,
                              geom_t **const SFEM_RESTRICT       points,
                              const real_t                       mu,
                              const real_t                       lambda,
                              const count_t *const SFEM_RESTRICT rowptr,
                              const idx_t *const SFEM_RESTRICT   colidx,
                              real_t *const SFEM_RESTRICT        values) {
    if (sfem::is_semistructured_type(element_type)) {
        SFEM_ERROR("linear_elasticity_crs_aos not implemented for semi-structured element type %s\n",
                   type_to_string(element_type));
        return SFEM_FAILURE;
    }

    switch (element_type) {
        case smesh::TRI3: {
            return tri3_linear_elasticity_crs_aos(nelements, nnodes, elements, points, mu, lambda, rowptr, colidx, values);
        }
        case smesh::TET4: {
            return tet4_linear_elasticity_crs(nelements, nnodes, elements, points, mu, lambda, rowptr, colidx, values);
        }
        case smesh::TET10: {
            return tet10_linear_elasticity_crs(nelements, nnodes, elements, points, mu, lambda, rowptr, colidx, values);
        }
        case smesh::MACRO_TET4: {
            return macro_tet4_linear_elasticity_crs(nelements, nnodes, elements, points, mu, lambda, rowptr, colidx, values);
        }
        default: {
            SFEM_ERROR("linear_elasticity_crs_aos not implemented for type %s\n", type_to_string(element_type));
        }
    }

    return SFEM_FAILURE;
}

int linear_elasticity_assemble_diag_aos(const smesh::ElemType        element_type,
                                        const ptrdiff_t              nelements,
                                        const ptrdiff_t              nnodes,
                                        idx_t **const SFEM_RESTRICT  elements,
                                        geom_t **const SFEM_RESTRICT points,
                                        const real_t                 mu,
                                        const real_t                 lambda,
                                        real_t *const SFEM_RESTRICT  values) {
    if (sfem::is_semistructured_type(element_type)) {
        const int level = smesh::semistructured_level(element_type);
        if (smesh::is_hex_ss_family(element_type)) {
            return affine_sshex8_linear_elasticity_diag(
                    level, nelements, nnodes, elements, points, mu, lambda, 3, &values[0], &values[1], &values[2]);
        }
        if (smesh::is_tet_ss_family(element_type)) {
            return sstet4_linear_elasticity_diag_points(level, nelements, elements, points, mu, lambda, values);
        }
        return linear_elasticity_ss_not_implemented("linear_elasticity_assemble_diag_aos", element_type);
    }

    switch (element_type) {
        case smesh::TRI3: {
            return tri3_linear_elasticity_diag(nelements, nnodes, elements, points, mu, lambda, 2, &values[0], &values[1]);
        }
        case smesh::TET4: {
            return tet4_linear_elasticity_diag(
                    nelements, nnodes, elements, points, mu, lambda, 3, &values[0], &values[1], &values[2]);
        }
        case smesh::TET10: {
            return tet10_linear_elasticity_diag(
                    nelements, nnodes, elements, points, mu, lambda, 3, &values[0], &values[1], &values[2]);
        }
        case smesh::MACRO_TET4: {
            return macro_tet4_linear_elasticity_diag(
                    nelements, nnodes, elements, points, mu, lambda, 3, &values[0], &values[1], &values[2]);
        }
        case smesh::HEX8: {
            return affine_hex8_linear_elasticity_diag(
                    nelements, nnodes, elements, points, mu, lambda, 3, &values[0], &values[1], &values[2]);
        }
        default: {
            SFEM_ERROR("linear_elasticity_assemble_diag_aos not implemented for type %s\n", type_to_string(element_type));
        }
    }

    return SFEM_FAILURE;
}

template <bool TEAM>
static int linear_elasticity_apply_aos_dispatch(const smesh::ElemType             element_type,
                                                const ptrdiff_t                   nelements,
                                                const ptrdiff_t                   nnodes,
                                                idx_t **const SFEM_RESTRICT       elements,
                                                geom_t **const SFEM_RESTRICT      points,
                                                const real_t                      mu,
                                                const real_t                      lambda,
                                                const real_t *const SFEM_RESTRICT u,
                                                real_t *const SFEM_RESTRICT       values) {
    if (sfem::is_semistructured_type(element_type)) {
        const int level = smesh::semistructured_level(element_type);
        if (smesh::is_hex_ss_family(element_type)) {
            return SFEM_TEAM_KERNEL(TEAM, sshex8_linear_elasticity_apply)(level,
                                                  nelements,
                                                  nnodes,
                                                  elements,
                                                  points,
                                                  mu,
                                                  lambda,
                                                  3,
                                                  &u[0],
                                                  &u[1],
                                                  &u[2],
                                                  3,
                                                  &values[0],
                                                  &values[1],
                                                  &values[2]);
        }
        if (smesh::is_tet_ss_family(element_type)) {
            return SFEM_TEAM_KERNEL(TEAM, sstet4_linear_elasticity_apply_points)(level, nelements, elements, points, mu, lambda, u, values);
        }
        return linear_elasticity_ss_not_implemented("linear_elasticity_apply_aos", element_type);
    }

    switch (element_type) {
        case smesh::TRI3: {
            return SFEM_TEAM_KERNEL(TEAM, tri3_linear_elasticity_apply)(
                    nelements, nnodes, elements, points, mu, lambda, 2, &u[0], &u[1], 2, &values[0], &values[1]);
        }
        case smesh::TET4: {
            return SFEM_TEAM_KERNEL(TEAM, tet4_linear_elasticity_apply)(nelements,
                                                nnodes,
                                                elements,
                                                points,
                                                mu,
                                                lambda,
                                                3,
                                                &u[0],
                                                &u[1],
                                                &u[2],
                                                3,
                                                &values[0],
                                                &values[1],
                                                &values[2]);
        }
        case smesh::HEX8: {
            return SFEM_TEAM_KERNEL(TEAM, hex8_linear_elasticity_apply)(nelements,
                                                nnodes,
                                                elements,
                                                points,
                                                mu,
                                                lambda,
                                                3,
                                                &u[0],
                                                &u[1],
                                                &u[2],
                                                3,
                                                &values[0],
                                                &values[1],
                                                &values[2]);
        }
        case smesh::MACRO_TET4: {
            return SFEM_TEAM_KERNEL(TEAM, macro_tet4_linear_elasticity_apply)(nelements,
                                                      nnodes,
                                                      elements,
                                                      points,
                                                      mu,
                                                      lambda,
                                                      3,
                                                      &u[0],
                                                      &u[1],
                                                      &u[2],
                                                      3,
                                                      &values[0],
                                                      &values[1],
                                                      &values[2]);
        }
        case smesh::TET10: {
            return SFEM_TEAM_KERNEL(TEAM, tet10_linear_elasticity_apply)(nelements,
                                                 nnodes,
                                                 elements,
                                                 points,
                                                 mu,
                                                 lambda,
                                                 3,
                                                 &u[0],
                                                 &u[1],
                                                 &u[2],
                                                 3,
                                                 &values[0],
                                                 &values[1],
                                                 &values[2]);
        }
        default: {
            if (smesh::is_wedge_ss_family(element_type) || smesh::is_pyramid_ss_family(element_type)) {
                return linear_elasticity_ss_not_implemented("linear_elasticity_apply_aos", element_type);
            }
            SFEM_ERROR("linear_elasticity_apply_aos not implemented for type %s\n", type_to_string(element_type));
        }
    }

    return SFEM_FAILURE;
}

int linear_elasticity_apply_aos(const smesh::ElemType             element_type,
                                const ptrdiff_t                   nelements,
                                const ptrdiff_t                   nnodes,
                                idx_t **const SFEM_RESTRICT       elements,
                                geom_t **const SFEM_RESTRICT      points,
                                const real_t                      mu,
                                const real_t                      lambda,
                                const real_t *const SFEM_RESTRICT u,
                                real_t *const SFEM_RESTRICT       values) {
    return linear_elasticity_apply_aos_dispatch<false>(element_type, nelements, nnodes, elements, points, mu, lambda, u, values);
}

int linear_elasticity_apply_aos_team(const smesh::ElemType             element_type,
                                     const ptrdiff_t                   nelements,
                                     const ptrdiff_t                   nnodes,
                                     idx_t **const SFEM_RESTRICT       elements,
                                     geom_t **const SFEM_RESTRICT      points,
                                     const real_t                      mu,
                                     const real_t                      lambda,
                                     const real_t *const SFEM_RESTRICT u,
                                     real_t *const SFEM_RESTRICT       values) {
    return linear_elasticity_apply_aos_dispatch<true>(element_type, nelements, nnodes, elements, points, mu, lambda, u, values);
}

template <bool TEAM>
static int linear_elasticity_apply_adjugate_aos_dispatch(const smesh::ElemType                 element_type,
                                                         const ptrdiff_t                       nelements,
                                                         const ptrdiff_t                       nnodes,
                                                         idx_t **const SFEM_RESTRICT           elements,
                                                         geom_t **const SFEM_RESTRICT          points,
                                                         const jacobian_t *const SFEM_RESTRICT jacobian_adjugate,
                                                         const geom_t *const SFEM_RESTRICT     jacobian_determinant,
                                                         const real_t                          mu,
                                                         const real_t                          lambda,
                                                         const real_t *const SFEM_RESTRICT     u,
                                                         real_t *const SFEM_RESTRICT           values) {
    // Affine kernels only: HEX8 uses corner adjugate; semistructured hex uses macro-element adjugate at (1/2,1/2,1/2).

    if (element_type == smesh::HEX8) {
        return SFEM_TEAM_KERNEL(TEAM, affine_hex8_linear_elasticity_apply_adjugate)(nelements,
                                                            nnodes,
                                                            elements,
                                                            jacobian_adjugate,
                                                            (const jacobian_t *)jacobian_determinant,
                                                            mu,
                                                            lambda,
                                                            3,
                                                            &u[0],
                                                            &u[1],
                                                            &u[2],
                                                            3,
                                                            &values[0],
                                                            &values[1],
                                                            &values[2]);
    }

    if (sfem::is_semistructured_type(element_type)) {
        if (!smesh::is_hex_ss_family(element_type)) {
            return linear_elasticity_ss_not_implemented("linear_elasticity_apply_adjugate_aos", element_type);
        }
        const int level = smesh::semistructured_level(element_type);
        return SFEM_TEAM_KERNEL(TEAM, affine_sshex8_linear_elasticity_apply_macro_adjugate)(level,
                                                                    nelements,
                                                                    nnodes,
                                                                    elements,
                                                                    points,
                                                                    jacobian_adjugate,
                                                                    jacobian_determinant,
                                                                    mu,
                                                                    lambda,
                                                                    3,
                                                                    &u[0],
                                                                    &u[1],
                                                                    &u[2],
                                                                    3,
                                                                    &values[0],
                                                                    &values[1],
                                                                    &values[2]);
    }

    SFEM_ERROR("linear_elasticity_apply_adjugate_aos not implemented for type %s\n", type_to_string(element_type));
    return SFEM_FAILURE;
}

int linear_elasticity_apply_adjugate_aos(const smesh::ElemType                 element_type,
                                         const ptrdiff_t                       nelements,
                                         const ptrdiff_t                       nnodes,
                                         idx_t **const SFEM_RESTRICT           elements,
                                         geom_t **const SFEM_RESTRICT          points,
                                         const jacobian_t *const SFEM_RESTRICT jacobian_adjugate,
                                         const geom_t *const SFEM_RESTRICT     jacobian_determinant,
                                         const real_t                          mu,
                                         const real_t                          lambda,
                                         const real_t *const SFEM_RESTRICT     u,
                                         real_t *const SFEM_RESTRICT           values) {
    return linear_elasticity_apply_adjugate_aos_dispatch<false>(element_type, nelements, nnodes, elements, points, jacobian_adjugate, jacobian_determinant, mu, lambda, u, values);
}

int linear_elasticity_apply_adjugate_aos_team(const smesh::ElemType                 element_type,
                                              const ptrdiff_t                       nelements,
                                              const ptrdiff_t                       nnodes,
                                              idx_t **const SFEM_RESTRICT           elements,
                                              geom_t **const SFEM_RESTRICT          points,
                                              const jacobian_t *const SFEM_RESTRICT jacobian_adjugate,
                                              const geom_t *const SFEM_RESTRICT     jacobian_determinant,
                                              const real_t                          mu,
                                              const real_t                          lambda,
                                              const real_t *const SFEM_RESTRICT     u,
                                              real_t *const SFEM_RESTRICT           values) {
    return linear_elasticity_apply_adjugate_aos_dispatch<true>(element_type, nelements, nnodes, elements, points, jacobian_adjugate, jacobian_determinant, mu, lambda, u, values);
}

template <bool TEAM>
static int linear_elasticity_apply_adjugate_soa_dispatch(const smesh::ElemType                        element_type,
                                                         const ptrdiff_t                              nelements,
                                                         const ptrdiff_t                              nnodes,
                                                         idx_t **const SFEM_RESTRICT                  elements,
                                                         geom_t **const SFEM_RESTRICT                 points,
                                                         const jacobian_t *const SFEM_RESTRICT *const jacobian_adjugate,
                                                         const geom_t *const SFEM_RESTRICT            jacobian_determinant,
                                                         const real_t                                 mu,
                                                         const real_t                                 lambda,
                                                         const real_t *const SFEM_RESTRICT            u,
                                                         real_t *const SFEM_RESTRICT                  values) {
    SFEM_UNUSED(points);

    if (element_type == smesh::HEX8) {
        return SFEM_TEAM_KERNEL(TEAM, affine_hex8_linear_elasticity_apply_adjugate_soa)(nelements,
                                                                nnodes,
                                                                elements,
                                                                jacobian_adjugate,
                                                                jacobian_determinant,
                                                                mu,
                                                                lambda,
                                                                3,
                                                                &u[0],
                                                                &u[1],
                                                                &u[2],
                                                                3,
                                                                &values[0],
                                                                &values[1],
                                                                &values[2]);
    }

    SFEM_ERROR("linear_elasticity_apply_adjugate_soa not implemented for type %s\n", type_to_string(element_type));
    return SFEM_FAILURE;
}

int linear_elasticity_apply_adjugate_soa(const smesh::ElemType                        element_type,
                                         const ptrdiff_t                              nelements,
                                         const ptrdiff_t                              nnodes,
                                         idx_t **const SFEM_RESTRICT                  elements,
                                         geom_t **const SFEM_RESTRICT                 points,
                                         const jacobian_t *const SFEM_RESTRICT *const jacobian_adjugate,
                                         const geom_t *const SFEM_RESTRICT            jacobian_determinant,
                                         const real_t                                 mu,
                                         const real_t                                 lambda,
                                         const real_t *const SFEM_RESTRICT            u,
                                         real_t *const SFEM_RESTRICT                  values) {
    return linear_elasticity_apply_adjugate_soa_dispatch<false>(element_type, nelements, nnodes, elements, points, jacobian_adjugate, jacobian_determinant, mu, lambda, u, values);
}

int linear_elasticity_apply_adjugate_soa_team(const smesh::ElemType                        element_type,
                                              const ptrdiff_t                              nelements,
                                              const ptrdiff_t                              nnodes,
                                              idx_t **const SFEM_RESTRICT                  elements,
                                              geom_t **const SFEM_RESTRICT                 points,
                                              const jacobian_t *const SFEM_RESTRICT *const jacobian_adjugate,
                                              const geom_t *const SFEM_RESTRICT            jacobian_determinant,
                                              const real_t                                 mu,
                                              const real_t                                 lambda,
                                              const real_t *const SFEM_RESTRICT            u,
                                              real_t *const SFEM_RESTRICT                  values) {
    return linear_elasticity_apply_adjugate_soa_dispatch<true>(element_type, nelements, nnodes, elements, points, jacobian_adjugate, jacobian_determinant, mu, lambda, u, values);
}

int linear_elasticity_crs_soa(const smesh::ElemType              element_type,
                              const ptrdiff_t                    nelements,
                              const ptrdiff_t                    nnodes,
                              idx_t **const SFEM_RESTRICT        elements,
                              geom_t **const SFEM_RESTRICT       points,
                              const real_t                       mu,
                              const real_t                       lambda,
                              const count_t *const SFEM_RESTRICT rowptr,
                              const idx_t *const SFEM_RESTRICT   colidx,
                              real_t **const SFEM_RESTRICT       values) {
    switch (element_type) {
        case smesh::TRI3: {
            return tri3_linear_elasticity_crs_soa(nelements, nnodes, elements, points, mu, lambda, rowptr, colidx, values);
        }
        default: {
            SFEM_ERROR("linear_elasticity_crs_soa not implemented for type %s\n", type_to_string(element_type));
        }
    }

    return SFEM_FAILURE;
}

int linear_elasticity_bsr(const smesh::ElemType              element_type,
                          const ptrdiff_t                    nelements,
                          const ptrdiff_t                    nnodes,
                          idx_t **const SFEM_RESTRICT        elements,
                          geom_t **const SFEM_RESTRICT       points,
                          const real_t                       mu,
                          const real_t                       lambda,
                          const count_t *const SFEM_RESTRICT rowptr,
                          const idx_t *const SFEM_RESTRICT   colidx,
                          real_t *const SFEM_RESTRICT        values) {
    if (sfem::is_semistructured_type(element_type)) {
        if (!smesh::is_hex_ss_family(element_type)) {
            return linear_elasticity_ss_not_implemented("linear_elasticity_bsr", element_type);
        }
        const int level = smesh::semistructured_level(element_type);
        return affine_sshex8_elasticity_bsr(level, nelements, nnodes, elements, points, mu, lambda, rowptr, colidx, values);
    }

    switch (element_type) {
        case smesh::TET4: {
            return tet4_linear_elasticity_bsr(nelements, nnodes, elements, points, mu, lambda, rowptr, colidx, values);
        }
        case smesh::HEX8: {
            return affine_hex8_linear_elasticity_bsr(nelements, nnodes, elements, points, mu, lambda, rowptr, colidx, values);
        }
        default: {
            SFEM_ERROR("linear_elasticity_bsr is not implemented for type %s\n", type_to_string(element_type));
            return SFEM_FAILURE;
        }
    }
}

int linear_elasticity_bcrs_sym(const smesh::ElemType              element_type,
                               const ptrdiff_t                    nelements,
                               const ptrdiff_t                    nnodes,
                               idx_t **const SFEM_RESTRICT        elements,
                               geom_t **const SFEM_RESTRICT       points,
                               const real_t                       mu,
                               const real_t                       lambda,
                               const count_t *const SFEM_RESTRICT rowptr,
                               const idx_t *const SFEM_RESTRICT   colidx,
                               const ptrdiff_t                    block_stride,
                               real_t **const SFEM_RESTRICT       diag_values,
                               real_t **const SFEM_RESTRICT       off_diag_values) {
    if (sfem::is_semistructured_type(element_type)) {
        SFEM_ERROR("linear_elasticity_bcrs_sym not implemented for semi-structured element type %s\n",
                   type_to_string(element_type));
        return SFEM_FAILURE;
    }

    switch (element_type) {
        case smesh::HEX8: {
            return affine_hex8_linear_elasticity_crs_sym(
                    nelements, nnodes, elements, points, mu, lambda, rowptr, colidx, block_stride, diag_values, off_diag_values);
        }
        default: {
            SFEM_ERROR("linear_elasticity_bcrs_sym not implemented for type %s\n", type_to_string(element_type));
            return SFEM_FAILURE;
        }
    }
}

bool linear_elasticity_block_diag_sym_supported(const smesh::ElemType element_type) {
    if (sfem::is_semistructured_type(element_type)) {
        return smesh::is_hex_ss_family(element_type) || smesh::is_tet_ss_family(element_type);
    }
    return element_type == smesh::HEX8 || element_type == smesh::TET4;
}

int linear_elasticity_block_diag_sym_aos(const smesh::ElemType        element_type,
                                         const ptrdiff_t              nelements,
                                         const ptrdiff_t              nnodes,
                                         idx_t **const SFEM_RESTRICT  elements,
                                         geom_t **const SFEM_RESTRICT points,
                                         const real_t                 mu,
                                         const real_t                 lambda,
                                         real_t *const                out) {
    if (sfem::is_semistructured_type(element_type)) {
        if (smesh::is_hex_ss_family(element_type)) {
            const int level = smesh::semistructured_level(element_type);
            return affine_sshex8_linear_elasticity_block_diag_sym(level,
                                                                  nelements,
                                                                  nnodes,
                                                                  elements,
                                                                  points,
                                                                  mu,
                                                                  lambda,
                                                                  6,
                                                                  &out[0],
                                                                  &out[1],
                                                                  &out[2],
                                                                  &out[3],
                                                                  &out[4],
                                                                  &out[5]);
        }
        if (smesh::is_tet_ss_family(element_type)) {
            const int                           level = smesh::semistructured_level(element_type);
            sstet4_linear_elasticity_stencil_t *st    = nullptr;
            if (sstet4_linear_elasticity_stencil_create_from_points(level, nelements, elements, points, mu, lambda, &st) !=
                SFEM_SUCCESS) {
                return SFEM_FAILURE;
            }
            const int err = sstet4_linear_elasticity_block_diag_sym_stencil(
                    st, nelements, elements, 6, &out[0], &out[1], &out[2], &out[3], &out[4], &out[5]);
            sstet4_linear_elasticity_stencil_destroy(st);
            return err;
        }
        return linear_elasticity_ss_not_implemented("linear_elasticity_block_diag_sym_aos", element_type);
    }

    switch (element_type) {
        case smesh::HEX8: {
            return affine_hex8_linear_elasticity_block_diag_sym(
                    nelements, nnodes, elements, points, mu, lambda, 6, &out[0], &out[1], &out[2], &out[3], &out[4], &out[5]);
        }
        case smesh::TET4: {
            return tet4_linear_elasticity_block_diag_sym(
                    nelements, nnodes, elements, points, mu, lambda, 6, &out[0], &out[1], &out[2], &out[3], &out[4], &out[5]);
        }
        default: {
            SFEM_ERROR("linear_elasticity_block_diag_aos not implemented for type %s\n", type_to_string(element_type));
            return SFEM_FAILURE;
        }
    }
}

int linear_elasticity_block_diag_sym_soa(const smesh::ElemType        element_type,
                                         const ptrdiff_t              nelements,
                                         const ptrdiff_t              nnodes,
                                         idx_t **const SFEM_RESTRICT  elements,
                                         geom_t **const SFEM_RESTRICT points,
                                         const real_t                 mu,
                                         const real_t                 lambda,
                                         real_t **const SFEM_RESTRICT out) {
    if (sfem::is_semistructured_type(element_type)) {
        if (!smesh::is_hex_ss_family(element_type)) {
            return linear_elasticity_ss_not_implemented("linear_elasticity_block_diag_sym_soa", element_type);
        }
        const int level = smesh::semistructured_level(element_type);
        return affine_sshex8_linear_elasticity_block_diag_sym(
                level, nelements, nnodes, elements, points, mu, lambda, 1, out[0], out[1], out[2], out[3], out[4], out[5]);
    }

    switch (element_type) {
        case smesh::HEX8: {
            return affine_hex8_linear_elasticity_block_diag_sym(
                    nelements, nnodes, elements, points, mu, lambda, 1, out[0], out[1], out[2], out[3], out[4], out[5]);
        }
        default: {
            SFEM_ERROR("linear_elasticity_block_diag_sym_soa not implemented for type %s\n", type_to_string(element_type));
            return SFEM_FAILURE;
        }
    }
}

int linear_elasticity_objective_steps_aos(const smesh::ElemType             element_type,
                                          const ptrdiff_t                   nelements,
                                          const ptrdiff_t                   stride,
                                          const ptrdiff_t                   nnodes,
                                          idx_t **const SFEM_RESTRICT       elements,
                                          geom_t **const SFEM_RESTRICT      points,
                                          const real_t                      mu,
                                          const real_t                      lambda,
                                          const real_t *const SFEM_RESTRICT u,
                                          const real_t *const SFEM_RESTRICT inc,
                                          const int                         nsteps,
                                          const real_t *const               steps,
                                          real_t *const SFEM_RESTRICT       out) {
    if (sfem::is_semistructured_type(element_type)) {
        if (!smesh::is_hex_ss_family(element_type)) {
            return linear_elasticity_ss_not_implemented("linear_elasticity_objective_steps_aos", element_type);
        }
        const int level = smesh::semistructured_level(element_type);
        return sshex8_linear_elasticity_objective_steps(level,
                                                        nelements,
                                                        stride,
                                                        nnodes,
                                                        elements,
                                                        points,
                                                        mu,
                                                        lambda,
                                                        3,
                                                        &u[0],
                                                        &u[1],
                                                        &u[2],
                                                        3,
                                                        &inc[0],
                                                        &inc[1],
                                                        &inc[2],
                                                        nsteps,
                                                        steps,
                                                        out);
    }
    switch (element_type) {
        case smesh::HEX8: {
            return hex8_linear_elasticity_objective_steps(nelements,
                                                          stride,
                                                          nnodes,
                                                          elements,
                                                          points,
                                                          mu,
                                                          lambda,
                                                          3,
                                                          &u[0],
                                                          &u[1],
                                                          &u[2],
                                                          3,
                                                          &inc[0],
                                                          &inc[1],
                                                          &inc[2],
                                                          nsteps,
                                                          steps,
                                                          out);
        }
        default: {
            SFEM_ERROR("neohookean_objective_steps_aos not implemented for type %s\n", type_to_string(element_type));
        }
    }
    return SFEM_FAILURE;
}
