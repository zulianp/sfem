#include "laplacian_cuda.hpp"

#include "hex8_laplacian_cuda.hpp"
#include "macro_tet4_laplacian_cuda.hpp"
#include "sshex8_laplacian_cuda.hpp"
#include "tet10_laplacian_cuda.hpp"
#include "tet4_laplacian_cuda.hpp"

#include <mpi.h>
#include <stdio.h>

int cu_laplacian_apply(const smesh::ElemType             element_type,
                       const ptrdiff_t                 nelements,
                       idx_t **const SFEM_RESTRICT     elements,
                       const ptrdiff_t                 fff_stride,
                       const void *const SFEM_RESTRICT fff,
                       const enum smesh::PrimitiveType             real_type_xy,
                       const void *const SFEM_RESTRICT x,
                       void *const SFEM_RESTRICT       y,
                       void                           *stream) {
    if (sfem::is_semistructured_type(element_type)) {
        if (!smesh::is_hex_ss_family(element_type)) {
            if (smesh::is_wedge_ss_family(element_type)) {
                SFEM_ERROR("cu_laplacian_apply: no kernel for WEDGE family (%s); hex-dominant apply is not implemented\n",
                           type_to_string(element_type));
            } else if (smesh::is_pyramid_ss_family(element_type)) {
                SFEM_ERROR("cu_laplacian_apply: no kernel for PYRAMID family (%s); hex-dominant apply is not implemented\n",
                           type_to_string(element_type));
            } else {
                SFEM_ERROR("cu_laplacian_apply: DEVICE SS Laplacian is HEX-family only (got %s)\n",
                           type_to_string(element_type));
            }
            return SFEM_FAILURE;
        }
        const int level = smesh::semistructured_level(element_type);
        return cu_affine_sshex8_laplacian_apply(level, nelements, elements, fff_stride, fff, real_type_xy, x, y, stream);
    }

    switch (element_type) {
        case smesh::TET4: {
            return cu_tet4_laplacian_apply(nelements, elements, fff_stride, fff, real_type_xy, x, y, stream);
        }
        case smesh::TET10: {
            return cu_tet10_laplacian_apply(nelements, elements, fff_stride, fff, real_type_xy, x, y, stream);
        }
        case smesh::MACRO_TET4: {
            return cu_macro_tet4_laplacian_apply(nelements, elements, fff_stride, fff, real_type_xy, x, y, stream);
        }
        case smesh::HEX8: {
            return cu_affine_hex8_laplacian_apply(nelements, elements, fff_stride, fff, real_type_xy, x, y, stream);
        }
        default: {
            SFEM_ERROR("cu_laplacian_apply: Invalid element type %s (code = %d)\n", type_to_string(element_type), element_type);
            return SFEM_FAILURE;
        }
    }
}

int cu_laplacian_diag(const smesh::ElemType             element_type,
                      const ptrdiff_t                 nelements,
                      idx_t **const SFEM_RESTRICT     elements,
                      const ptrdiff_t                 fff_stride,
                      const void *const SFEM_RESTRICT fff,
                      const enum smesh::PrimitiveType             real_type_xy,
                      void *const SFEM_RESTRICT       diag,
                      void                           *stream) {
    if (sfem::is_semistructured_type(element_type)) {
        const int level = smesh::semistructured_level(element_type);
        return cu_affine_sshex8_laplacian_diag(level, nelements, elements, fff_stride, fff, real_type_xy, diag, stream);
    }

    switch (element_type) {
        case smesh::TET4: {
            return cu_tet4_laplacian_diag(nelements, elements, fff_stride, fff, real_type_xy, diag, stream);
        }
        // case smesh::TET10: {
        //  return cu_tet10_laplacian_diag(nelements, elements, fff_stride, fff, real_type_xy, diag,
        // stream);
        // }
        case smesh::MACRO_TET4: {
            return cu_macro_tet4_laplacian_diag(nelements, elements, fff_stride, fff, real_type_xy, diag, stream);
        }
        case smesh::HEX8: {
            return cu_affine_hex8_laplacian_diag(nelements, elements, fff_stride, fff, real_type_xy, diag, stream);
        }
        default: {
            SFEM_ERROR("cu_laplacian_diag: Invalid element type %s (code = %d)\n", type_to_string(element_type), element_type);
            return SFEM_FAILURE;
        }
    }
}

int cu_laplacian_crs(const smesh::ElemType                element_type,
                     const ptrdiff_t                    nelements,
                     idx_t **const SFEM_RESTRICT        elements,
                     const ptrdiff_t                    fff_stride,
                     const void *const SFEM_RESTRICT    fff,
                     const count_t *const SFEM_RESTRICT rowptr,
                     const idx_t *const SFEM_RESTRICT   colidx,
                     const enum smesh::PrimitiveType                real_type,
                     void *const SFEM_RESTRICT          values,
                     void                              *stream) {
    switch (element_type) {
        case smesh::TET4: {
            return cu_tet4_laplacian_crs(nelements, elements, fff_stride, fff, rowptr, colidx, real_type, values, stream);
        }
        case smesh::HEX8: {
            return cu_affine_hex8_laplacian_crs(
                    0, nelements, elements, fff_stride, fff, rowptr, colidx, real_type, values, stream);
        }
        // case smesh::TET10: {
        //  return cu_tet10_laplacian_crs(nelements, elements, fff_stride, fff, rowptr, colidx, real_type,
        //  values,
        // stream);
        // }
        case smesh::MACRO_TET4: {
            return cu_macro_tet4_laplacian_crs(
                    nelements, elements, fff_stride, fff, rowptr, colidx, real_type, values, stream);
        }
        default: {
            if (smesh::is_semistructured_type(element_type) && smesh::is_hex_ss_family(element_type)) {
                return cu_affine_hex8_laplacian_crs(smesh::semistructured_level(element_type),
                                                    nelements,
                                                    elements,
                                                    fff_stride,
                                                    fff,
                                                    rowptr,
                                                    colidx,
                                                    real_type,
                                                    values,
                                                    stream);
            }
            SFEM_ERROR("cu_laplacian_crs: Invalid element type %s (code = %d)\n", type_to_string(element_type), element_type);
            return SFEM_FAILURE;
        }
    }
}

int cu_laplacian_crs_sym(const smesh::ElemType                element_type,
                         const ptrdiff_t                    nelements,
                         idx_t **const SFEM_RESTRICT        elements,
                         const ptrdiff_t                    fff_stride,
                         const void *const SFEM_RESTRICT    fff,
                         const count_t *const SFEM_RESTRICT rowptr,
                         const idx_t *const SFEM_RESTRICT   colidx,
                         const enum smesh::PrimitiveType                real_type,
                         void *const SFEM_RESTRICT          diag,
                         void *const SFEM_RESTRICT          offdiag,
                         void                              *stream) {
    switch (element_type) {
        case smesh::HEX8: {
            return cu_affine_hex8_laplacian_crs_sym(
                    nelements, elements, fff_stride, fff, rowptr, colidx, real_type, diag, offdiag, stream);
        }

        default: {
            SFEM_ERROR("cu_laplacian_crs_sym: Invalid element type %s (code = %d)\n", type_to_string(element_type), element_type);
            return SFEM_FAILURE;
        }
    }
}
