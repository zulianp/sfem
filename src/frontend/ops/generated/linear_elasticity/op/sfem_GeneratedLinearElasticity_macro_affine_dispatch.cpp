#include "sfem_GeneratedLinearElasticity_c_abi.hpp"

#ifndef SFEM_CODEGEN_PUBLIC_C_ABI
#define SFEM_CODEGEN_PUBLIC_C_ABI
#endif

static_assert((int)smesh::SMESH_FLOAT64 == (int)sizeof(double),
              "the generated kernels select their scalar by width");
static_assert((int)smesh::SMESH_FLOAT32 == (int)sizeof(float),
              "the generated kernels select their scalar by width");

extern "C" int linear_elasticity_hex8_apply_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const void *const RSTR hz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int linear_elasticity_proteus_hex8_apply_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const void *const RSTR hz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int linear_elasticity_tet4_apply_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const void *const RSTR hz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int linear_elasticity_hex8_apply_macro_a_msoa_team(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t element_begin,
    const ptrdiff_t element_end,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const void *const RSTR hz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int linear_elasticity_proteus_hex8_apply_macro_a_msoa_team(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t element_begin,
    const ptrdiff_t element_end,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const void *const RSTR hz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int linear_elasticity_tet4_apply_macro_a_msoa_team(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t element_begin,
    const ptrdiff_t element_end,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const void *const RSTR hz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int linear_elasticity_hex8_gradient_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int linear_elasticity_proteus_hex8_gradient_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int linear_elasticity_tet4_gradient_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int linear_elasticity_hex8_hessian_block_diag_sym_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    void *const RSTR out1,
    void *const RSTR out2,
    void *const RSTR out3,
    void *const RSTR out4,
    void *const RSTR out5,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int linear_elasticity_proteus_hex8_hessian_block_diag_sym_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    void *const RSTR out1,
    void *const RSTR out2,
    void *const RSTR out3,
    void *const RSTR out4,
    void *const RSTR out5,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    void *const RSTR out1,
    void *const RSTR out2,
    void *const RSTR out3,
    void *const RSTR out4,
    void *const RSTR out5,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int linear_elasticity_hex8_hessian_bsr_macro_a_msoa(
        const int scalar_bytes,
        const int values_bytes,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR g_jacs,
        const real_t lmbda,
        const real_t mu,
        const count_t *const RSTR rowptr,
        const idx_t *const RSTR colidx,
        void *const RSTR values,
        const count_t *const RSTR n2e_ptr,
        const element_idx_t *const RSTR n2e_idx
);
extern "C" int linear_elasticity_proteus_hex8_hessian_bsr_macro_a_msoa(
        const int scalar_bytes,
        const int values_bytes,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR g_jacs,
        const real_t lmbda,
        const real_t mu,
        const count_t *const RSTR rowptr,
        const idx_t *const RSTR colidx,
        void *const RSTR values,
        const count_t *const RSTR n2e_ptr,
        const element_idx_t *const RSTR n2e_idx
);
extern "C" int linear_elasticity_tet4_hessian_bsr_macro_a_msoa(
        const int scalar_bytes,
        const int values_bytes,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR g_jacs,
        const real_t lmbda,
        const real_t mu,
        const count_t *const RSTR rowptr,
        const idx_t *const RSTR colidx,
        void *const RSTR values,
        const count_t *const RSTR n2e_ptr,
        const element_idx_t *const RSTR n2e_idx
);
extern "C" int linear_elasticity_hex8_hessian_diag_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    void *const RSTR out1,
    void *const RSTR out2,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int linear_elasticity_proteus_hex8_hessian_diag_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    void *const RSTR out1,
    void *const RSTR out2,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int linear_elasticity_tet4_hessian_diag_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    void *const RSTR out1,
    void *const RSTR out2,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int linear_elasticity_hex8_objective_steps_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const void *const RSTR hz,
    const int nsteps,
    const void *const RSTR steps,
    void *const RSTR value
);
extern "C" int linear_elasticity_proteus_hex8_objective_steps_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const void *const RSTR hz,
    const int nsteps,
    const void *const RSTR steps,
    void *const RSTR value
);
extern "C" int linear_elasticity_tet4_objective_steps_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const void *const RSTR hz,
    const int nsteps,
    const void *const RSTR steps,
    void *const RSTR value
);

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int linear_elasticity_apply_macro_3d_a_msoa(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR g_jacs,
        const real_t lmbda,
        const real_t mu,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const void *const RSTR hy,
        const void *const RSTR hz,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        void *const RSTR outz,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  const enum smesh::PrimitiveType resolved_real_type =
      (real_type == smesh::SMESH_DEFAULT)
          ? smesh::TypeToEnum<real_t>::value()
          : real_type;
  switch (element_type) {
    case smesh::HEX8:
      return linear_elasticity_hex8_apply_macro_a_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, h_stride, hx, hy, hz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    case smesh::PROTEUS_HEX8:
      return linear_elasticity_proteus_hex8_apply_macro_a_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, h_stride, hx, hy, hz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    case smesh::TET4:
      return linear_elasticity_tet4_apply_macro_a_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, h_stride, hx, hy, hz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "linear_elasticity_apply_macro_3d_a_msoa", (int)element_type, (int)real_type);
}

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int linear_elasticity_apply_macro_3d_a_msoa_team(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t element_begin,
        const ptrdiff_t element_end,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR g_jacs,
        const real_t lmbda,
        const real_t mu,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const void *const RSTR hy,
        const void *const RSTR hz,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        void *const RSTR outz,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  const enum smesh::PrimitiveType resolved_real_type =
      (real_type == smesh::SMESH_DEFAULT)
          ? smesh::TypeToEnum<real_t>::value()
          : real_type;
  switch (element_type) {
    case smesh::HEX8:
      return linear_elasticity_hex8_apply_macro_a_msoa_team((int)resolved_real_type, level, nelements, element_begin, element_end, nnodes, macro_elements, g_jacs, lmbda, mu, h_stride, hx, hy, hz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    case smesh::PROTEUS_HEX8:
      return linear_elasticity_proteus_hex8_apply_macro_a_msoa_team((int)resolved_real_type, level, nelements, element_begin, element_end, nnodes, macro_elements, g_jacs, lmbda, mu, h_stride, hx, hy, hz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    case smesh::TET4:
      return linear_elasticity_tet4_apply_macro_a_msoa_team((int)resolved_real_type, level, nelements, element_begin, element_end, nnodes, macro_elements, g_jacs, lmbda, mu, h_stride, hx, hy, hz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "linear_elasticity_apply_macro_3d_a_msoa_team", (int)element_type, (int)real_type);
}

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int linear_elasticity_gradient_macro_3d_a_msoa(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR g_jacs,
        const real_t lmbda,
        const real_t mu,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        void *const RSTR outz,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  const enum smesh::PrimitiveType resolved_real_type =
      (real_type == smesh::SMESH_DEFAULT)
          ? smesh::TypeToEnum<real_t>::value()
          : real_type;
  switch (element_type) {
    case smesh::HEX8:
      return linear_elasticity_hex8_gradient_macro_a_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, u_stride, ux, uy, uz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    case smesh::PROTEUS_HEX8:
      return linear_elasticity_proteus_hex8_gradient_macro_a_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, u_stride, ux, uy, uz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    case smesh::TET4:
      return linear_elasticity_tet4_gradient_macro_a_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, u_stride, ux, uy, uz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "linear_elasticity_gradient_macro_3d_a_msoa", (int)element_type, (int)real_type);
}

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int linear_elasticity_hessian_block_diag_sym_macro_3d_a_msoa(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR g_jacs,
        const real_t lmbda,
        const real_t mu,
        const ptrdiff_t out_stride,
        void *const RSTR out0,
        void *const RSTR out1,
        void *const RSTR out2,
        void *const RSTR out3,
        void *const RSTR out4,
        void *const RSTR out5,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  const enum smesh::PrimitiveType resolved_real_type =
      (real_type == smesh::SMESH_DEFAULT)
          ? smesh::TypeToEnum<real_t>::value()
          : real_type;
  switch (element_type) {
    case smesh::HEX8:
      return linear_elasticity_hex8_hessian_block_diag_sym_macro_a_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, out_stride, out0, out1, out2, out3, out4, out5, sharing_threads, shared_nodes);
    case smesh::PROTEUS_HEX8:
      return linear_elasticity_proteus_hex8_hessian_block_diag_sym_macro_a_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, out_stride, out0, out1, out2, out3, out4, out5, sharing_threads, shared_nodes);
    case smesh::TET4:
      return linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, out_stride, out0, out1, out2, out3, out4, out5, sharing_threads, shared_nodes);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "linear_elasticity_hessian_block_diag_sym_macro_3d_a_msoa", (int)element_type, (int)real_type);
}

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int linear_elasticity_hessian_bsr_macro_3d_a_msoa(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const enum smesh::PrimitiveType values_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR g_jacs,
        const real_t lmbda,
        const real_t mu,
        const count_t *const RSTR rowptr,
        const idx_t *const RSTR colidx,
        void *const RSTR values,
        const count_t *const RSTR n2e_ptr,
        const element_idx_t *const RSTR n2e_idx
) {
  const enum smesh::PrimitiveType resolved_real_type =
      (real_type == smesh::SMESH_DEFAULT)
          ? smesh::TypeToEnum<real_t>::value()
          : real_type;
  const enum smesh::PrimitiveType resolved_values_type =
      (values_type == smesh::SMESH_DEFAULT)
          ? resolved_real_type
          : values_type;
  switch (element_type) {
    case smesh::HEX8:
      return linear_elasticity_hex8_hessian_bsr_macro_a_msoa((int)resolved_real_type, (int)resolved_values_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, rowptr, colidx, values, n2e_ptr, n2e_idx);
    case smesh::PROTEUS_HEX8:
      return linear_elasticity_proteus_hex8_hessian_bsr_macro_a_msoa((int)resolved_real_type, (int)resolved_values_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, rowptr, colidx, values, n2e_ptr, n2e_idx);
    case smesh::TET4:
      return linear_elasticity_tet4_hessian_bsr_macro_a_msoa((int)resolved_real_type, (int)resolved_values_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, rowptr, colidx, values, n2e_ptr, n2e_idx);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "linear_elasticity_hessian_bsr_macro_3d_a_msoa", (int)element_type, (int)real_type);
}

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int linear_elasticity_hessian_diag_macro_3d_a_msoa(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR g_jacs,
        const real_t lmbda,
        const real_t mu,
        const ptrdiff_t out_stride,
        void *const RSTR out0,
        void *const RSTR out1,
        void *const RSTR out2,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  const enum smesh::PrimitiveType resolved_real_type =
      (real_type == smesh::SMESH_DEFAULT)
          ? smesh::TypeToEnum<real_t>::value()
          : real_type;
  switch (element_type) {
    case smesh::HEX8:
      return linear_elasticity_hex8_hessian_diag_macro_a_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, out_stride, out0, out1, out2, sharing_threads, shared_nodes);
    case smesh::PROTEUS_HEX8:
      return linear_elasticity_proteus_hex8_hessian_diag_macro_a_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, out_stride, out0, out1, out2, sharing_threads, shared_nodes);
    case smesh::TET4:
      return linear_elasticity_tet4_hessian_diag_macro_a_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, out_stride, out0, out1, out2, sharing_threads, shared_nodes);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "linear_elasticity_hessian_diag_macro_3d_a_msoa", (int)element_type, (int)real_type);
}

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int linear_elasticity_objective_steps_macro_3d_a_msoa(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR g_jacs,
        const real_t lmbda,
        const real_t mu,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const void *const RSTR hy,
        const void *const RSTR hz,
        const int nsteps,
        const void *const RSTR steps,
        void *const RSTR value
) {
  const enum smesh::PrimitiveType resolved_real_type =
      (real_type == smesh::SMESH_DEFAULT)
          ? smesh::TypeToEnum<real_t>::value()
          : real_type;
  switch (element_type) {
    case smesh::HEX8:
      return linear_elasticity_hex8_objective_steps_macro_a_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, u_stride, ux, uy, uz, h_stride, hx, hy, hz, nsteps, steps, value);
    case smesh::PROTEUS_HEX8:
      return linear_elasticity_proteus_hex8_objective_steps_macro_a_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, u_stride, ux, uy, uz, h_stride, hx, hy, hz, nsteps, steps, value);
    case smesh::TET4:
      return linear_elasticity_tet4_objective_steps_macro_a_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, u_stride, ux, uy, uz, h_stride, hx, hy, hz, nsteps, steps, value);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "linear_elasticity_objective_steps_macro_3d_a_msoa", (int)element_type, (int)real_type);
}
