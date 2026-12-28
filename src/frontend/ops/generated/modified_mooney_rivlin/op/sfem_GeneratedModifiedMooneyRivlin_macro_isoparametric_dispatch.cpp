#include "sfem_GeneratedModifiedMooneyRivlin_c_abi.hpp"

#ifndef SFEM_CODEGEN_PUBLIC_C_ABI
#define SFEM_CODEGEN_PUBLIC_C_ABI
#endif

static_assert((int)smesh::SMESH_FLOAT64 == (int)sizeof(double),
              "the generated kernels select their scalar by width");
static_assert((int)smesh::SMESH_FLOAT32 == (int)sizeof(float),
              "the generated kernels select their scalar by width");

extern "C" int modified_mooney_rivlin_proteus_quad4_apply_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int modified_mooney_rivlin_quad4_apply_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int modified_mooney_rivlin_proteus_quad4_apply_macro_i_msoa_team(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t element_begin,
    const ptrdiff_t element_end,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int modified_mooney_rivlin_quad4_apply_macro_i_msoa_team(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t element_begin,
    const ptrdiff_t element_end,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int modified_mooney_rivlin_hex8_apply_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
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
extern "C" int modified_mooney_rivlin_proteus_hex8_apply_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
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
extern "C" int modified_mooney_rivlin_hex8_apply_macro_i_msoa_team(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t element_begin,
    const ptrdiff_t element_end,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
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
extern "C" int modified_mooney_rivlin_proteus_hex8_apply_macro_i_msoa_team(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t element_begin,
    const ptrdiff_t element_end,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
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
extern "C" int modified_mooney_rivlin_proteus_quad4_gradient_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int modified_mooney_rivlin_quad4_gradient_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int modified_mooney_rivlin_hex8_gradient_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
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
extern "C" int modified_mooney_rivlin_proteus_hex8_gradient_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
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
extern "C" int modified_mooney_rivlin_proteus_quad4_hessian_block_diag_sym_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    void *const RSTR out1,
    void *const RSTR out2,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int modified_mooney_rivlin_quad4_hessian_block_diag_sym_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    void *const RSTR out1,
    void *const RSTR out2,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int modified_mooney_rivlin_hex8_hessian_block_diag_sym_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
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
extern "C" int modified_mooney_rivlin_proteus_hex8_hessian_block_diag_sym_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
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
extern "C" int modified_mooney_rivlin_proteus_quad4_hessian_diag_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    void *const RSTR out1,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int modified_mooney_rivlin_quad4_hessian_diag_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    void *const RSTR out1,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int modified_mooney_rivlin_hex8_hessian_diag_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    void *const RSTR out1,
    void *const RSTR out2,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int modified_mooney_rivlin_proteus_hex8_hessian_diag_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    void *const RSTR out1,
    void *const RSTR out2,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
);
extern "C" int modified_mooney_rivlin_proteus_quad4_objective_steps_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const int nsteps,
    const void *const RSTR steps,
    void *const RSTR value
);
extern "C" int modified_mooney_rivlin_quad4_objective_steps_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const int nsteps,
    const void *const RSTR steps,
    void *const RSTR value
);
extern "C" int modified_mooney_rivlin_hex8_objective_steps_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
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
extern "C" int modified_mooney_rivlin_proteus_hex8_objective_steps_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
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

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int modified_mooney_rivlin_apply_macro_2d_i_msoa(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const void *const RSTR hy,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  const enum smesh::PrimitiveType resolved_real_type =
      (real_type == smesh::SMESH_DEFAULT)
          ? smesh::TypeToEnum<real_t>::value()
          : real_type;
  switch (element_type) {
    case smesh::PROTEUS_QUAD4:
      return modified_mooney_rivlin_proteus_quad4_apply_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, h_stride, hx, hy, out_stride, outx, outy, sharing_threads, shared_nodes);
    case smesh::QUAD4:
      return modified_mooney_rivlin_quad4_apply_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, h_stride, hx, hy, out_stride, outx, outy, sharing_threads, shared_nodes);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "modified_mooney_rivlin_apply_macro_2d_i_msoa", (int)element_type, (int)real_type);
}

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int modified_mooney_rivlin_apply_macro_2d_i_msoa_team(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t element_begin,
        const ptrdiff_t element_end,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const void *const RSTR hy,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  const enum smesh::PrimitiveType resolved_real_type =
      (real_type == smesh::SMESH_DEFAULT)
          ? smesh::TypeToEnum<real_t>::value()
          : real_type;
  switch (element_type) {
    case smesh::PROTEUS_QUAD4:
      return modified_mooney_rivlin_proteus_quad4_apply_macro_i_msoa_team((int)resolved_real_type, level, nelements, element_begin, element_end, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, h_stride, hx, hy, out_stride, outx, outy, sharing_threads, shared_nodes);
    case smesh::QUAD4:
      return modified_mooney_rivlin_quad4_apply_macro_i_msoa_team((int)resolved_real_type, level, nelements, element_begin, element_end, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, h_stride, hx, hy, out_stride, outx, outy, sharing_threads, shared_nodes);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "modified_mooney_rivlin_apply_macro_2d_i_msoa_team", (int)element_type, (int)real_type);
}

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int modified_mooney_rivlin_apply_macro_3d_i_msoa(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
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
      return modified_mooney_rivlin_hex8_apply_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    case smesh::PROTEUS_HEX8:
      return modified_mooney_rivlin_proteus_hex8_apply_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "modified_mooney_rivlin_apply_macro_3d_i_msoa", (int)element_type, (int)real_type);
}

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int modified_mooney_rivlin_apply_macro_3d_i_msoa_team(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t element_begin,
        const ptrdiff_t element_end,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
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
      return modified_mooney_rivlin_hex8_apply_macro_i_msoa_team((int)resolved_real_type, level, nelements, element_begin, element_end, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    case smesh::PROTEUS_HEX8:
      return modified_mooney_rivlin_proteus_hex8_apply_macro_i_msoa_team((int)resolved_real_type, level, nelements, element_begin, element_end, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "modified_mooney_rivlin_apply_macro_3d_i_msoa_team", (int)element_type, (int)real_type);
}

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int modified_mooney_rivlin_gradient_macro_2d_i_msoa(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  const enum smesh::PrimitiveType resolved_real_type =
      (real_type == smesh::SMESH_DEFAULT)
          ? smesh::TypeToEnum<real_t>::value()
          : real_type;
  switch (element_type) {
    case smesh::PROTEUS_QUAD4:
      return modified_mooney_rivlin_proteus_quad4_gradient_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, out_stride, outx, outy, sharing_threads, shared_nodes);
    case smesh::QUAD4:
      return modified_mooney_rivlin_quad4_gradient_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, out_stride, outx, outy, sharing_threads, shared_nodes);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "modified_mooney_rivlin_gradient_macro_2d_i_msoa", (int)element_type, (int)real_type);
}

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int modified_mooney_rivlin_gradient_macro_3d_i_msoa(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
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
      return modified_mooney_rivlin_hex8_gradient_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, uz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    case smesh::PROTEUS_HEX8:
      return modified_mooney_rivlin_proteus_hex8_gradient_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, uz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "modified_mooney_rivlin_gradient_macro_3d_i_msoa", (int)element_type, (int)real_type);
}

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int modified_mooney_rivlin_hessian_block_diag_sym_macro_2d_i_msoa(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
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
    case smesh::PROTEUS_QUAD4:
      return modified_mooney_rivlin_proteus_quad4_hessian_block_diag_sym_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, out_stride, out0, out1, out2, sharing_threads, shared_nodes);
    case smesh::QUAD4:
      return modified_mooney_rivlin_quad4_hessian_block_diag_sym_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, out_stride, out0, out1, out2, sharing_threads, shared_nodes);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "modified_mooney_rivlin_hessian_block_diag_sym_macro_2d_i_msoa", (int)element_type, (int)real_type);
}

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int modified_mooney_rivlin_hessian_block_diag_sym_macro_3d_i_msoa(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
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
      return modified_mooney_rivlin_hex8_hessian_block_diag_sym_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, uz, out_stride, out0, out1, out2, out3, out4, out5, sharing_threads, shared_nodes);
    case smesh::PROTEUS_HEX8:
      return modified_mooney_rivlin_proteus_hex8_hessian_block_diag_sym_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, uz, out_stride, out0, out1, out2, out3, out4, out5, sharing_threads, shared_nodes);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "modified_mooney_rivlin_hessian_block_diag_sym_macro_3d_i_msoa", (int)element_type, (int)real_type);
}

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int modified_mooney_rivlin_hessian_diag_macro_2d_i_msoa(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const ptrdiff_t out_stride,
        void *const RSTR out0,
        void *const RSTR out1,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  const enum smesh::PrimitiveType resolved_real_type =
      (real_type == smesh::SMESH_DEFAULT)
          ? smesh::TypeToEnum<real_t>::value()
          : real_type;
  switch (element_type) {
    case smesh::PROTEUS_QUAD4:
      return modified_mooney_rivlin_proteus_quad4_hessian_diag_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, out_stride, out0, out1, sharing_threads, shared_nodes);
    case smesh::QUAD4:
      return modified_mooney_rivlin_quad4_hessian_diag_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, out_stride, out0, out1, sharing_threads, shared_nodes);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "modified_mooney_rivlin_hessian_diag_macro_2d_i_msoa", (int)element_type, (int)real_type);
}

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int modified_mooney_rivlin_hessian_diag_macro_3d_i_msoa(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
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
      return modified_mooney_rivlin_hex8_hessian_diag_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, uz, out_stride, out0, out1, out2, sharing_threads, shared_nodes);
    case smesh::PROTEUS_HEX8:
      return modified_mooney_rivlin_proteus_hex8_hessian_diag_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, uz, out_stride, out0, out1, out2, sharing_threads, shared_nodes);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "modified_mooney_rivlin_hessian_diag_macro_3d_i_msoa", (int)element_type, (int)real_type);
}

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int modified_mooney_rivlin_objective_steps_macro_2d_i_msoa(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const void *const RSTR hy,
        const int nsteps,
        const void *const RSTR steps,
        void *const RSTR value
) {
  const enum smesh::PrimitiveType resolved_real_type =
      (real_type == smesh::SMESH_DEFAULT)
          ? smesh::TypeToEnum<real_t>::value()
          : real_type;
  switch (element_type) {
    case smesh::PROTEUS_QUAD4:
      return modified_mooney_rivlin_proteus_quad4_objective_steps_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, h_stride, hx, hy, nsteps, steps, value);
    case smesh::QUAD4:
      return modified_mooney_rivlin_quad4_objective_steps_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, h_stride, hx, hy, nsteps, steps, value);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "modified_mooney_rivlin_objective_steps_macro_2d_i_msoa", (int)element_type, (int)real_type);
}

SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int modified_mooney_rivlin_objective_steps_macro_3d_i_msoa(
        const smesh::ElemType element_type,
        const enum smesh::PrimitiveType real_type,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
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
      return modified_mooney_rivlin_hex8_objective_steps_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, uz, h_stride, hx, hy, hz, nsteps, steps, value);
    case smesh::PROTEUS_HEX8:
      return modified_mooney_rivlin_proteus_hex8_objective_steps_macro_i_msoa((int)resolved_real_type, level, nelements, nnodes, macro_elements, points, c1, c2, kappa, u_stride, ux, uy, uz, h_stride, hx, hy, hz, nsteps, steps, value);
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch(
      "modified_mooney_rivlin_objective_steps_macro_3d_i_msoa", (int)element_type, (int)real_type);
}
