#include "matrix_formats.hpp"

namespace sfem {
namespace codegen {

static const MatrixAssemblyDiagnostics saint_venant_kirchhoff_proteus_hex64_bsr_standard_matrix_assembly_diagnostics_data = {
  "bsr",
  "standard",
  "none",
  "standard_block_elements",
  "bsr",
  "rowptr_colidx",
  "node_major_row_component_column_component",
  "add_scatter",
  "requires_node_block_graph",
  "atomic_add",
  0,
  3,
  3,
  3,
  64,
  64,
  4096,
  1,
  192,
  192,
  36864,
  384,
  36864,
  73728,
  size_t(591360),
};

static const MatrixAssemblyDiagnostics saint_venant_kirchhoff_proteus_hex64_block_diag_sym_standard_matrix_assembly_diagnostics_data = {
  "block_diag_sym",
  "standard",
  "none",
  "unspecified",
  "block_diag_sym",
  "unspecified",
  "unspecified",
  "unspecified",
  "unspecified",
  "unspecified",
  0,
  1,
  1,
  1,
  192,
  192,
  36864,
  1,
  192,
  192,
  36864,
  384,
  384,
  73728,
  size_t(299520),
};

static const MatrixAssemblyDiagnostics *const saint_venant_kirchhoff_proteus_hex64_matrix_assembly_variants[2] = {
  &saint_venant_kirchhoff_proteus_hex64_bsr_standard_matrix_assembly_diagnostics_data,
  &saint_venant_kirchhoff_proteus_hex64_block_diag_sym_standard_matrix_assembly_diagnostics_data,
};

int saint_venant_kirchhoff_proteus_hex64_matrix_assembly_variant_count() {
  return 2;
}

const MatrixAssemblyDiagnostics *saint_venant_kirchhoff_proteus_hex64_matrix_assembly_variant(const int variant) {
  return (variant >= 0 && variant < 2) ? saint_venant_kirchhoff_proteus_hex64_matrix_assembly_variants[variant] : nullptr;
}

void saint_venant_kirchhoff_proteus_hex64_matrix_assembly_print_variant(const int variant, const ptrdiff_t nelements) {
  const MatrixAssemblyDiagnostics *const d = saint_venant_kirchhoff_proteus_hex64_matrix_assembly_variant(variant);
  if (d) {
    MatrixAssemblyDiagnostics_print("saint_venant_kirchhoff_proteus_hex64", d, nelements);
  }
}

} // namespace codegen
} // namespace sfem

extern "C" int saint_venant_kirchhoff_proteus_hex64_matrix_assembly_variant_count() {
  return sfem::codegen::saint_venant_kirchhoff_proteus_hex64_matrix_assembly_variant_count();
}

extern "C" const sfem_MatrixAssemblyDiagnostics *saint_venant_kirchhoff_proteus_hex64_matrix_assembly_variant(const int variant) {
  return sfem::codegen::saint_venant_kirchhoff_proteus_hex64_matrix_assembly_variant(variant);
}

extern "C" void saint_venant_kirchhoff_proteus_hex64_matrix_assembly_print_variant(const int variant, const ptrdiff_t nelements) {
  sfem::codegen::saint_venant_kirchhoff_proteus_hex64_matrix_assembly_print_variant(variant, nelements);
}
