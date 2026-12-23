#include "matrix_formats.hpp"

namespace sfem {
namespace codegen {

static const MatrixAssemblyDiagnostics continued_mooney_rivlin_prony_proteus_hex8_bsr_standard_matrix_assembly_diagnostics_data = {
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
  8,
  8,
  64,
  1,
  24,
  24,
  576,
  48,
  576,
  1152,
  size_t(9408),
};

static const MatrixAssemblyDiagnostics continued_mooney_rivlin_prony_proteus_hex8_block_diag_sym_standard_matrix_assembly_diagnostics_data = {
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
  24,
  24,
  576,
  1,
  24,
  24,
  576,
  48,
  48,
  1152,
  size_t(5184),
};

static const MatrixAssemblyDiagnostics *const continued_mooney_rivlin_prony_proteus_hex8_matrix_assembly_variants[2] = {
  &continued_mooney_rivlin_prony_proteus_hex8_bsr_standard_matrix_assembly_diagnostics_data,
  &continued_mooney_rivlin_prony_proteus_hex8_block_diag_sym_standard_matrix_assembly_diagnostics_data,
};

int continued_mooney_rivlin_prony_proteus_hex8_matrix_assembly_variant_count() {
  return 2;
}

const MatrixAssemblyDiagnostics *continued_mooney_rivlin_prony_proteus_hex8_matrix_assembly_variant(const int variant) {
  return (variant >= 0 && variant < 2) ? continued_mooney_rivlin_prony_proteus_hex8_matrix_assembly_variants[variant] : nullptr;
}

void continued_mooney_rivlin_prony_proteus_hex8_matrix_assembly_print_variant(const int variant, const ptrdiff_t nelements) {
  const MatrixAssemblyDiagnostics *const d = continued_mooney_rivlin_prony_proteus_hex8_matrix_assembly_variant(variant);
  if (d) {
    MatrixAssemblyDiagnostics_print("continued_mooney_rivlin_prony_proteus_hex8", d, nelements);
  }
}

} // namespace codegen
} // namespace sfem

extern "C" int continued_mooney_rivlin_prony_proteus_hex8_matrix_assembly_variant_count() {
  return sfem::codegen::continued_mooney_rivlin_prony_proteus_hex8_matrix_assembly_variant_count();
}

extern "C" const sfem_MatrixAssemblyDiagnostics *continued_mooney_rivlin_prony_proteus_hex8_matrix_assembly_variant(const int variant) {
  return sfem::codegen::continued_mooney_rivlin_prony_proteus_hex8_matrix_assembly_variant(variant);
}

extern "C" void continued_mooney_rivlin_prony_proteus_hex8_matrix_assembly_print_variant(const int variant, const ptrdiff_t nelements) {
  sfem::codegen::continued_mooney_rivlin_prony_proteus_hex8_matrix_assembly_print_variant(variant, nelements);
}
