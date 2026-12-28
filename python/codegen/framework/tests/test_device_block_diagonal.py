"""The device's symmetric diagonal blocks (`hessian_block_diag_sym`).

A device forms them with a kernel of their own and no element matrix.  An element with a closed form
or a lattice walks its macro elements (`macro_walk.cuh`), as its gradient does.  One of high order takes
a thread per element and point (`plans.nodal_diagonal.forms_blocks_by_points`): a simplex through the
generated `*_block_diag_sym_impl`, a hexahedron through `sfem_cuda_TensorProductBlockDiagonal.cuh`.  The
BSR assembly beside it is what it is without the format, which the thread-per-point assembly of TET10
used to lose to it.
"""

import dataclasses
import functools
import importlib
import tempfile
import unittest
from pathlib import Path

from sfem import gen


@functools.lru_cache(maxsize=None)
def _generate(material, element, formats, project=False):
    module = importlib.import_module("codegen.framework.materials.%s" % material)
    generator = dataclasses.replace(module.material, tangent_projection=project)
    with tempfile.TemporaryDirectory() as out_dir:
        gen.generate(generator, out_dir, elements=(element,), clean=True, matrix_formats=formats, target="cuda")
        root = Path(out_dir)
        return {str(path.relative_to(root)): path.read_text() for path in root.rglob("*") if path.is_file()}


BOTH = ("bsr", "block_diag_sym")


def _operator(files, material, element):
    element = element.lower()
    return files["d3/%s/cuda/%s_%s_operator.cu" % (element, material, element)]


def _function(source, name):
    """The definition of `name`, from its first line to the brace that closes it."""
    begin = source.index("%s(\n" % name)
    return source[begin : source.index("\n}\n", begin)]


class DeviceBlockDiagonalTest(unittest.TestCase):
    def test_a_simplex_adds_its_nodes_blocks_a_thread_per_point(self):
        source = _operator(_generate("neohookean_ogden", "TET10", BOTH), "neohookean_ogden", "TET10")
        kernel = _function(source, "neohookean_ogden_tet10_hessian_i_msoa_block_diag_sym_impl")
        self.assertIn("sfem::cooperative::node_blocks_sym<s_t, NS, NQ, NC, ND>(count, T, grad_ref, ev, values);", kernel)
        for absent in ("element_matrix", "rowptr", "row_map", "touches"):
            self.assertNotIn(absent, kernel)
        self.assertIn('extern "C" int cu_neohookean_ogden_tet10_hessian_block_diag_sym_i_msoa(', source)

    def test_the_bsr_assembly_of_a_simplex_does_not_change(self):
        for material in ("neohookean_ogden", "linear_elasticity"):
            with self.subTest(material=material):
                name = "%s_tet10_hessian_i_msoa_assemble_impl" % material
                alone = _function(_operator(_generate(material, "TET10", ("bsr",)), material, "TET10"), name)
                beside = _function(_operator(_generate(material, "TET10", BOTH), material, "TET10"), name)
                self.assertEqual(alone, beside)
                self.assertIn("sfem::cooperative::pair_blocks_bsr<", beside)

    def test_a_hexahedron_of_high_order_launches_the_library(self):
        files = _generate("neohookean_ogden", "PROTEUS_HEX27", BOTH)
        source = _operator(files, "neohookean_ogden", "PROTEUS_HEX27")
        entry = _function(source, "cu_neohookean_ogden_proteus_hex27_hessian_block_diag_sym_i_msoa")
        self.assertEqual(entry.count("return sfem::tensor_product::cuda::block_diag_sym<"), 2)
        self.assertNotIn("scatter_block_diag_sym", source)
        header = files["d3/cuda/neohookean_ogden_d3_tensor_product_hessian.cuh"]
        self.assertIn('#include "sfem_cuda_TensorProductBlockDiagonal.cuh"', header)

    def test_a_form_without_a_state_launches_the_library_without_one(self):
        source = _operator(_generate("linear_elasticity", "PROTEUS_HEX27", BOTH), "linear_elasticity", "PROTEUS_HEX27")
        entry = _function(source, "cu_linear_elasticity_proteus_hex27_hessian_block_diag_sym_i_msoa")
        self.assertEqual(entry.count("return sfem::tensor_product::cuda::block_diag_sym<"), 2)
        self.assertEqual(entry.count("0, nullptr, nullptr, nullptr, "), 2)
        self.assertNotIn("scatter_block_diag_sym", source)

    def test_an_element_with_a_lattice_walks_its_macro_elements(self):
        for material, element, geometry in (
            ("neohookean_ogden", "PROTEUS_HEX8", "i"),
            ("linear_elasticity", "PROTEUS_HEX8", "a"),
            ("neohookean_ogden", "TET4", "a"),
        ):
            with self.subTest(material=material, element=element):
                source = _operator(_generate(material, element, BOTH), material, element)
                for operation in ("diag", "block_diag_sym"):
                    name = "cu_%s_%s_hessian_%s_%%s%s_msoa" % (material, element.lower(), operation, geometry)
                    of_mesh, of_macro = _function(source, name % ""), _function(source, name % "macro_")
                    if element.startswith("PROTEUS_"):  # The entry that takes an order of the nodes has the kernel.
                        self.assertIn("return %s_in_order(" % (name % ""), of_mesh)
                        of_mesh = _function(source, (name % "") + "_in_order")
                    self.assertIn("sfem::codegen::walk(kernel, nelements, 1, ", of_mesh)
                    self.assertIn("sfem::codegen::walk(kernel, nelements, level, ", of_macro)
                self.assertNotIn("scatter_block_diag_sym", source)

    def test_a_scalar_operator_assembles_crs_as_blocks_of_one_row(self):
        name = "op/cuda/sfem_GeneratedLaplace_cuda.cpp"
        wrapper = _generate("laplace", "PROTEUS_HEX8", BOTH)[name]
        crs = wrapper[wrapper.index("::hessian_crs(") :]
        self.assertIn("return hessian_bsr(x, rowptr, colidx, values);", crs[: crs.index("\n  }\n")])
        vector = _generate("linear_elasticity", "PROTEUS_HEX8", BOTH)["op/cuda/sfem_GeneratedLinearElasticity_cuda.cpp"]
        crs = vector[vector.index("::hessian_crs(") :]
        self.assertNotIn("hessian_bsr", crs[: crs.index("\n  }\n")])

    def test_integration_point_fields_are_read_at_the_point(self):
        # Without them the blocks came from the element matrix, 14 to 29 products on a GH200.
        files = _generate("mooney_rivlin_prony", "PROTEUS_HEX27", BOTH)
        entry = _function(
            _operator(files, "mooney_rivlin_prony", "PROTEUS_HEX27"),
            "cu_mooney_rivlin_prony_proteus_hex27_hessian_block_diag_sym_i_msoa",
        )
        self.assertEqual(entry.count("return sfem::tensor_product::cuda::block_diag_sym<"), 2)
        self.assertIn("{{(const double *)iso_history}}, u_stride", entry)
        header = files["d3/cuda/mooney_rivlin_prony_d3_tensor_product_hessian.cuh"]
        self.assertIn("return field == 0 ? 6 : 0; }", header)
        self.assertIn("const s_t *const RSTR iso_history_qp = qp + 0;", header)

    def test_the_projected_blocks_are_a_second_entry_point(self):
        files = _generate("neohookean_ogden", "PROTEUS_HEX8", BOTH, project=True)
        source = _operator(files, "neohookean_ogden", "PROTEUS_HEX8")
        exact = _function(source, "cu_neohookean_ogden_proteus_hex8_hessian_block_diag_sym_i_msoa_in_order")
        projected = _function(source, "cu_neohookean_ogden_proteus_hex8_hessian_block_diag_sym_psd_i_msoa")
        self.assertIn("sfem::codegen::walk(", exact)
        self.assertEqual(projected.count(", true>("), 2)
        header = files["d3/cuda/neohookean_ogden_d3_tensor_product_hessian.cuh"]
        self.assertIn("project_abs_symmetric_call<s_t, 9>(D);", header)

        simplex = _operator(_generate("neohookean_ogden", "TET10", BOTH, project=True), "neohookean_ogden", "TET10")
        self.assertIn('extern "C" int cu_neohookean_ogden_tet10_hessian_block_diag_sym_psd_i_msoa(', simplex)
        self.assertIn("neohookean_ogden_tet10_hessian_i_msoa_block_diag_sym_impl<double, geom_t, true><<<", simplex)

    def test_the_blocks_are_generated_without_another_format(self):
        for element in ("TET10", "PROTEUS_HEX8"):
            with self.subTest(element=element):
                source = _operator(_generate("neohookean_ogden", element, ("block_diag_sym",)), "neohookean_ogden", element)
                self.assertIn("_hessian_block_diag_sym_i_msoa(", source)
                self.assertNotIn("_assemble_impl", source)


if __name__ == "__main__":
    unittest.main()
