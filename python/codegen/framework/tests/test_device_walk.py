"""The device's walks over macro elements and meshes (`macro_walk.cuh`), and what is handed to them.

Each of these was measured on a GH200 against the handwritten kernel it replaces: a warp adds its numbers in
the order of their places, a mesh of HEX8 is read in another order of its nodes instead of being copied into
it, an energy at the state alone reads no direction, and a trilinear element takes one integration point at a
time, also where the material keeps fields at the points.
"""

import functools
import importlib
import re
import tempfile
import unittest
from pathlib import Path

from sfem import gen


@functools.lru_cache(maxsize=None)
def _generate(material, element, formats=("bsr", "block_diag_sym")):
    module = importlib.import_module("codegen.framework.materials.%s" % material)
    with tempfile.TemporaryDirectory() as out_dir:
        gen.generate(module.material, out_dir, elements=(element,), clean=True, matrix_formats=formats, target="cuda")
        root = Path(out_dir)
        return {str(path.relative_to(root)): path.read_text() for path in root.rglob("*") if path.is_file()}


def _operator(material, element):
    element = element.lower()
    return _generate(material, element.upper())["d3/%s/cuda/%s_%s_operator.cu" % (element, material, element)]


def _function(source, name):
    """The definition of `name`, from its first line to the brace that closes it."""
    begin = source.index("%s(\n" % name)
    return source[begin : source.index("\n}\n", begin)]


def _structure(source, name):
    begin = source.index("struct %s {" % name)
    return source[begin : source.index("\n};\n", begin)]


class NodeOrderTest(unittest.TestCase):
    ENTRY = "cu_linear_elasticity_proteus_hex8_%s_a_msoa"

    def test_a_mesh_entry_forwards_to_the_one_that_takes_an_order(self):
        source = _operator("linear_elasticity", "PROTEUS_HEX8")
        for operation in ("gradient", "apply", "hessian_diag", "hessian_block_diag_sym", "objective_steps"):
            with self.subTest(operation=operation):
                name = self.ENTRY % operation
                twin, plain = _function(source, name + "_in_order"), _function(source, name)
                self.assertIn("const int *const RSTR order", twin)
                self.assertIn("sfem::codegen::walk(kernel, nelements, 1, ", twin)
                self.assertNotIn("sfem::codegen::walk(", plain)
                self.assertEqual(plain.count("return %s_in_order(" % name), 1)

    def test_a_hexahedron_of_another_order_launches_no_copy_of_its_nodes(self):
        source = _operator("linear_elasticity", "HEX8")
        for operation in ("gradient", "apply", "hessian_diag", "hessian_block_diag_sym", "objective_steps"):
            with self.subTest(operation=operation):
                entry = _function(source, "cu_linear_elasticity_hex8_%s_a_msoa" % operation)
                self.assertNotIn("permute_connectivity", entry)
                self.assertIn("static constexpr int order[8] = {0, 1, 3, 2, 4, 5, 7, 6};", entry)

    def test_the_host_dispatchers_do_not_know_the_twins(self):
        for name, text in _generate("linear_elasticity", "PROTEUS_HEX8").items():
            if name.startswith("op/"):
                self.assertNotIn("_in_order", text, name)


class OrderedAdditionsTest(unittest.TestCase):
    def test_every_walk_and_the_matrix_add_through_the_warp(self):
        walk = (Path(__file__).parents[1] / "emitters" / "device_walk.py").read_text()
        self.assertIn("struct WarpScatter {", walk)
        source = _generate("linear_elasticity", "PROTEUS_HEX8")
        pairs = next(text for name, text in source.items() if name.endswith("pair_assembly.cuh"))
        self.assertIn("using BlockScatter = WarpScatter<typename K::scalar, K::NC * K::NC, count_t>;", pairs)
        kernel = pairs[pairs.index("__global__ void pairs_kernel(") : pairs.index("void assemble_pairs(")]
        self.assertIn("scatter.add(matrix, block[b], w);", kernel)
        # A thread that left the kernel would leave its warp waiting for the numbers it never hands over.
        self.assertNotIn("return;", kernel)
        self.assertNotIn("continue;", kernel)

    def test_plain_hexahedra_are_assembled_by_node_rows(self):
        """A thread per element took 10.1 ms where one per element and node takes 7.3 (5.3 M dofs, GH200)."""
        source = _generate("linear_elasticity", "PROTEUS_HEX8")
        pairs = next(text for name, text in source.items() if name.endswith("pair_assembly.cuh"))
        self.assertIn("return K::NS == 8 && K::NC == 3;", pairs)
        assemble = pairs[pairs.index("void assemble_pairs(") : pairs.index("void assemble_lattice(")]
        self.assertLess(assemble.index("if constexpr (by_node_rows<K>())"), assemble.index("node_rows_kernel<K, v_t><<<"))
        self.assertLess(assemble.index("node_rows_kernel<K, v_t><<<"), assemble.index("pairs_kernel<K, false, v_t><<<"))


class PointByPointTest(unittest.TestCase):
    def _bodies(self, material, element="PROTEUS_HEX8"):
        source = _operator(material, element)
        names = re.findall(r"^struct (\w+_kernel) \{", source, re.M)
        return {name: _structure(source, name) for name in names}

    def test_a_trilinear_element_takes_one_point_at_a_time(self):
        bodies = self._bodies("neohookean_ogden")
        self.assertTrue(bodies)
        for name, body in bodies.items():
            with self.subTest(kernel=name):
                self.assertIn("const TrilinearPoint<s_t> at_q(q);", body)
                self.assertNotIn("of_the_rule", body)

    def test_the_fields_of_the_points_are_read_at_the_point(self):
        for material in ("mooney_rivlin_prony", "neohookean_kelvin_voigt"):
            bodies = self._bodies(material)
            of_fields = [body for body in bodies.values() if "nelements" in body]
            self.assertTrue(of_fields)
            for body in of_fields:
                self.assertIn("const ptrdiff_t of_the_rule = NQ * of_a_point;", body)
                self.assertIn("const ptrdiff_t nelements = of_the_rule, evb = element + q * of_a_point;", body)
                # Of the whole rule before the block's own NQ of one hides it.
                self.assertLess(body.index("of_the_rule = NQ"), body.index("static constexpr int NQ = 1;"))


if __name__ == "__main__":
    unittest.main()
