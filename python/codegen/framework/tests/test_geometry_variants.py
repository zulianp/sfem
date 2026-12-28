"""Where the packed kernels of an element take their geometry from, and how they walk a pack."""

import functools
import importlib
import tempfile
import unittest
from pathlib import Path

from codegen.framework.plans.geometry_variants import GeometryVariantPlan
from sfem import gen


@functools.lru_cache(maxsize=None)
def _operator(material, element):
    module = importlib.import_module("codegen.framework.materials.%s" % material)
    with tempfile.TemporaryDirectory() as out_dir:
        gen.generate(module.material, out_dir, elements=(element.upper(),), clean=True, matrix_formats=("bsr",))
        return (Path(out_dir) / "d3" / element / ("%s_%s_operator.cpp" % (material, element))).read_text()


def _kernel(source, name):
    """The definition of `name`, from its first line to the brace that closes it."""
    begin = source.index("int %s(\n" % name)
    return source[begin : source.index("\n}\n", begin)]


def _plan(**kwargs):
    return GeometryVariantPlan(emits_affine=True, emits_isoparametric=False, emits_packed=True, **kwargs)


class PackedGeometry(unittest.TestCase):
    def test_a_linear_simplex_reads_its_vertices(self):
        self.assertEqual(_plan(constant_p1=True).packed_geometry["affine"], "isoparametric")

    def test_the_cached_metric_stays(self):
        plan = _plan(constant_p1=True, cached_metric=object())
        self.assertEqual(plan.packed_geometry["affine"], "affine")

    def test_an_element_of_higher_order_keeps_its_modes(self):
        self.assertEqual(_plan().packed_geometry, {"affine": "affine", "isoparametric": "isoparametric"})


class PackedElementLoop(unittest.TestCase):
    def test_a_lane_of_a_linear_simplex_reads_the_pack(self):
        self.assertEqual(_plan(constant_p1=True).packed_element_loop, "merged")

    def test_the_others_stage_a_block(self):
        self.assertEqual(_plan().packed_element_loop, "staged")
        self.assertEqual(_plan(constant_p1=True, cached_metric=object()).packed_element_loop, "staged")

    def test_the_merged_loop_forms_the_jacobian_the_energy_reads(self):
        source = _operator("neohookean_ogden", "tet4")
        self.assertIn('#include "smesh_tet4_inline.hpp"', source)
        self.assertIn("smesh::tet4_adjugate_and_det(pack_x[node0], ", source)
        self.assertNotIn("s_t(pack_x[", source)

    def test_the_merged_loop_stages_its_outputs_only(self):
        source = _operator("neohookean_ogden", "tet4")
        for operation in ("gradient_packed", "gradient_packed_two_pass", "apply_packed"):
            with self.subTest(operation=operation):
                kernel = _kernel(source, "neohookean_ogden_tet4_%s_i_msoa_impl" % operation)
                self.assertIn("s_t bout_data[NS * NC][LANES];", kernel)
                for staged in ("bu_data", "bh_data", "bcoordinate_data", "badj0"):
                    self.assertNotIn(staged, kernel)

    def test_an_element_of_higher_order_is_staged(self):
        kernel = _kernel(_operator("neohookean_ogden", "tet10"), "neohookean_ogden_tet10_gradient_packed_a_msoa_impl")
        self.assertIn("bu_data", kernel)
        self.assertNotIn("LANES", kernel)


if __name__ == "__main__":
    unittest.main()
