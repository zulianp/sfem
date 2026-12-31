"""The product on the FP64 matrix units (`sfem_cuda_TensorProductMatrixCoreApply.cuh`).

The entry point of a mesh launches it first, in double, on the elements
`plans.direct_assembly.matrix_core_apply_launch_admits` admits: the walk of the macro elements
(`emitters/device_walk.py`) once replaced that entry point and the launch with it, which left PROTEUS_HEX27 and
PROTEUS_HEX64 with 28 to 81 % of their rate on a GH200.
"""

import unittest

from codegen.framework.tests.test_device_block_diagonal import BOTH, _function, _generate, _operator

LAUNCH = "sfem::tensor_product::matrix_core_apply<"


class DeviceMatrixCoreApplyTest(unittest.TestCase):
    def _apply(self, material, element, geometry="i"):
        source = _operator(_generate(material, element, BOTH), material, element)
        return _function(source, "cu_%s_%s_apply_%s_msoa_in_order" % (material, element.lower(), geometry))

    def test_the_product_launches_the_matrix_units_first(self):
        for material, element in (
            ("linear_elasticity", "PROTEUS_HEX27"),
            ("neohookean_ogden", "PROTEUS_HEX27"),
            ("saint_venant_kirchhoff", "PROTEUS_HEX27"),
            ("saint_venant_kirchhoff", "PROTEUS_HEX64"),
        ):
            for geometry in ("i", "a"):
                with self.subTest(material=material, element=element, geometry=geometry):
                    entry = self._apply(material, element, geometry)
                    # Double only, in the order the nodes come in, and the walk where it is declined.
                    self.assertEqual(entry.count(LAUNCH), 1)
                    self.assertIn("nelements, elements, order, affine, ", entry)
                    self.assertLess(entry.index(LAUNCH), entry.index("sfem::codegen::walk("))
                    self.assertEqual(entry.count("sfem::codegen::walk("), 2)

    def test_not_where_it_does_not_pay(self):
        for material, element in (("linear_elasticity", "PROTEUS_HEX8"), ("mooney_rivlin_prony", "PROTEUS_HEX27")):
            with self.subTest(material=material, element=element):
                self.assertNotIn("matrix_core_apply", self._apply(material, element))


if __name__ == "__main__":
    unittest.main()
