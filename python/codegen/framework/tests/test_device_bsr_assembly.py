"""The device's BSR assembly of PROTEUS_HEX64 (`hessian_bsr`, `hessian_bsr_psd`).

A block of threads per element, by the library's kernel (`sfem_cuda_TensorProductBSRHessian.cuh`,
`plans.direct_assembly.block_assembly_admits`): a thread per element holding the element matrix takes 16 to
20 times as long and runs out of memory at a million unknowns.  Both entry points launch it: the projected
tangent used to put the exact assembly back on a thread per element.
"""

import unittest

from codegen.framework.tests.test_device_block_diagonal import BOTH, _function, _generate, _operator


class DeviceBSRAssemblyTest(unittest.TestCase):
    def _entries(self, material, element, project=False):
        source = _operator(_generate(material, element, BOTH, project=project), material, element)
        self.assertNotIn("_assemble_impl", source)
        self.assertNotIn("element_matrix[", source)
        name = "cu_%s_%s_hessian_bsr_%%si_msoa" % (material, element.lower())
        return [_function(source, name % verb) for verb in (("", "psd_") if project else ("",))]

    def test_a_hexahedron_launches_the_library(self):
        for material, element in (("saint_venant_kirchhoff", "PROTEUS_HEX64"),):
            for project in (False, True):
                with self.subTest(material=material, element=element, project=project):
                    entries = self._entries(material, element, project)
                    for entry in entries:
                        # Double and float, and double into float values.
                        self.assertEqual(entry.count("return sfem::tensor_product::cuda::bsr_hessian<"), 3)
                    self.assertEqual([entry.count(", true>(") for entry in entries], [0, 3][: len(entries)])


if __name__ == "__main__":
    unittest.main()
