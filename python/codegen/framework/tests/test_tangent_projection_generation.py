"""The BSR assembly on the projected tangent is opt-in, and what it publishes when opted into.

A material that asks for it (`CodeGenerator.tangent_projection`) gives its element-matrix
kernel and its assembly a `PROJECT` template flag that projects each point's tangent D to
positive semidefinite (`project_abs_symmetric`), publishes the assembly with the flag on
as a second entry point, `<unit>_<element>_hessian_bsr_psd_<geometry>`, and gives its Op
the switch to it (`Op::set_tangent_projection`).  The exact assembly instantiates the flag
off, so it is the kernel it was.  These tests pin both halves: that asking nothing changes
nothing, and that asking produces exactly that.

The numerical check is the library's `sfem_TangentProjectionTest` and the torsion case.
"""

import dataclasses
import importlib
import os
import re
import sys
import unittest


MATERIALS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "materials"
)


def _material(name):
    if MATERIALS not in sys.path:
        sys.path.insert(0, MATERIALS)
    return importlib.import_module(name).material


def _generate(name, element, opt_in, target="openmp"):
    import tempfile

    from sfem import gen

    material = dataclasses.replace(_material(name), tangent_projection=opt_in)
    with tempfile.TemporaryDirectory() as out_dir:
        result = gen.generate(material, out_dir, elements=(element,), clean=True, target=target)
        files = {}
        for path in result.sources:
            relative = os.path.relpath(path, out_dir)
            relative = relative[3:] if relative.startswith("../") else relative
            with open(path, encoding="utf-8") as handle:
                files[relative] = handle.read()
        return files


def _entry_point(source, name):
    """The definition of `extern "C" int <name>(`, to its closing brace at column zero."""
    start = source.index('extern "C" int %s(' % name)
    return source[start : source.index("\n}\n", start) + 3]


class TangentProjectionGenerationTest(unittest.TestCase):
    _cache = {}

    def files(self, element, opt_in):
        key = (element, opt_in)
        if key not in self._cache:
            self._cache[key] = _generate("neohookean_ogden", element, opt_in)
        return self._cache[key]

    def test_it_is_off_by_default(self):
        from sfem import gen

        defaults = {f.name: f.default for f in dataclasses.fields(gen.CodeGenerator)}
        self.assertFalse(defaults["tangent_projection"])
        self.assertFalse(_material("mooney_rivlin_kelvin_voigt").tangent_projection)

    def test_a_residual_has_none(self):
        """Its tangent is not symmetric, and the flag used to be ignored there."""
        with self.assertRaises(ValueError):
            dataclasses.replace(_material("mooney_rivlin_kelvin_voigt"), tangent_projection=True)

    def test_every_nonlinear_energy_of_the_library_has_one(self):
        for name in (
            "neohookean_ogden",
            "neohookean_kelvin_voigt",
            "stable_neohookean",
            "modified_mooney_rivlin",
            "saint_venant_kirchhoff",
            "mooney_rivlin_prony",
            "continued_mooney_rivlin_prony",
        ):
            with self.subTest(material=name):
                self.assertTrue(_material(name).tangent_projection)

    def test_it_needs_the_bsr_format(self):
        from codegen.framework.plans.matrix_formats import matrix_format_plan_from_request

        with self.assertRaises(ValueError):
            matrix_format_plan_from_request(("crs",), tangent_projection=True)

    def test_a_run_without_bsr_leaves_the_materials_own_out(self):
        """The setting is the material's, the formats are the run's; asked for both, the run refuses."""
        import tempfile

        from sfem import gen

        material = _material("neohookean_ogden")
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(material, out_dir, elements=("TET4",), matrix_formats=("crs",))
            for path in result.sources:
                with open(path, encoding="utf-8") as handle:
                    self.assertNotIn("PROJECT", handle.read(), path)
            with self.assertRaises(ValueError):
                gen.generate(material, out_dir, elements=("TET4",), matrix_formats=("crs",), tangent_projection=True)

    def test_nothing_is_emitted_unless_asked(self):
        for name, source in self.files("TET10", False).items():
            for absent in ("PROJECT", "_psd_", "project_abs_symmetric", "TangentProjection"):
                with self.subTest(file=name, absent=absent):
                    self.assertNotIn(absent, source)

    def test_the_element_matrix_projects_its_points_in_lockstep(self):
        """On the host every point's tangent is gathered, the element's points are projected
        together across SIMD lanes, and then contracted; the exact loop is the other branch."""
        source = self.files("TET10", True)["d3/neohookean_ogden_d3_simplex_hessian.hpp"]
        self.assertIn('#include "sfem_TangentProjection.hpp"', source)
        self.assertIn("template <typename s_t, int NQ, int NS, bool PROJECT = false>", source)
        self.assertIn("if constexpr (PROJECT) {\n    s_t Dq[NQ * 81];", source)
        self.assertIn("project_abs_symmetric_lanes<s_t, 9, NQ>(Dq);", source)
        self.assertNotIn("project_abs_symmetric<s_t, 9>(D);", source)
        projected = source[source.index("if constexpr (PROJECT) {") : source.index("} else {")]
        exact = source[source.index("} else {") :]
        self.assertEqual(projected.count("point_test_symmetric_scalar"), 1)
        self.assertEqual(exact.count("point_test_symmetric_scalar"), 1)
        self.assertNotIn("Dq", exact)

    def test_the_projected_assembly_is_a_second_entry_point(self):
        source = self.files("TET10", True)["d3/tet10/neohookean_ogden_tet10_operator.cpp"]
        exact = _entry_point(source, "neohookean_ogden_tet10_hessian_bsr_i_msoa")
        projected = _entry_point(source, "neohookean_ogden_tet10_hessian_bsr_psd_i_msoa")
        self.assertNotIn("true>", exact)
        self.assertEqual(len(re.findall(r", geom_t, 1, true>\(", projected)), 3)
        self.assertEqual(
            projected.replace("_hessian_bsr_psd_", "_hessian_bsr_").replace(", 1, true>(", ", 1>("),
            exact,
        )
        self.assertIn("int FORMAT, bool PROJECT = false>", source)
        self.assertIn("direct_hessian_reference_element_matrix<s_t, NQ, NS, PROJECT>(", source)

    def test_the_exact_assembly_is_unchanged(self):
        """The exact entry point and the kernels it instantiates read the same with the
        flag off: only the template parameter list and the hook are new."""
        plain = self.files("TET10", False)["d3/tet10/neohookean_ogden_tet10_operator.cpp"]
        opted = self.files("TET10", True)["d3/tet10/neohookean_ogden_tet10_operator.cpp"]
        name = "neohookean_ogden_tet10_hessian_bsr_i_msoa"
        self.assertEqual(_entry_point(plain, name), _entry_point(opted, name))

    def test_the_closed_form_projects_through_the_generic_kernel(self):
        """TET4 folds its point tangent into a closed form, which has none to project: projected, it
        calls the generic per-point kernel at its one point, with its constant gradients; the exact
        assembly keeps the closed form."""
        files = self.files("TET4", True)
        source = files["d3/tet4/neohookean_ogden_tet4_operator.cpp"]
        self.assertIn('extern "C" int neohookean_ogden_tet4_hessian_bsr_psd_a_msoa(', source)
        body = source[source.index("if constexpr (PROJECT) {") :]
        self.assertIn("const s_t projected_grad_ref_x[NS] = {s_t(-1), s_t(1), s_t(0), s_t(0)};", body)
        self.assertIn("const s_t projected_q_weight[1] = {s_t(1) / s_t(6)};", body)
        self.assertIn("direct_hessian_reference_element_matrix<s_t, NQ, NS, PROJECT>(", body)
        exact = body[body.index("} else {") :]
        self.assertIn("tet4_direct_hessian_element_matrix<s_t, NS>(", exact)
        self.assertIn("tangent_projection_supported", files["op/sfem_NeoHookeanOgden.hpp"])
        op = files["op/sfem_NeoHookeanOgden.cpp"]
        self.assertIn("return neohookean_ogden_hessian_bsr_psd_3d_a_msoa(", op)

    def test_the_tensor_product_point_tangent_is_projected(self):
        files = self.files("HEX8", True)
        hessian = files["d3/neohookean_ogden_d3_tensor_product_hessian.hpp"]
        # Both walks: the point walk projects the element's points, the slab walk a slab's.
        self.assertIn("project_abs_symmetric_lanes<s_t, 9, NQ>(Dq);", hessian)
        self.assertIn("project_abs_symmetric_lanes<s_t, 9, NP>(Dp);", hessian)
        self.assertNotIn("project_abs_symmetric<s_t, 9>(D);", hessian)
        # HEX8 reaches its PROTEUS twin through the node permutation, projected or not.
        operator = files["d3/hex8/neohookean_ogden_hex8_operator.cpp"]
        self.assertIn("neohookean_ogden_proteus_hex8_hessian_bsr_psd_i_msoa(", operator)

    def test_the_op_switches_to_the_projected_assembly(self):
        files = self.files("TET10", True)
        header = files["op/sfem_NeoHookeanOgden.hpp"]
        source = files["op/sfem_NeoHookeanOgden.cpp"]
        self.assertIn("bool tangent_projection_supported() const override;", header)
        self.assertIn("void set_tangent_projection(const bool on) override;", header)
        self.assertIn("bool project_tangent{false};", source)
        self.assertIn("if (!(type == smesh::TET10)) return false;", source)
        body = source[source.index("::hessian_bsr_typed("):]
        body = body[: body.index("\n  }\n")]
        self.assertRegex(
            body,
            r"if \(impl_->project_tangent\) \{\n\s*return neohookean_ogden_hessian_bsr_psd_3d_i_msoa\(",
        )

    def test_the_device_projects_as_the_host_does(self):
        files = _generate("neohookean_ogden", "TET10", True, target="cuda")
        hessian = files["d3/cuda/neohookean_ogden_d3_simplex_hessian.cuh"]
        # A device work item is a point: projected where it is evaluated, no lanes.
        self.assertIn('#include "sfem_TangentProjection.hpp"', hessian)
        self.assertIn("project_abs_symmetric<s_t, 9>(D);", hessian)
        self.assertNotIn("project_abs_symmetric_lanes", hessian)
        operator = files["d3/tet10/cuda/neohookean_ogden_tet10_operator.cu"]
        self.assertIn('extern "C" int cu_neohookean_ogden_tet10_hessian_bsr_psd_i_msoa(', operator)
        source = files["op/cuda/sfem_NeoHookeanOgden_cuda.cpp"]
        self.assertIn("::set_tangent_projection(const bool on)", source)
        self.assertIn("return cu_neohookean_ogden_hessian_bsr_psd_3d_i_msoa(", source)

    def test_an_op_without_it_declares_nothing(self):
        files = self.files("TET10", False)
        self.assertNotIn("tangent_projection", files["op/sfem_NeoHookeanOgden.hpp"])
        self.assertNotIn("project_tangent", files["op/sfem_NeoHookeanOgden.cpp"])


if __name__ == "__main__":
    unittest.main()
