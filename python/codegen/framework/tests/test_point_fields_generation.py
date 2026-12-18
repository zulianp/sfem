"""Integration-point fields the caller sets, and the projected block diagonal.

An energy may read a `QuadratureField` that no relaxation evolves -- the history of a rate written
on C, in `neohookean_kelvin_voigt` -- and then its operator holds the field per block and hands it
to the caller (`PointFields`), instead of routing the kernels to a relaxation it does not have.  A
field spelled like a relaxation's history that no group declares is refused.

A material whose plan carries the block diagonal and the projected tangent also publishes the block
diagonal on the projected tangent (`_hessian_block_diag_sym_psd_`), which the operator's
`hessian_block_diag_sym` switches to with `set_tangent_projection`, as its BSR assembly does.

The numbers are checked against the solver's former hand-written kernels in SFEM (ALBody).
"""

import importlib
import os
import sys
import tempfile
import unittest


MATERIALS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "materials")


def _material(name):
    if MATERIALS not in sys.path:
        sys.path.insert(0, MATERIALS)
    return importlib.import_module(name).material


def _generate(material, element="TET4"):
    from sfem import gen

    with tempfile.TemporaryDirectory() as out_dir:
        result = gen.generate(material, out_dir, elements=(element,), clean=True)
        files = {}
        for path in result.sources:
            relative = os.path.relpath(path, out_dir)
            with open(path, encoding="utf-8") as handle:
                files[relative] = handle.read()
        return files


def _op_source(files, suffix):
    matches = [source for name, source in files.items() if name.endswith(suffix)]
    assert len(matches) == 1, suffix
    return matches[0]


class PointFieldsGenerationTest(unittest.TestCase):
    _files = None

    @classmethod
    def files(cls):
        if cls._files is None:
            cls._files = _generate(_material("neohookean_kelvin_voigt"))
        return cls._files

    def test_the_operator_holds_the_field_and_is_point_fields(self):
        header = _op_source(self.files(), "sfem_GeneratedNeoHookeanKelvinVoigt.hpp")
        source = _op_source(self.files(), "sfem_GeneratedNeoHookeanKelvinVoigt.cpp")
        self.assertIn('#include "sfem_PointFields.hpp"', header)
        self.assertIn("public PointFields", header)
        self.assertIn("int point_field(const std::string &name", header)
        self.assertIn('impl_->point_field_data(domain.block->name(), "kv_rate_offset")', source)
        self.assertIn('{"kv_rate_offset", 6}', source)
        self.assertNotIn("relaxation", source)

    def test_the_block_diagonal_is_published_projected(self):
        source = _op_source(self.files(), "sfem_GeneratedNeoHookeanKelvinVoigt.cpp")
        self.assertIn("neohookean_kelvin_voigt_hessian_block_diag_sym_psd_3d_a_msoa", source)
        kernels = "".join(source for name, source in self.files().items() if name.endswith("_operator.cpp"))
        self.assertIn('extern "C" int neohookean_kelvin_voigt_tet4_hessian_block_diag_sym_psd_a_msoa(', kernels)

    def test_a_field_spelled_like_a_history_needs_its_group(self):
        from codegen.framework.package.op_wrappers import _point_fields_by_dim
        from codegen.framework.symbolic.relaxation import is_relaxation_history

        self.assertTrue(is_relaxation_history("iso_history"))
        self.assertFalse(is_relaxation_history("kv_rate_offset"))

        class _Metadata:
            def __init__(self, dependencies):
                self.dependencies = dependencies

        class _Dependencies:
            quadrature_symbols = ()

        class _Collection:
            def __init__(self, symbols):
                deps = _Dependencies()
                deps.quadrature_symbols = symbols
                self._metadata = _Metadata(deps)

            def form_metadata(self, _order):
                return self._metadata

        from codegen.framework.symbolic.fields import quadrature_field_symbol

        stray = _Collection((quadrature_field_symbol("stray_history", 0),))
        with self.assertRaises(ValueError):
            _point_fields_by_dim({3: stray}, {})
        caller = _Collection(tuple(quadrature_field_symbol("kv_rate_offset", k) for k in range(6)))
        self.assertEqual(_point_fields_by_dim({3: caller}, {}), {3: (("kv_rate_offset", 6),)})


if __name__ == "__main__":
    unittest.main()
