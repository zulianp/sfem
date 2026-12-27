#!/usr/bin/env python3
"""pysfem.BSRTangent against the matrix-free Hessian and finite differences of the gradient."""

import gc
import unittest

import numpy as np
import pysfem as sfem

# (element type, its nodes as corners of a HEX8 cell)
CELLS = {
    "HEX8": [range(8)],
    "TET4": [(0, 1, 2, 6), (0, 5, 1, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 4, 5, 6), (0, 7, 4, 6)],
}
OPERATORS = ("GeneratedNeoHookeanOgden", "GeneratedSaintVenantKirchhoff", "LinearElasticity")
FLOAT32 = np.dtype(sfem.real_t) == np.float32


def box(elem_type, n=(3, 2, 2)):
    """A structured box mesh and its points (nodes, 3)."""
    p = np.stack(np.meshgrid(*[np.arange(k + 1.0) for k in n], indexing="ij"), -1).reshape(-1, 3)
    ids = np.arange(len(p)).reshape([k + 1 for k in n])
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    hexes = np.stack([ids[i : n[0] + i, j : n[1] + j, k : n[2] + k].ravel() for i, j, k in corners])
    elements = np.concatenate([hexes[list(c)] for c in CELLS[elem_type]], axis=1).astype(np.int32)
    return sfem.create_mesh(elem_type, elements, np.ascontiguousarray(p.T, dtype=np.float32)), p


def function(elem_type, op_name):
    mesh, p = box(elem_type)
    space = sfem.FunctionSpace(mesh, 3)
    op = sfem.create_op(space, op_name)
    op.initialize()
    fun = sfem.Function(space)
    fun.add_operator(op)
    return fun, p


def dense(tangent):
    n, bs = tangent.block_rows(), tangent.block_size()
    K = np.zeros((n, n, bs, bs))
    rows = np.repeat(np.arange(n), np.diff(tangent.rowptr()))
    K[rows, tangent.colidx()] = tangent.values()
    return K.transpose(0, 2, 1, 3).reshape(n * bs, n * bs)


def accumulate(call, *args):
    y = np.zeros_like(args[0])
    call(*[sfem.view(a) for a in args], sfem.view(y))
    return y


class BSRTangentTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def state(self, p):
        x = (p @ self.rng.normal(scale=0.05, size=(3, 3))).ravel() + self.rng.normal(scale=0.02, size=p.size)
        return x.astype(sfem.real_t)

    def test_matches_the_matrix_free_hessian_and_the_gradient(self):
        for elem_type in CELLS:
            for op_name in OPERATORS:
                with self.subTest(elem_type=elem_type, op=op_name):
                    fun, p = function(elem_type, op_name)
                    x, h = self.state(p), self.rng.normal(size=p.size).astype(sfem.real_t)
                    tangent = sfem.BSRTangent.create(fun)
                    tangent.assemble(sfem.view(x))
                    Kh = dense(tangent) @ h

                    tol = 1e-5 * np.linalg.norm(Kh)  # the geometry is stored in single precision
                    mf = accumulate(lambda a, b, y: sfem.apply(fun, a, b, y), x, h)
                    self.assertLess(np.linalg.norm(mf - Kh), tol)
                    self.assertLess(np.linalg.norm(accumulate(lambda a, y: sfem.apply(tangent.op(), a, y), h) - Kh), tol)

                    eps, tol = (1e-3, 1e-3 * np.linalg.norm(Kh)) if FLOAT32 else (1e-5, tol)
                    g = [accumulate(lambda a, y: sfem.gradient(fun, a, y), (x + s * eps * h).astype(x.dtype)) for s in (1, -1)]
                    self.assertLess(np.linalg.norm((g[0] - g[1]) / (2 * eps) - Kh), tol)

    def test_reassembles_in_place(self):
        fun, p = function("TET4", "GeneratedNeoHookeanOgden")
        tangent = sfem.BSRTangent.create(fun)
        values = tangent.values()
        x = self.state(p)
        tangent.assemble(sfem.view(np.zeros(p.size, dtype=sfem.real_t)))
        at_rest = values.copy()
        tangent.assemble(sfem.view(x))
        self.assertGreater(np.abs(values - at_rest).max(), 1e-3)
        tangent.assemble(sfem.view(np.zeros(p.size, dtype=sfem.real_t)))
        np.testing.assert_allclose(values, at_rest, rtol=0, atol=1e-6 if FLOAT32 else 1e-12)

    def test_arrays_outlive_the_tangent(self):
        fun, p = function("HEX8", "GeneratedNeoHookeanOgden")
        tangent = sfem.BSRTangent.create(fun)
        tangent.assemble(sfem.view(self.state(p)))
        arrays = tangent.rowptr(), tangent.colidx(), tangent.values()
        copies = [a.copy() for a in arrays]
        del tangent, fun
        gc.collect()
        for a, c in zip(arrays, copies):
            np.testing.assert_array_equal(a, c)

    def test_graph_is_read_only(self):
        fun, _ = function("TET4", "LinearElasticity")
        tangent = sfem.BSRTangent.create(fun)
        self.assertFalse(tangent.rowptr().flags.writeable)
        self.assertFalse(tangent.colidx().flags.writeable)


if __name__ == "__main__":
    sfem.init()
    result = unittest.main(exit=False).result
    sfem.finalize()
    raise SystemExit(not result.wasSuccessful())
