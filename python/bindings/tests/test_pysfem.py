#!/usr/bin/env python3
"""pysfem's operators, conditions and settings as Python scripts use them."""

import os
import tempfile
import unittest

import numpy as np
import pysfem as sfem


def crs(dense, keep):
    """An operator that overwrites its output, over arrays `keep` holds."""
    rows, cols = np.nonzero(dense)
    rowptr = np.concatenate([[0], np.cumsum(np.count_nonzero(dense, axis=1))]).astype(np.int32)
    keep.append((rowptr, cols.astype(np.int32), dense[rows, cols].astype(sfem.real_t)))
    return sfem.crs_spmv(*map(sfem.view, keep[-1]))


def product(op, x):
    y = np.zeros_like(x)
    sfem.apply(op, sfem.view(x), sfem.view(y))
    return y


class PysfemTest(unittest.TestCase):
    def test_sums_and_products_of_operators(self):
        keep = []
        a, b = np.array([[1.0, 2.0], [0.0, 3.0]]), np.array([[10.0, 1.0], [1.0, 20.0]])
        d = np.array([5.0, 7.0], dtype=sfem.real_t)
        dense = {"crs a": a, "crs b": b, "diag": np.diag(d)}  # the diagonal adds to its output
        ops = {"crs a": crs(a, keep), "crs b": crs(b, keep), "diag": sfem.diag(sfem.view(d))}
        x = np.array([1.0, -2.0], dtype=sfem.real_t)
        for left in ops:
            for right in ops:
                with self.subTest(left=left, right=right):
                    np.testing.assert_allclose(product(ops[left] + ops[right], x), (dense[left] + dense[right]) @ x)
                    np.testing.assert_allclose(product(ops[left] * ops[right], x), dense[left] @ dense[right] @ x)
        with self.assertRaises(ValueError):
            ops["diag"] + sfem.diag(sfem.view(np.ones(3, dtype=sfem.real_t)))

    def test_constrains_the_nodes_of_a_slice(self):
        nodes = np.array([0, 5, 1, 6, 2, 7])
        for idx in (nodes[::2], nodes.astype(np.int32)[::2], np.asfortranarray(nodes.astype(np.int32).reshape(3, 2))[:, 0]):
            space = sfem.FunctionSpace(sfem.create_hex8_cube(2, 2, 2))
            condition = sfem.DirichletConditions(space)
            condition.add_condition(idx, 0, 1.0)
            x = np.zeros(space.n_dofs(), dtype=sfem.real_t)
            condition.apply(sfem.view(x))
            np.testing.assert_array_equal(np.nonzero(x)[0], [0, 1, 2])

    def test_settings_from_a_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "settings.yaml")
            with open(path, "w", encoding="utf-8") as stream:
                stream.write("steps: 5\ntolerance: 2.5e-3\nname: box\nverbose: true\n")
            settings = sfem.YAMLNoIndent.create_from_file(path)
        self.assertIsInstance(settings, sfem.Input)
        read = [settings.get(*default) for default in (("steps", 1), ("tolerance", 1.0), ("name", ""), ("verbose", False))]
        self.assertEqual(read, [5, 2.5e-3, "box", True])
        self.assertIs(type(read[3]), bool)
        self.assertEqual(settings.get("missing", 3), 3)

    def test_buffers_are_arrays(self):
        buffer = sfem.create_real_buffer(3)
        buffer.data()[:] = [1, 2, 3]
        np.testing.assert_array_equal(sfem.numpy_view(buffer), [1, 2, 3])


if __name__ == "__main__":
    sfem.init()
    result = unittest.main(exit=False).result
    sfem.finalize()
    raise SystemExit(not result.wasSuccessful())
