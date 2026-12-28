"""The operations in a `KernelDiagnostics` record are the ones its kernel executes.

Every flop rate SFEM prints comes from these records.  A kernel is a template
over its scalar, so it runs here with one that counts.
"""

import collections
import concurrent.futures
import glob
import os
import re
import shutil
import subprocess
import tempfile
import unittest

from codegen.framework.pipeline.driver import _repo_root
from codegen.framework.plans.kernel_operations import operations_placeholder, with_counted_operations
from codegen.framework.tests.configured_headers import configured_include_dirs

_TREE = os.path.join(_repo_root(), "src", "frontend", "ops", "generated")
_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

#: One operator of each way an element is evaluated: closed form, the points of a simplex, sums by
#: direction, a mixed space, a history at the points, and values beside gradients.
_OPERATORS = (
    "laplace_tet4",
    "neohookean_ogden_tet10",
    "stable_neohookean_proteus_hex8",
    "navier_stokes_tri6_tri3",
    "mooney_rivlin_prony_proteus_quad4",
    "two_phase_flow_tri3",
    "body_force_proteus_hex8",
)

_RECORD = re.compile(r"KernelDiagnostics (\w+?)_(e?soa_diagnostics_data) = \{")
_KERNEL = re.compile(
    r"template <([^>]*)>\s*static SFEM_INLINE int (\w+?)(?:_steps)?(?:_macro)?"
    r"_(a_msoa|i_msoa|affine_mesh_mixed|isoparametric_mesh_mixed)_impl\(\s*(.*?)\n\) \{",
    re.S,
)

#: What a kernel's parameter is given, by its declaration.
_ARGUMENTS = (
    (r"const ptrdiff_t", "64"),
    (r"const ptrdiff_t (nelements|element_end)", "n"),
    (r"const ptrdiff_t element_begin", "0"),
    (r"const int", "1"),
    (r"const (ptrdiff_t|int) \w+", "1"),
    (r"const uint8_t \*const RSTR \w+", "nullptr"),
    (r"idx_t \*\*const RSTR (macro_)?elements", "elements"),
    (r"const g_t \*const \*const RSTR \w+", "float_points"),
    (r"const geom_t \*const \*const RSTR g_\w+", "geometry_streams"),
    (r"const geom_t \*const \*const RSTR \w+", "points"),
    (r"const g_t \*const RSTR \w+", "geometry"),
    (r"const s_t \w+", "scalar"),
    (r"const s_t \*const RSTR \w+\[\w+\]", "input_rows"),
    (r"s_t \*const RSTR \w+\[\w+\]", "output_rows"),
    (r"const s_t \*const RSTR \w+", "in()"),
    (r"s_t \*const RSTR \w+", "output"),
)


def _argument(declaration):
    declaration = " ".join(declaration.split())
    for pattern, argument in _ARGUMENTS:
        if re.fullmatch(pattern, declaration):
            return argument
    raise AssertionError("no argument for '%s'" % declaration)


def _program(source):
    """Every kernel of one operator with a record, run and compared with it."""
    records = {name: "%s_%s" % (name, rest) for name, rest in _RECORD.findall(source)}
    calls = []
    for parameters, name, kind, arguments in _KERNEL.findall(source):
        if name not in records:
            continue
        kernel = re.search(r"\b%s(_steps)?(_macro)?_%s_impl\b" % (name, kind), source).group(0)
        elements = re.search(r"\b%s<(sfem::codegen::OneElement<\d+>), " % kernel, source)
        types = (
            elements.group(1) if "Lattice" in p else "Counted" if "s_t" in p else "float" if "typename" in p else "2"
            for p in parameters.split(",")
        )
        calls.append(
            '  failed += compare("%s_%s", %s.%s_operations, %s, [](const ptrdiff_t n) { %s<%s>(%s); });'
            % (
                name, kind, records[name], "affine" if kind.startswith("a") else "isoparametric",
                "WALK_LANES" if "_macro_" in kernel else "1", kernel,
                ", ".join(types), ", ".join(map(_argument, arguments.split(","))),
            )
        )
    return len(calls), "\n".join(
        ["namespace sfem { namespace codegen { static int run() {", "  int failed = 0;", *calls,
         "  return failed;", "} } }", "int main() { sfem::codegen::set_up(); return sfem::codegen::run(); }", ""]
    )


class KernelOperationsTest(unittest.TestCase):
    def test_every_record_holds_the_count_of_its_kernel(self):
        # A material's own files, and the ones it shares: (folder, whether for the device) -> files.
        materials, shared = collections.defaultdict(dict), collections.defaultdict(dict)
        for path in glob.glob(os.path.join(_TREE, "**", "*.*"), recursive=True):
            if path.endswith((".cpp", ".hpp", ".cu", ".cuh")):
                folders = os.path.relpath(path, _TREE).split(os.sep)
                device = "cuda" in folders
                own = os.path.isdir(os.path.join(_TREE, folders[0], "op"))
                with open(path, encoding="utf-8") as stream:
                    (materials[folders[0], device] if own else shared[device])[path] = stream.read()
        records = 0
        blank = re.compile(r"\n  \{[\d, ]+\},\n  \{[\d, ]+\}\n\};")
        marks = "\n  {%s},\n  {%s}\n};" % tuple(map(operations_placeholder, ("affine", "isoparametric")))
        for (_, device), files in materials.items():
            emitted = {path: blank.sub(marks, source) for path, source in files.items()}
            records += sum(source.count(marks) for source in emitted.values())
            counted = with_counted_operations({**shared[device], **emitted})
            stale = [os.path.relpath(path, _TREE) for path, source in files.items() if counted[path] != source]
            self.assertEqual(stale, [], "the records of these files aren't what their kernels cost")
        self.assertGreater(records, 0)

    def test_every_record_an_operator_reads_exists(self):
        for wrapper in glob.glob(os.path.join(_TREE, "*", "op", "**", "*.cpp"), recursive=True):
            folder = os.path.dirname(wrapper)
            declared = ""
            for path in glob.glob(os.path.join(folder, "*.*")):
                if path.endswith(("_dispatch.cpp", ".hpp", ".cuh")):
                    with open(path, encoding="utf-8") as stream:
                        declared += stream.read()
            with open(wrapper, encoding="utf-8") as stream:
                read = set(re.findall(r"diagnostics = (\w+)\(", stream.read()))
            missing = sorted(name for name in read if not re.search(r"\b%s\(" % name, declared))
            self.assertEqual(missing, [], os.path.relpath(wrapper, _TREE))

    def test_the_counts_are_what_the_kernels_execute(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("no c++ compiler")
        headers = {os.path.dirname(path) for path in glob.glob(os.path.join(_TREE, "**", "*.hpp"), recursive=True)}
        includes = [
            "-I%s" % folder
            for folder in (
                _DATA, os.path.dirname(_TREE), *configured_include_dirs(self),
                *sorted(folder for folder in headers if "cuda" not in folder),
            )
        ]
        strip = "-Wl,-dead_strip" if os.uname().sysname == "Darwin" else "-Wl,--gc-sections"

        def run(operator, folder):
            (path,) = glob.glob(os.path.join(_TREE, "**", "%s_operator.cpp" % operator), recursive=True)
            with open(path, encoding="utf-8") as stream:
                kernels, program = _program(stream.read())
            base = os.path.join(folder, operator)
            with open(base + ".cpp", "w", encoding="utf-8") as stream:
                stream.write('#include "counted_scalar.hpp"\n#include "%s"\n%s' % (path, program))
            build = subprocess.run(
                [compiler, "-std=c++17", "-O0", "-w", "-ffunction-sections", strip, *includes, base + ".cpp", "-o", base],
                capture_output=True, text=True,
            )
            if build.returncode:
                return operator, kernels, build.stderr
            result = subprocess.run([base], capture_output=True, text=True)
            return operator, kernels, result.stdout + result.stderr

        with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor() as pool:
            for operator, kernels, output in pool.map(lambda operator: run(operator, folder), _OPERATORS):
                with self.subTest(operator=operator):
                    self.assertGreater(kernels, 0)
                    self.assertEqual(output.count("equal "), kernels, output)


if __name__ == "__main__":
    unittest.main()
