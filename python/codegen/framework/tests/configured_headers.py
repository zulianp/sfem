"""The configured headers for tests that compile generated sources.

A generated source includes `sfem_base.hpp`, and that `sfem_config.h` and
`smesh_config.hpp`, which CMake writes into a build folder.  The driver looks
for one (`_compile_config_include_dirs`: `SFEM_BUILD_DIR`, then `build*` in the
repository).  Where there is none, the two headers are configured here from the
library's own templates, so the tests compile on a checkout nobody has built.
"""

import atexit
import os
import shutil
import subprocess
import tempfile

from codegen.framework.pipeline.driver import _compile_config_include_dirs, _repo_root

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

#: For a gcc vectorization report of a source that calls `log`, `exp` or `pow`: libm's
#: scalar functions stop a loop whatever its shape, unless they have vector variants.
GCC_VECTOR_MATH_FLAGS = ("-fno-math-errno", "-include", os.path.join(_DATA_DIR, "vector_math.h"))


def require_configured_headers(test_case):
    """Make the driver find the configured headers, or skip with the reason."""
    root = _repo_root()
    if _compile_config_include_dirs(root):
        return
    smesh = os.path.join(root, "external", "smesh")
    if not os.path.isdir(os.path.join(smesh, "src")):
        test_case.skipTest("external/smesh is not checked out")
    cmake = shutil.which("cmake")
    if cmake is None:
        test_case.skipTest("no configured build folder, and no cmake to configure the headers")
    folder = tempfile.mkdtemp(prefix="sfem_configured_headers_")
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    script = os.path.join(_DATA_DIR, "configure_headers.cmake")
    subprocess.run(
        [cmake, "-DROOT=%s" % root, "-DOUT=%s" % folder, "-P", script],
        check=True,
        capture_output=True,
        text=True,
    )
    os.environ["SFEM_BUILD_DIR"] = folder


def configured_include_dirs(test_case):
    """`src/base`, `src/frontend/ops`, smesh's sources and the configured headers, for a compile line."""
    from codegen.framework.pipeline.driver import _smesh_source_include_dirs

    require_configured_headers(test_case)
    root = _repo_root()
    return [
        os.path.join(root, "src", "base"),
        os.path.join(root, "src", "frontend", "ops"),
        *_smesh_source_include_dirs(root),
        *_compile_config_include_dirs(root),
    ]


def standalone_include_dirs(test_case):
    """smesh's inline formulas without SFEM's headers: a generated source then has its own types, all double."""
    formulas = os.path.join(_repo_root(), "external", "smesh", "src", "mesh", "geometry")
    if not os.path.isdir(formulas):
        test_case.skipTest("external/smesh is not checked out")
    return [os.path.join(_DATA_DIR, "standalone"), formulas]
