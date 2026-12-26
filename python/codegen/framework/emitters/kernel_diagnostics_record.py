"""One kernel's `KernelDiagnostics` record, printed in one place.

`kernel_diagnostics.hpp` declares the struct and the helpers that read it --
`KernelDiagnostics_arithmetic_intensity`, `_total_flops`, `_total_bytes` -- so
what a kernel publishes is one static initializer and one accessor.  The field
order is the struct's; both are here, because two integer fields exchanged
still compile, still run and report a wrong number.

The caller supplies the data streams.  The operations are counted in the
emitted kernel, `plans.kernel_operations`.
"""

from codegen.framework.emitters.runtime_typed_abi import entry_point_name
from codegen.framework.plans.kernel_operations import WEIGHTS, Operations, operations_placeholder
import dataclasses


#: The struct these records initialize, from `kernel_diagnostics.hpp`.
STRUCT_NAME = "KernelDiagnostics"


@dataclasses.dataclass(frozen=True)
class DiagnosticsRecord:
    """Everything the struct holds that varies from kernel to kernel."""

    public_name: str
    element_type: str
    dim: int
    n_qp: int
    n_shape: int
    vector_size: int
    quadrature_order: int
    geometry_streams: int
    reference_scalars: int
    quadrature_weight_scalars: int
    material_scalars: int
    u_streams: int
    h_streams: int
    #: Values at the integration points, a history, read and written per element.
    affine_point_scalars: int
    isoparametric_point_scalars: int
    output_reads_per_element: int
    output_writes_per_element: int


def diagnostics_struct_lines(inline_qualifier):
    """The struct, and the weighted sum of the operations it holds."""
    kinds = [field.name for field in dataclasses.fields(Operations)]
    integers = [field.name for field in dataclasses.fields(DiagnosticsRecord)][2:]
    return [
        "//! Floating-point operations by kind.",
        "struct KernelOperations {",
        *("  long %s;" % kind for kind in kinds),
        "};",
        "",
        "static %s double KernelOperations_flops(const KernelOperations *const n) {" % inline_qualifier,
        "  return %s;" % " + ".join(
            "%s(double)n->%s" % ("" if weight == 1 else "%d * " % weight, kind)
            for weight, kind in zip(WEIGHTS, kinds)
        ),
        "}",
        "",
        "struct %s {" % STRUCT_NAME,
        "  const char *kernel_name;",
        "  const char *element_type;",
        *("  int %s;" % name for name in integers),
        "  //! What one element costs, counted in the kernel.",
        "  KernelOperations affine_operations;",
        "  KernelOperations isoparametric_operations;",
        "};",
    ]


def diagnostics_record_lines(record):
    """The static initializer, as a kernel publishes it."""
    values = dataclasses.astuple(record)
    return [
        "static const %s %s_diagnostics_data = {" % (STRUCT_NAME, record.public_name),
        '  "%s",' % record.public_name,
        '  "%s",' % record.element_type,
        *("  %s," % value for value in values[2:]),
        "  {%s}," % operations_placeholder("affine"),
        "  {%s}" % operations_placeholder("isoparametric"),
        "};",
    ]


def diagnostics_accessor_lines(public_name):
    """The `extern "C"` accessor the diagnostics dispatch collects by name.

    The record is the only thing a caller cannot compute for itself: the
    intensity and print-rate helpers already take it and live in
    `kernel_diagnostics.hpp`, so a per-kernel wrapper around each published a
    name for a call the caller can spell.  There were 1136 print-rate wrappers
    and 264 intensity wrappers in the tree and nothing outside the generator
    referenced any of them.
    """
    return [
        # A public symbol like any other: a host and a device tree both
        # publish it, so the target names it.
        'extern "C" const sfem::codegen::%s *%s(void) {'
        % (STRUCT_NAME, entry_point_name("%s_diagnostics" % public_name)),
        "  return &sfem::codegen::%s_diagnostics_data;" % public_name,
        "}",
    ]
