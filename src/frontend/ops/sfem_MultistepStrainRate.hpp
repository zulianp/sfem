#pragma once

#include "sfem_ForwardDeclarations.hpp"
#include "sfem_base.hpp"

namespace sfem {

    class Op;
    class TimeScheme;

    /// A material whose viscosity is a potential in the rate of C = F^T F (`neohookean_kelvin_voigt`) reads
    /// that rate as `kv_shift * C(u) + kv_rate_offset`: the time scheme applied to C, which a multistep
    /// method gives as `shift * C(u) + sum_k multistep_coefficient(k) * C(multistep_state(k))`
    /// (TimeScheme::multistep_*). Both are set by the caller at each step's start, from the scheme that
    /// opened the step.

    /// Whether `material` reads such a rate in a block of `mesh` (an integration-point field
    /// kv_rate_offset, PointFields).
    bool has_multistep_strain_rate(Op &material, Mesh &mesh);

    /// Sets the step's kv_shift and kv_rate_offset in every block of `mesh` (TET4: F constant per element;
    /// HEX8: at the generated kernels' 2 x 2 x 2 Gauss points), the displacements of the scheme's past
    /// solutions read on the mesh's reference positions. Fails when the scheme's history is not a multistep
    /// combination (Newmark) or a block is neither TET4 nor HEX8.
    int set_multistep_strain_rate(Op &material, const TimeScheme &scheme, Mesh &mesh);

}  // namespace sfem
