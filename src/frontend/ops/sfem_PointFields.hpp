#pragma once

#include <cstddef>
#include <string>

#include "sfem_base.hpp"

namespace sfem {

    /// An `Op` whose material reads integration-point fields its caller sets:
    /// states the material does not evolve itself, such as the history of a
    /// rate written on C (`neohookean_kelvin_voigt`'s `kv_rate_offset`).  A
    /// relaxation's history is not one of them; `HistoryDependent` evolves it.
    ///
    /// Separate from `Op` for the reason `HistoryDependent` is: few operators
    /// carry such a field, and a caller asks with
    /// `dynamic_pointer_cast<PointFields>`.
    ///
    /// A field holds `n_components` values at the `n_qp` points of each of a
    /// block's `n_elements` elements, at the points the operator's kernels
    /// integrate with, laid out
    ///
    ///     data[(component * n_qp + q) * n_elements + element]
    ///
    /// with the element in the block's order.  On a semi-structured block whose operator integrates
    /// over its `n_micro_elements` micro elements, the values of micro element m = x + L (y + L z)
    /// of every element start at m * n_components * n_qp * n_elements.  A symmetric tensor stores its
    /// independent entries diagonal first, then the upper triangle row by row
    /// (xx, yy, zz, xy, xz, yz).  The operator allocates the fields at
    /// `initialize`, zeroed; it only reads them.
    class PointFields {
    public:
        virtual ~PointFields() = default;

        struct View {
            real_t   *data{nullptr};
            int       n_components{0};
            int       n_qp{0};
            ptrdiff_t n_elements{0};
            int       n_micro_elements{1};
        };

        /// The field `name` of block `block`; the empty name is the operator's only block.
        /// SFEM_FAILURE when there is no such field or block, or several blocks and none named.
        virtual int point_field(const std::string &name, const std::string &block, View &out) = 0;
    };

}  // namespace sfem
