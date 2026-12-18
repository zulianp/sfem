#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "sfem_aliases.hpp"

namespace sfem {
    namespace inexact {

        /// The SELL-C-sigma layout of the device BSR store (cuda/sfem_cuda_QuantBSRStore.cu): the rows
        /// sorted by their off-diagonal count, longest first, within windows of sigma rows, C side by
        /// side, each group padded to its longest row.  Built on the host, in parallel; a .cu source's
        /// host code is compiled without OpenMP.
        struct SellStructure {
            ptrdiff_t            n_groups{0};
            std::vector<idx_t>   rows;  // [group][lane]: the row, -1 past the last
            std::vector<int64_t> gp;    // [group + 1]: the groups' first steps
            std::vector<idx_t>   cols;  // [step][lane]: the off-diagonal columns, padding the row itself
            std::vector<idx_t>   pos;   // [row]: its position group * C + lane
        };

        /// `rp`, `ci`: the node graph of `n` rows (host arrays), each row with its diagonal.
        SellStructure sell_structure(const ptrdiff_t      n,
                                     const count_t *const rp,
                                     const idx_t *const   ci,
                                     const ptrdiff_t      C,
                                     const ptrdiff_t      sigma);

    }  // namespace inexact
}  // namespace sfem
