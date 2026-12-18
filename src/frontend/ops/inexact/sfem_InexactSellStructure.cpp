#include "sfem_InexactSellStructure.hpp"

#include <algorithm>

namespace sfem {
    namespace inexact {

        SellStructure sell_structure(const ptrdiff_t      n_,
                                     const count_t *const rp,
                                     const idx_t *const   ci,
                                     const ptrdiff_t      C,
                                     const ptrdiff_t      SELL_SIGMA) {
            SellStructure        s;
            std::vector<int32_t> len((size_t)n_);
            for (ptrdiff_t i = 0; i < n_; ++i) len[(size_t)i] = (int32_t)(rp[i + 1] - rp[i] - 1);
            std::vector<idx_t> order((size_t)n_);
            for (ptrdiff_t i = 0; i < n_; ++i) order[(size_t)i] = (idx_t)i;
#pragma omp parallel for
            for (ptrdiff_t w = 0; w < n_; w += SELL_SIGMA)
                std::stable_sort(order.begin() + w, order.begin() + std::min(n_, w + SELL_SIGMA),
                                 [&](const idx_t x, const idx_t y) { return len[(size_t)x] > len[(size_t)y]; });
            s.n_groups = (n_ + C - 1) / C;
            const ptrdiff_t n_groups_ = s.n_groups;
            std::vector<idx_t> &rows = s.rows, &pos = s.pos;
            rows.assign((size_t)n_groups_ * C, -1);
            pos.resize((size_t)n_);
            std::copy(order.begin(), order.end(), rows.begin());
            for (ptrdiff_t p = 0; p < n_; ++p) pos[(size_t)order[(size_t)p]] = (idx_t)p;
            std::vector<int64_t> &gp = s.gp;
            gp.assign((size_t)n_groups_ + 1, 0);
            for (ptrdiff_t g = 0; g < n_groups_; ++g) {
                int32_t m = 0;
                for (ptrdiff_t l = 0; l < C; ++l) {
                    const idx_t i = rows[(size_t)(g * C + l)];
                    if (i >= 0) m = std::max(m, len[(size_t)i]);
                }
                gp[(size_t)g + 1] = gp[(size_t)g] + m;
            }
            const size_t        slots = (size_t)gp[(size_t)n_groups_] * C;
            std::vector<idx_t> &cols  = s.cols;
            cols.resize(slots);
#pragma omp parallel for schedule(dynamic, 64)
            for (ptrdiff_t g = 0; g < n_groups_; ++g)
                for (ptrdiff_t l = 0; l < C; ++l) {
                    const idx_t i    = rows[(size_t)(g * C + l)];
                    size_t      step = (size_t)gp[(size_t)g];
                    if (i >= 0)
                        for (count_t k = rp[i]; k < rp[i + 1]; ++k)
                            if (ci[k] != i) cols[step++ * C + (size_t)l] = ci[k];
                    const idx_t self = i >= 0 ? i : rows[(size_t)(g * C)];
                    for (; step < (size_t)gp[(size_t)g + 1]; ++step) cols[step * C + (size_t)l] = self;
                }
            return s;
        }

    }  // namespace inexact
}  // namespace sfem
