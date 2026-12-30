// Sparse matrices of 3x3 blocks in SELL-C-sigma (Kreutzer et al. 2014), in difference form: the
// assembled tangent of an operator whose state enters only through its gradient, stored without its
// diagonal blocks.  The values are double, float, or quantized: int8 with one f32 scale per block or
// f16 with one power-of-two scale per update window of rows.  The format behind `solver.linear.format: SELL`
// (SELLTangent) and the host side of the INEXACT operator's `bsr` store (sfem_QuantBSRStore.hpp);
// the device matrix is cuda/sfem_SELL_cuda.hpp.  Two forms:
//
//   Difference  only the off-diagonal blocks.  An operator that depends on the state only through
//               its gradient annihilates rigid translations, K_ii = -sum_{j != i} K_ij, so
//               y_i = sum_{j != i} K_ij (x_j - x_i): the translations stay in the kernel of the
//               encoded operator whatever the rounding.  The diagonal blocks are neither stored nor
//               indexed.  A symmetric operator encodes K_ij and K_ji from the same symmetrised block
//               (K_ij + K_ji^T) / 2, so their codes are transposes; an unsymmetric one encodes each
//               as assembled.
//   Upper       (symmetric only) the difference form with each pair i < j stored once:
//               d = x_j - x_i, y_i += K_ij d, y_j -= K_ij^T d.  The rows are cut into parts of whole
//               sorting windows, one per thread.  The SELL layout holds the blocks whose column lies
//               in the part's own rows and, with offset columns, within reach of the offset type;
//               the others go to the part's remainder (row, column, codes), applied after the SELL
//               steps.  A remainder block whose column lies beyond the part writes y_j into a halo
//               slot; after a barrier each part adds the slots that point into its rows, in a fixed
//               order.  Deterministic, no atomics.  Columns are stored as indices (col_t = idx_t) or
//               as offsets j - i (an unsigned col_t, uint16_t: two bytes per block instead of four).
//
// A full (non-difference) form is not offered: with int8 codes it is not a usable Newton operator
// (RESULTS_QP.md).  Rows whose blocks do not sum to zero -- an inertia term, which a mass matrix
// adds -- are corrected exactly by `QuantBsrStore` (sfem_QuantBSRStore.hpp).
//
// Codes: int8 with one f32 scale per block (the block's largest entry maps to 127), f16 with one
// power-of-two scale per update window of rows (below), or the values themselves (float, double).
//
// Layout: VS rows side by side (SELL-C-sigma).  The rows are sorted by length, longest first, within
// windows of SIGMA rows, cut into groups of VS, and each group is padded to its longest row; a step
// k of a group holds the k-th block of each of its rows, [step][lane] column indices and scales and
// [step][entry][lane] codes, so the application runs the lane loop innermost and widens the codes a
// vector at a time.  A padding block is the row's own column with zero codes.  The store owns its
// structure, so its bytes are what the application reads.
//
// The codes and scales of a step form one record ([entry][lane] codes, then [lane] scales).  Every
// block is encoded from its own row (the upper form stores the blocks right of the diagonal), so the
// rows can be assembled and encoded a window at a time (encode_rows): the update windows are whole
// sorting windows and, in the upper form, whole parts, and an f16 window takes its own power-of-two
// scale, so the single-precision matrix never exists in full (the device's update, sfem_cuda_QuantBSRStore.cu).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <numeric>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <type_traits>
#include <vector>

#include "sfem_InexactCodecs.hpp"
#include "sfem_Team.hpp"
#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

namespace sfem {

enum class SellForm { Difference, Upper };

template <typename code_t, SellForm F, int VS_, typename col_t = idx_t, bool SYM = true>
struct SellMatrix {
    static constexpr int VS = VS_;
    static constexpr ptrdiff_t SIGMA = 32 * VS_;
    static constexpr bool per_block = std::is_same<code_t, int8_t>::value;      // a scale per block
    static constexpr bool matrix_scaled = std::is_same<code_t, half_t>::value;  // one scale per update window
    static constexpr bool difference = true;
    static constexpr bool upper = F == SellForm::Upper;
    static constexpr bool offsets = !std::is_same<col_t, idx_t>::value;
    static constexpr ptrdiff_t reach = offsets ? (ptrdiff_t)std::numeric_limits<col_t>::max() : PTRDIFF_MAX;
    static_assert(per_block || matrix_scaled || std::is_same<code_t, float>::value || std::is_same<code_t, double>::value,
                  "int8 or f16 codes, or float or double values");
    static_assert(!offsets || (upper && std::is_unsigned<col_t>::value), "offset columns: upper form, unsigned type");
    static_assert(!upper || SYM, "the upper form stores each pair once, so only a symmetric operator");

    ptrdiff_t n_rows = 0, n_groups = 0;
    std::vector<idx_t> rows;        // [group][lane]: the row in each lane, -1 past the last row
    std::vector<count_t> group_ptr;  // steps of each group
    std::vector<col_t> colidx;      // [step][lane]
    // Step records: [entry][lane] codes (blocks row-major), then [lane] scales (int8), in the store's
    // own buffer.
    static constexpr size_t CODE_BYTES = 9 * (size_t)VS_ * sizeof(code_t);
    static constexpr size_t R = CODE_BYTES + (per_block ? (size_t)VS_ * sizeof(float) : 0);
    std::vector<uint8_t> own;
    uint8_t *rec = nullptr;
    std::vector<float> window_scale;  // f16: each sorting window's, its update window's scale
    // Upper: part p owns groups [part_group[p], part_group[p+1]) and rows [part_row[p], part_row[p+1]);
    // its remainder blocks are [rem_ptr[p], rem_ptr[p+1]) and its halo slots [halo_ptr[p], halo_ptr[p+1]),
    // slot s standing for row halo_row[s]; the slots that point into part p's rows are
    // halo_in[halo_in_ptr[p] .. halo_in_ptr[p+1]).
    std::vector<ptrdiff_t> part_group, part_row;
    std::vector<count_t> rem_ptr, halo_ptr, halo_in_ptr;
    std::vector<count_t> rem_row_ptr;               // [row]: the row's first remainder block (encode_rows)
    std::vector<idx_t> rem_row, rem_col, rem_slot;  // rem_slot: -1 when the column is the part's own
    std::vector<code_t> rem_codes;                  // [block][entry]
    std::vector<float> rem_scales;                  // [block] (int8)
    std::vector<idx_t> halo_row, halo_in;
    mutable std::vector<real_t> halo_y;  // [slot][3]

    // Upper: the end of the rows of the part that owns row i.
    ptrdiff_t part_end(const ptrdiff_t i) const {
        return *std::upper_bound(part_row.begin(), part_row.end(), i);
    }
    bool in_sell(const ptrdiff_t i, const ptrdiff_t j, const ptrdiff_t end) const {
        return j > i && j < end && j - i <= reach;
    }
    count_t stored_blocks(const ptrdiff_t i, const count_t *const rp, const idx_t *const ci) const {
        if (upper) {
            const ptrdiff_t end = part_end(i);
            count_t c = 0;
            for (count_t k = rp[i]; k < rp[i + 1]; ++k) c += in_sell(i, ci[k], end);
            return c;
        }
        const bool diagonal = std::binary_search(ci + rp[i], ci + rp[i + 1], (idx_t)i);
        return (rp[i + 1] - rp[i]) - (difference && diagonal ? 1 : 0);
    }

    // The structure from a node graph with sorted rows.
    SellMatrix(const ptrdiff_t n, const count_t *const rp, const idx_t *const ci) : n_rows(n) {
        n_groups = (n + VS - 1) / VS;
        if (matrix_scaled) window_scale.assign((size_t)((n + SIGMA - 1) / SIGMA), 1.f);
#ifdef _OPENMP
        const ptrdiff_t parts = upper ? omp_get_max_threads() : 0;
#else
        const ptrdiff_t parts = upper ? 1 : 0;
#endif
        if (upper) {
            const ptrdiff_t windows = (n + SIGMA - 1) / SIGMA;
            part_group.resize((size_t)parts + 1);
            part_row.resize((size_t)parts + 1);
            for (ptrdiff_t p = 0; p <= parts; ++p) {
                const ptrdiff_t w = windows * p / parts;
                part_group[(size_t)p] = std::min(n_groups, w * (SIGMA / VS));
                part_row[(size_t)p] = std::min(n, w * SIGMA);
            }
        }
        std::vector<count_t> len((size_t)n);
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < n; ++i) len[(size_t)i] = stored_blocks(i, rp, ci);
        std::vector<idx_t> order((size_t)n);
        std::iota(order.begin(), order.end(), idx_t(0));
#pragma omp parallel for
        for (ptrdiff_t w = 0; w < n; w += SIGMA)
            std::stable_sort(order.begin() + w, order.begin() + std::min(n, w + SIGMA),
                             [&](const idx_t a, const idx_t b) { return len[(size_t)a] > len[(size_t)b]; });
        rows.assign((size_t)n_groups * VS, idx_t(-1));
        std::copy(order.begin(), order.end(), rows.begin());
        group_ptr.assign((size_t)n_groups + 1, 0);
        for (ptrdiff_t g = 0; g < n_groups; ++g) {
            count_t longest = 0;
            for (int l = 0; l < VS; ++l) {
                const idx_t i = rows[(size_t)g * VS + l];
                if (i >= 0) longest = std::max(longest, len[(size_t)i]);
            }
            group_ptr[(size_t)g + 1] = group_ptr[(size_t)g] + longest;
        }
        const size_t steps = (size_t)group_ptr[(size_t)n_groups];
        colidx.resize(steps * VS);
        if (!upper) return;

        // Remainder blocks and the rows beyond each part they reach.
        rem_ptr.assign((size_t)parts + 1, 0);
        rem_row_ptr.assign((size_t)n + 1, 0);
        std::vector<std::vector<idx_t>> beyond((size_t)parts);
#pragma omp parallel for schedule(static, 1)
        for (ptrdiff_t p = 0; p < parts; ++p) {
            const ptrdiff_t end = part_row[(size_t)p + 1];
            auto &b = beyond[(size_t)p];
            count_t c = 0;
            for (ptrdiff_t i = part_row[(size_t)p]; i < end; ++i)
                for (count_t k = rp[i]; k < rp[i + 1]; ++k)
                    if (ci[k] > i && !in_sell(i, ci[k], end)) {
                        ++c;
                        ++rem_row_ptr[(size_t)i + 1];
                        if (ci[k] >= end) b.push_back(ci[k]);
                    }
            rem_ptr[(size_t)p + 1] = c;
            std::sort(b.begin(), b.end());
            b.erase(std::unique(b.begin(), b.end()), b.end());
        }
        halo_ptr.assign((size_t)parts + 1, 0);
        for (ptrdiff_t p = 0; p < parts; ++p) {
            rem_ptr[(size_t)p + 1] += rem_ptr[(size_t)p];
            halo_ptr[(size_t)p + 1] = halo_ptr[(size_t)p] + (count_t)beyond[(size_t)p].size();
        }
        // A row's remainder blocks follow those of the rows before it, as the parts' do.
        for (ptrdiff_t i = 0; i < n; ++i) rem_row_ptr[(size_t)i + 1] += rem_row_ptr[(size_t)i];
        const size_t remainder = (size_t)rem_ptr[(size_t)parts], slots = (size_t)halo_ptr[(size_t)parts];
        rem_row.resize(remainder);
        rem_col.resize(remainder);
        rem_slot.resize(remainder);
        rem_codes.resize(remainder * 9);
        if (per_block) rem_scales.resize(remainder);
        halo_row.resize(slots);
        // The structure is fixed: the columns are set here, the encoding writes only codes and scales.
#pragma omp parallel for schedule(static, 1)
        for (ptrdiff_t p = 0; p < parts; ++p) {
            const auto &b = beyond[(size_t)p];
            const ptrdiff_t end = part_row[(size_t)p + 1];
            std::copy(b.begin(), b.end(), halo_row.begin() + halo_ptr[(size_t)p]);
            size_t e = (size_t)rem_ptr[(size_t)p];
            for (ptrdiff_t i = part_row[(size_t)p]; i < end; ++i)
                for (count_t k = rp[i]; k < rp[i + 1]; ++k) {
                    const idx_t j = ci[k];
                    if (j <= i || in_sell(i, j, end)) continue;
                    rem_row[e] = (idx_t)i;
                    rem_col[e] = j;
                    rem_slot[e] = j < end ? -1 : (idx_t)(halo_ptr[(size_t)p] + (std::lower_bound(b.begin(), b.end(), j) - b.begin()));
                    ++e;
                }
            for (ptrdiff_t g = part_group[(size_t)p]; g < part_group[(size_t)p + 1]; ++g)
                for (int l = 0; l < VS; ++l) {
                    const idx_t i = rows[(size_t)g * VS + l];
                    size_t step = (size_t)group_ptr[(size_t)g];
                    if (i >= 0)
                        for (count_t k = rp[i]; k < rp[i + 1]; ++k)
                            if (in_sell(i, ci[k], end)) colidx[step++ * VS + l] = offsets ? (col_t)(ci[k] - i) : (col_t)ci[k];
                    // Padding: the row itself (lane 0's past the last row), zero codes.
                    const col_t self = offsets ? col_t(0) : (col_t)(i >= 0 ? i : rows[(size_t)g * VS]);
                    for (; step < (size_t)group_ptr[(size_t)g + 1]; ++step) colidx[step * VS + l] = self;
                }
        }
        // Slots by the part that owns their row, in slot order.
        halo_in_ptr.assign((size_t)parts + 1, 0);
        std::vector<count_t> owner(slots);
        for (size_t t = 0; t < slots; ++t) {
            owner[t] = (count_t)(std::upper_bound(part_row.begin(), part_row.end(), (ptrdiff_t)halo_row[t]) - part_row.begin() - 1);
            ++halo_in_ptr[(size_t)owner[t] + 1];
        }
        for (ptrdiff_t p = 0; p < parts; ++p) halo_in_ptr[(size_t)p + 1] += halo_in_ptr[(size_t)p];
        halo_in.resize(slots);
        std::vector<count_t> fill(halo_in_ptr.begin(), halo_in_ptr.end() - 1);
        for (size_t t = 0; t < slots; ++t) halo_in[(size_t)fill[(size_t)owner[t]]++] = (idx_t)t;
        halo_y.resize(slots * 3);
    }

    code_t *step_codes(const size_t step) const { return reinterpret_cast<code_t *>(rec + step * R); }
    float *step_scales(const size_t step) const { return reinterpret_cast<float *>(rec + step * R + CODE_BYTES); }
    std::size_t record_bytes() const { return (size_t)group_ptr[(size_t)n_groups] * R; }

    std::size_t bytes() const {
        const std::size_t upper_bytes = (rem_ptr.size() + rem_row_ptr.size() + halo_ptr.size() + halo_in_ptr.size()) * sizeof(count_t) +
                                        (rem_row.size() + rem_col.size() + rem_slot.size()) * sizeof(idx_t) +
                                        rem_codes.size() * sizeof(code_t) + rem_scales.size() * sizeof(float) +
                                        (halo_row.size() + halo_in.size()) * sizeof(idx_t) + halo_y.size() * sizeof(real_t);
        return rows.size() * sizeof(idx_t) + group_ptr.size() * sizeof(count_t) + colidx.size() * sizeof(col_t) +
               record_bytes() + upper_bytes + window_scale.size() * sizeof(float);
    }

    // The update's windows of rows, about equal in blocks: bounds[w] .. bounds[w + 1], from whole sorting
    // windows and, in the upper form, whole parts (a part's rows take one f16 scale).
    std::vector<ptrdiff_t> update_windows(const count_t *const rp, const int windows) const {
        std::vector<ptrdiff_t> cuts;
        if (upper) {
            cuts.assign(part_row.begin(), part_row.end());
        } else {
            for (ptrdiff_t r = 0; r < n_rows; r += SIGMA) cuts.push_back(r);
            cuts.push_back(n_rows);
        }
        std::vector<ptrdiff_t> bounds{0};
        const double per = (double)rp[n_rows] / std::max(1, windows);
        for (size_t c = 1; c + 1 < cuts.size(); ++c)
            if (cuts[c] > bounds.back() && (double)rp[cuts[c]] >= per * (double)bounds.size()) bounds.push_back(cuts[c]);
        bounds.push_back(n_rows);
        return bounds;
    }

    // values: the assembled matrix on (rp, ci), blocks row-major.
    template <typename V>
    void encode(const count_t *const rp, const idx_t *const ci, const V *const values) {
        reserve_records();
        encode_rows(rp, ci, values, 0, 0, n_rows);
    }

    // The records' buffer, before the windows' encode_rows.
    void reserve_records() {
        if (own.size() != record_bytes()) own.resize(record_bytes());
        rec = own.data();
    }

    // Rows [r0, r1) (whole update windows, update_windows) from values that hold the blocks of those rows
    // only, block k at values[(k - k0) 9], k0 = rp[r0].
    template <typename V>
    void encode_rows(const count_t *const rp, const idx_t *const ci, const V *const values, const count_t k0, const ptrdiff_t r0,
                     const ptrdiff_t r1) {
        if (!upper && SYM && (r0 != 0 || r1 != n_rows)) {
            SFEM_ERROR("SellMatrix::encode_rows: a symmetric difference form encodes K_ij from K_ji too, so all rows at once\n");
        }
        auto at = [&](const count_t k) { return &values[(size_t)(k - k0) * 9]; };
        double matrix_inv = 1;
        if constexpr (matrix_scaled) {
            double top = 0;
#pragma omp parallel for reduction(max : top)
            for (ptrdiff_t i = r0; i < r1; ++i)
                for (count_t k = rp[i]; k < rp[i + 1]; ++k)
                    if (upper ? ci[k] > i : ci[k] != i)
                        for (int x = 0; x < 9; ++x) top = std::max(top, std::fabs((double)at(k)[x]));
            const float sc = (float)inexact::CodeTraits<half_t>::scale_for(top);
            for (ptrdiff_t w = r0 / SIGMA; w < (r1 + SIGMA - 1) / SIGMA; ++w) window_scale[(size_t)w] = sc;
            matrix_inv = 1.0 / (double)sc;
        }
        // One block's codes (and scale) from S, int8 with a per-block scale, f16 with the window's, or the
        // values themselves.
        auto put = [&](const double *const S, code_t *const c, const size_t stride, float *const sc) {
            if constexpr (per_block) {
                double top = 0;
                for (int x = 0; x < 9; ++x) top = std::max(top, std::fabs(S[x]));
                const double s = inexact::CodeTraits<int8_t>::scale_for(top);
                *sc = (float)s;
                const double inv = 1.0 / (double)(float)s;
                for (int x = 0; x < 9; ++x) c[x * stride] = inexact::CodeTraits<int8_t>::encode(S[x], inv);
            } else if constexpr (matrix_scaled) {
                for (int x = 0; x < 9; ++x) c[x * stride] = inexact::CodeTraits<half_t>::encode(S[x], matrix_inv);
            } else {
                for (int x = 0; x < 9; ++x) c[x * stride] = (code_t)S[x];
            }
        };
        if constexpr (upper) {
            // By rows: a window holds a few of the parts, and its rows are all the threads' work.
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = r0; i < r1; ++i) {
                const ptrdiff_t end = part_end(i);
                size_t          e   = (size_t)rem_row_ptr[(size_t)i];
                for (count_t k = rp[i]; k < rp[i + 1]; ++k) {
                    if (ci[k] <= i || in_sell(i, ci[k], end)) continue;
                    double S[9];
                    for (int x = 0; x < 9; ++x) S[x] = (double)at(k)[x];
                    put(S, &rem_codes[e * 9], 1, per_block ? &rem_scales[e] : nullptr);
                    ++e;
                }
            }
        }
        // The records of sorting window w's groups.
        constexpr ptrdiff_t GW = SIGMA / VS;
#pragma omp parallel for schedule(dynamic, 1)
        for (ptrdiff_t w = r0 / SIGMA; w < (r1 + SIGMA - 1) / SIGMA; ++w) {
            for (ptrdiff_t g = w * GW; g < std::min(n_groups, (w + 1) * GW); ++g) {
                const ptrdiff_t end = upper ? part_end(rows[(size_t)g * VS]) : 0;
                for (int l = 0; l < VS; ++l) {
                    const idx_t i = rows[(size_t)g * VS + l];
                    size_t step = (size_t)group_ptr[(size_t)g];
                    auto c_at = [&](const size_t st) { return step_codes(st) + l; };
                    auto s_at = [&](const size_t st) { return step_scales(st) + l; };
                    if (i >= 0) {
                        for (count_t k = rp[i]; k < rp[i + 1]; ++k) {
                            const idx_t j = ci[k];
                            if (upper ? !in_sell(i, j, end) : (difference && j == i)) continue;
                            double S[9];
                            if constexpr (upper || !SYM) {
                                for (int x = 0; x < 9; ++x) S[x] = (double)at(k)[x];
                            } else {
                                const count_t kt = (count_t)(std::lower_bound(ci + rp[j], ci + rp[j + 1], (idx_t)i) - ci);
                                for (int r = 0; r < 3; ++r)
                                    for (int c = 0; c < 3; ++c) S[r * 3 + c] = 0.5 * ((double)at(k)[r * 3 + c] + (double)at(kt)[c * 3 + r]);
                            }
                            if constexpr (!upper) colidx[step * VS + l] = j;
                            put(S, c_at(step), VS, per_block ? s_at(step) : nullptr);
                            ++step;
                        }
                    }
                    // Padding: the row's own column (lane 0's past the last row), zero codes.
                    const idx_t self = i >= 0 ? i : rows[(size_t)g * VS];
                    for (; step < (size_t)group_ptr[(size_t)g + 1]; ++step) {
                        if constexpr (!upper) colidx[step * VS + l] = self;
                        if constexpr (per_block) *s_at(step) = 0;
                        for (int x = 0; x < 9; ++x) c_at(step)[x * VS] = code_t(0);
                    }
                }
            }
        }
    }

    // diag += the diagonal of the encoded operator: the diagonal blocks are minus the off-diagonal
    // blocks of their row, which in the upper form are the stored blocks of the row and the
    // transposes of those stored in the rows above.  Serial: it is taken once per linearisation.
    void add_diagonal(real_t *const SFEM_RESTRICT diag) const {
        for (ptrdiff_t g = 0; g < n_groups; ++g)
            for (int l = 0; l < VS; ++l) {
                const idx_t i = rows[(size_t)g * VS + l];
                if (i < 0) continue;
                const double matrix_scale = matrix_scaled ? (double)window_scale[(size_t)(i / SIGMA)] : 1.0;
                for (count_t step = group_ptr[(size_t)g]; step < group_ptr[(size_t)g + 1]; ++step) {
                    const code_t *const b = step_codes((size_t)step);
                    const double         s = per_block ? (double)step_scales((size_t)step)[l] : matrix_scale;
                    const col_t          c = colidx[(size_t)step * VS + l];
                    const idx_t          j = offsets ? (idx_t)(i + (idx_t)c) : (idx_t)c;
                    for (int d = 0; d < 3; ++d) {
                        const double v = s * (double)b[(d * 3 + d) * VS + l];
                        diag[(size_t)i * 3 + d] -= v;
                        if (upper && j != i) diag[(size_t)j * 3 + d] -= v;
                    }
                }
            }
        if constexpr (upper) {
            for (size_t e = 0; e < rem_row.size(); ++e) {
                const double s = per_block ? (double)rem_scales[e] : matrix_scaled ? (double)window_scale[(size_t)(rem_row[e] / SIGMA)] : 1.0;
                for (int d = 0; d < 3; ++d) {
                    const double v = s * (double)rem_codes[e * 9 + d * 3 + d];
                    diag[(size_t)rem_row[e] * 3 + d] -= v;
                    diag[(size_t)rem_col[e] * 3 + d] -= v;
                }
            }
        }
    }

    // values += the encoded operator on the graph it was encoded from, blocks row-major. A block goes to its own place
    // and, of the upper form, its transpose to the place across, which no other block has: the threads share the rows.
    void add_to(const count_t *const rp, const idx_t *const ci, float *const values) const {
        // A diagonal block is minus the sum of those added to its row: of the row's less what was there before.
        const auto diagonals = [&](const float sign) {
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n_rows; ++i) {
                float   sum[9] = {0};
                count_t d      = rp[i];
                for (count_t k = rp[i]; k < rp[i + 1]; ++k) {
                    if (ci[k] == i) {
                        d = k;
                        continue;
                    }
                    for (int x = 0; x < 9; ++x) sum[x] += values[(size_t)k * 9 + x];
                }
                for (int x = 0; x < 9; ++x) values[(size_t)d * 9 + x] += sign * sum[x];
            }
        };
        const auto put = [&](const idx_t i, const count_t k, const code_t *const c, const size_t stride, const float s) {
            float *const v = &values[(size_t)k * 9];
            for (int x = 0; x < 9; ++x) v[x] += s * (float)c[x * stride];
            if constexpr (upper) {
                const idx_t  j = ci[k];
                float *const t = &values[(size_t)(std::lower_bound(ci + rp[j], ci + rp[j + 1], i) - ci) * 9];
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) t[a * 3 + b] += s * (float)c[(b * 3 + a) * stride];
            }
        };
        diagonals(1);
#pragma omp parallel for schedule(static)
        for (ptrdiff_t g = 0; g < n_groups; ++g) {
            const ptrdiff_t end = upper ? part_end(rows[(size_t)g * VS]) : 0;
            for (int l = 0; l < VS; ++l) {
                const idx_t i = rows[(size_t)g * VS + l];
                if (i < 0) continue;
                const float all  = matrix_scaled ? window_scale[(size_t)(i / SIGMA)] : 1.f;
                size_t      step = (size_t)group_ptr[(size_t)g];
                for (count_t k = rp[i]; k < rp[i + 1]; ++k) {
                    if (upper ? !in_sell(i, ci[k], end) : ci[k] == i) continue;
                    put(i, k, step_codes(step) + l, VS, per_block ? step_scales(step)[l] : all);
                    ++step;
                }
            }
        }
        if constexpr (upper) {
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n_rows; ++i) {
                const ptrdiff_t end = part_end(i);
                const float     all = matrix_scaled ? window_scale[(size_t)(i / SIGMA)] : 1.f;
                size_t          e   = (size_t)rem_row_ptr[(size_t)i];
                for (count_t k = rp[i]; k < rp[i + 1]; ++k) {
                    if (ci[k] <= i || in_sell(i, ci[k], end)) continue;
                    put((idx_t)i, k, &rem_codes[e * 9], 1, per_block ? rem_scales[e] : all);
                    ++e;
                }
            }
        }
        diagonals(-1);
    }

    // y = A x, or y += A x with ADD; components interleaved, arithmetic in tau. One region around
    // team_apply.
    template <typename tau, bool ADD>
    void apply(const real_t *const SFEM_RESTRICT x, real_t *const SFEM_RESTRICT y) const {
#pragma omp parallel
        team_apply<tau, ADD>(Team::current(n_rows * 3), x, y, [](const ptrdiff_t, const ptrdiff_t) {});
    }

    // The same by the threads of a region: each takes its share of the parts (Upper) or of the
    // groups (Difference); rows_done(b, e) is called by one thread once rows [b, e) are complete,
    // then it adds what else it has for those rows (the store's corrections). The rows a thread
    // writes are not its team share, so it ends on a barrier.
    template <typename tau, bool ADD, typename Done>
    void team_apply(const Team &team, const real_t *const SFEM_RESTRICT x, real_t *const SFEM_RESTRICT y, Done rows_done) const {
        if constexpr (upper) {
            team_apply_upper<tau, ADD>(team, x, y, rows_done);
        } else {
            team_apply_difference<tau, ADD>(team, x, y, rows_done);
        }
        team.barrier();
    }

    template <typename tau, bool ADD, typename Done>
    void team_apply_difference(const Team &team, const real_t *const SFEM_RESTRICT x, real_t *const SFEM_RESTRICT y, Done rows_done) const {
        const idx_t *const SFEM_RESTRICT rw = rows.data();
        const count_t *const SFEM_RESTRICT gp = group_ptr.data();
        const col_t *const SFEM_RESTRICT ci = colidx.data();
        ptrdiff_t first, last;
        team.share(n_groups, 1, &first, &last);
        for (ptrdiff_t g = first; g < last; ++g) {
            const tau out_scale = matrix_scaled ? tau(window_scale[(size_t)(g / (SIGMA / VS))]) : tau(1);
            const idx_t *const SFEM_RESTRICT r = &rw[(size_t)g * VS];
            real_t xi0[VS], xi1[VS], xi2[VS];
            tau a0[VS], a1[VS], a2[VS];
            for (int l = 0; l < VS; ++l) {
                const size_t i = (size_t)(r[l] >= 0 ? r[l] : r[0]);
                xi0[l] = difference ? x[i * 3 + 0] : 0;
                xi1[l] = difference ? x[i * 3 + 1] : 0;
                xi2[l] = difference ? x[i * 3 + 2] : 0;
                a0[l] = a1[l] = a2[l] = 0;
            }
            for (count_t step = gp[g]; step < gp[g + 1]; ++step) {
                const col_t *const SFEM_RESTRICT cj = &ci[(size_t)step * VS];
                const code_t *const SFEM_RESTRICT b = step_codes((size_t)step);
                const float *const SFEM_RESTRICT s = per_block ? step_scales((size_t)step) : nullptr;
#pragma omp simd
                for (int l = 0; l < VS; ++l) {
                    const real_t *const xj = &x[(size_t)cj[l] * 3];
                    // Differences in the vector's precision, so a translation cancels exactly.
                    tau d0 = tau(xj[0] - xi0[l]), d1 = tau(xj[1] - xi1[l]), d2 = tau(xj[2] - xi2[l]);
                    if constexpr (per_block) {
                        d0 *= tau(s[l]);
                        d1 *= tau(s[l]);
                        d2 *= tau(s[l]);
                    }
                    a0[l] += tau(b[0 * VS + l]) * d0 + tau(b[1 * VS + l]) * d1 + tau(b[2 * VS + l]) * d2;
                    a1[l] += tau(b[3 * VS + l]) * d0 + tau(b[4 * VS + l]) * d1 + tau(b[5 * VS + l]) * d2;
                    a2[l] += tau(b[6 * VS + l]) * d0 + tau(b[7 * VS + l]) * d1 + tau(b[8 * VS + l]) * d2;
                }
            }
            for (int l = 0; l < VS; ++l) {
                if (r[l] < 0) continue;
                const size_t i = (size_t)r[l];
                if constexpr (ADD) {
                    y[i * 3 + 0] += (real_t)(a0[l] * out_scale);
                    y[i * 3 + 1] += (real_t)(a1[l] * out_scale);
                    y[i * 3 + 2] += (real_t)(a2[l] * out_scale);
                } else {
                    y[i * 3 + 0] = (real_t)(a0[l] * out_scale);
                    y[i * 3 + 1] = (real_t)(a1[l] * out_scale);
                    y[i * 3 + 2] = (real_t)(a2[l] * out_scale);
                }
            }
        }
        // A group's rows are anywhere in its window: the others' groups first.
        team.barrier();
        team.share(n_rows, 1, &first, &last);
        if (first < last) rows_done(first, last);
    }

    template <typename tau, bool ADD, typename Done>
    void team_apply_upper(const Team &team, const real_t *const SFEM_RESTRICT x, real_t *const SFEM_RESTRICT y, Done rows_done) const {
        const idx_t *const SFEM_RESTRICT rw = rows.data();
        const count_t *const SFEM_RESTRICT gp = group_ptr.data();
        const col_t *const SFEM_RESTRICT ci = colidx.data();
        const ptrdiff_t parts = (ptrdiff_t)part_row.size() - 1;
        const idx_t *const SFEM_RESTRICT hr = halo_row.data();
        real_t *const SFEM_RESTRICT hy = halo_y.data();
        // A part's rows and its halo slots are its own, and parts were cut one per thread: the
        // calling thread's share of them.
        ptrdiff_t first_part, last_part;
        team.share(parts, 1, &first_part, &last_part);
        {
            for (ptrdiff_t p = first_part; p < last_part; ++p) {
                const ptrdiff_t end = part_row[(size_t)p + 1];
                // A part's rows lie in one update window, so in one f16 scale.
                const tau out_scale = matrix_scaled && end > part_row[(size_t)p] ? tau(window_scale[(size_t)(part_row[(size_t)p] / SIGMA)]) : tau(1);
                if constexpr (!ADD)
                    for (ptrdiff_t v = part_row[(size_t)p] * 3; v < end * 3; ++v) y[v] = 0;
                for (ptrdiff_t v = (ptrdiff_t)halo_ptr[(size_t)p] * 3; v < (ptrdiff_t)halo_ptr[(size_t)p + 1] * 3; ++v) hy[v] = 0;
                for (ptrdiff_t g = part_group[(size_t)p]; g < part_group[(size_t)p + 1]; ++g) {
                    const idx_t *const SFEM_RESTRICT r = &rw[(size_t)g * VS];
                    idx_t base[VS];
                    real_t xi0[VS], xi1[VS], xi2[VS];
                    tau a0[VS], a1[VS], a2[VS], t0[VS], t1[VS], t2[VS];
                    for (int l = 0; l < VS; ++l) {
                        base[l] = r[l] >= 0 ? r[l] : r[0];
                        const size_t i = (size_t)base[l];
                        xi0[l] = x[i * 3 + 0];
                        xi1[l] = x[i * 3 + 1];
                        xi2[l] = x[i * 3 + 2];
                        a0[l] = a1[l] = a2[l] = 0;
                    }
                    for (count_t step = gp[g]; step < gp[g + 1]; ++step) {
                        const col_t *const SFEM_RESTRICT cj = &ci[(size_t)step * VS];
                        const code_t *const SFEM_RESTRICT b = step_codes((size_t)step);
                        const float *const SFEM_RESTRICT s = per_block ? step_scales((size_t)step) : nullptr;
                        idx_t jl[VS];
#pragma omp simd
                        for (int l = 0; l < VS; ++l) {
                            jl[l] = offsets ? base[l] + (idx_t)cj[l] : (idx_t)cj[l];
                            const real_t *const xj = &x[(size_t)jl[l] * 3];
                            tau d0 = tau(xj[0] - xi0[l]), d1 = tau(xj[1] - xi1[l]), d2 = tau(xj[2] - xi2[l]);
                            if constexpr (per_block) {
                                d0 *= tau(s[l]);
                                d1 *= tau(s[l]);
                                d2 *= tau(s[l]);
                            }
                            const tau c0 = tau(b[0 * VS + l]), c1 = tau(b[1 * VS + l]), c2 = tau(b[2 * VS + l]);
                            const tau c3 = tau(b[3 * VS + l]), c4 = tau(b[4 * VS + l]), c5 = tau(b[5 * VS + l]);
                            const tau c6 = tau(b[6 * VS + l]), c7 = tau(b[7 * VS + l]), c8 = tau(b[8 * VS + l]);
                            a0[l] += c0 * d0 + c1 * d1 + c2 * d2;
                            a1[l] += c3 * d0 + c4 * d1 + c5 * d2;
                            a2[l] += c6 * d0 + c7 * d1 + c8 * d2;
                            t0[l] = c0 * d0 + c3 * d1 + c6 * d2;
                            t1[l] = c1 * d0 + c4 * d1 + c7 * d2;
                            t2[l] = c2 * d0 + c5 * d1 + c8 * d2;
                        }
                        // Lanes in order: two rows of the group may share a neighbour.  Every column
                        // here is one of the part's own rows.
                        for (int l = 0; l < VS; ++l) {
                            real_t *const q = &y[(size_t)jl[l] * 3];
                            q[0] -= (real_t)(t0[l] * out_scale);
                            q[1] -= (real_t)(t1[l] * out_scale);
                            q[2] -= (real_t)(t2[l] * out_scale);
                        }
                    }
                    for (int l = 0; l < VS; ++l) {
                        if (r[l] < 0) continue;
                        const size_t i = (size_t)r[l];
                        y[i * 3 + 0] += (real_t)(a0[l] * out_scale);
                        y[i * 3 + 1] += (real_t)(a1[l] * out_scale);
                        y[i * 3 + 2] += (real_t)(a2[l] * out_scale);
                    }
                }
                // The remainder: columns beyond the part (into halo slots) or beyond the offsets' reach.
                for (count_t e = rem_ptr[(size_t)p]; e < rem_ptr[(size_t)p + 1]; ++e) {
                    const size_t i = (size_t)rem_row[(size_t)e], j = (size_t)rem_col[(size_t)e];
                    const code_t *const c = &rem_codes[(size_t)e * 9];
                    const tau sc = per_block ? tau(rem_scales[(size_t)e]) * out_scale : out_scale;
                    const tau d0 = tau(x[j * 3 + 0] - x[i * 3 + 0]) * sc, d1 = tau(x[j * 3 + 1] - x[i * 3 + 1]) * sc,
                              d2 = tau(x[j * 3 + 2] - x[i * 3 + 2]) * sc;
                    const tau c0 = tau(c[0]), c1 = tau(c[1]), c2 = tau(c[2]), c3 = tau(c[3]), c4 = tau(c[4]), c5 = tau(c[5]),
                              c6 = tau(c[6]), c7 = tau(c[7]), c8 = tau(c[8]);
                    y[i * 3 + 0] += (real_t)(c0 * d0 + c1 * d1 + c2 * d2);
                    y[i * 3 + 1] += (real_t)(c3 * d0 + c4 * d1 + c5 * d2);
                    y[i * 3 + 2] += (real_t)(c6 * d0 + c7 * d1 + c8 * d2);
                    const idx_t slot = rem_slot[(size_t)e];
                    real_t *const q = slot < 0 ? &y[j * 3] : &hy[(size_t)slot * 3];
                    q[0] -= (real_t)(c0 * d0 + c3 * d1 + c6 * d2);
                    q[1] -= (real_t)(c1 * d0 + c4 * d1 + c7 * d2);
                    q[2] -= (real_t)(c2 * d0 + c5 * d1 + c8 * d2);
                }
            }
            // The slots that point into this part's rows, once every part has filled its own.
            team.barrier();
            for (ptrdiff_t p = first_part; p < last_part; ++p) {
                for (count_t e = halo_in_ptr[(size_t)p]; e < halo_in_ptr[(size_t)p + 1]; ++e) {
                    const size_t t = (size_t)halo_in[(size_t)e], i = (size_t)hr[t];
                    for (int c = 0; c < 3; ++c) y[i * 3 + c] += hy[t * 3 + c];
                }
                if (part_row[(size_t)p] < part_row[(size_t)p + 1]) rows_done(part_row[(size_t)p], part_row[(size_t)p + 1]);
            }
        }
    }
};

}  // namespace sfem
