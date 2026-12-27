// The algebraic multigrid's aggregation, and the product of the format its levels are stored in.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

#include "mg_builder.hpp"
#include "partitioner.hpp"
#include "sfem_API.hpp"
#include "sfem_CooSym.hpp"
#include "sfem_mask.hpp"
#include "sfem_test.hpp"

using namespace sfem;

namespace {
    template <typename T>
    SharedBuffer<T> to_buffer(const std::vector<T> &v) {
        auto ret = create_host_buffer<T>(v.size());
        std::copy(v.begin(), v.end(), ret->data());
        return ret;
    }

    // 7-point Laplacian on m^3 nodes, with one coefficient per axis.
    std::shared_ptr<CooSym<idx_t, real_t>> laplacian(const int m, const real_t (&k)[3]) {
        const idx_t         stride[3] = {1, m, m * m};
        std::vector<idx_t>  row, col;
        std::vector<real_t> value;
        for (idx_t i = 0; i < m * m * m; ++i) {
            for (int d = 0; d < 3; ++d) {
                if ((i / stride[d]) % m + 1 < m) {
                    row.push_back(i);
                    col.push_back(i + stride[d]);
                    value.push_back(-k[d]);
                }
            }
        }
        const std::vector<real_t> diag(m * m * m, 2 * (k[0] + k[1] + k[2]));
        return h_coosym<idx_t, real_t>(nullptr, to_buffer(row), to_buffer(col), to_buffer(value), to_buffer(diag));
    }

    // Cycles of the multigrid that reduce the residual by 1e-6.
    int cycles(const std::shared_ptr<CooSym<idx_t, real_t>> &matrix) {
        const ptrdiff_t n    = matrix->rows();
        auto            mask = create_host_buffer<mask_t>(mask_count(n));
        auto            near = create_host_buffer<real_t>(n);
        auto            A    = matrix;
        auto            mg   = builder(2, mask, near, A);
        mg->verbose          = false;
        mg->set_max_it(1);

        std::vector<real_t> b(n), x(n, 0), r(n);
        for (ptrdiff_t i = 0; i < n; ++i) b[i] = std::sin(i * 1.7) + 0.3;
        const real_t norm = std::sqrt(std::inner_product(b.begin(), b.end(), b.begin(), real_t(0)));
        for (int it = 1; it <= 400; ++it) {
            mg->apply(b.data(), x.data());
            std::fill(r.begin(), r.end(), 0);
            matrix->apply(x.data(), r.data());
            for (ptrdiff_t i = 0; i < n; ++i) r[i] -= b[i];
            if (std::sqrt(std::inner_product(r.begin(), r.end(), r.begin(), real_t(0))) < 1e-6 * norm) return it;
        }
        return 400;
    }
}  // namespace

// One pass of matching pairs the nodes along the strong axis, whichever it is.
int test_pairs_follow_the_strong_axis() {
    const int       m = 12;
    const ptrdiff_t n = m * m * m;
    for (int axis = 0; axis < 3; ++axis) {
        real_t k[3] = {1e-3, 1e-3, 1e-3};
        k[axis]     = 1;
        auto A      = laplacian(m, k);

        const idx_t         stride = axis == 0 ? 1 : (axis == 1 ? m : m * m);
        std::vector<idx_t>  row(A->offdiag_rowidx->data(), A->offdiag_rowidx->data() + A->offdiag_rowidx->size());
        std::vector<idx_t>  col(A->offdiag_colidx->data(), A->offdiag_colidx->data() + A->offdiag_colidx->size());
        std::vector<real_t> value(A->values->data(), A->values->data() + A->values->size());
        std::vector<real_t> near(n, 1);
        count_t             nnz    = value.size();
        ptrdiff_t           coarse = n;

        PartitionerWorkspace *ws = create_partition_ws(n, nnz);
        SFEM_TEST_ASSERT(partition(nullptr, 1.1, near.data(), row.data(), col.data(), value.data(), &nnz, &coarse, ws) == 0);

        ptrdiff_t strong = 0;
        for (ptrdiff_t i = 0; i < n; ++i) {
            const bool next = (i / stride) % m + 1 < m && ws->partition[i] == ws->partition[i + stride];
            strong += 2 * next;
        }
        // The row sums carried to the next pass are those of the aggregates: all of them add up to the same total.
        double total = 0;
        for (ptrdiff_t i = 0; i < coarse; ++i) total += ws->rowsums[i];
        free_partition_ws(ws);

        const double expected = 2 * std::accumulate(A->values->data(), A->values->data() + A->values->size(), 0.) * -1;
        printf("  strong axis %d: %td of %td nodes paired along it, %td aggregates, row sums %g of %g\n",
               axis,
               strong,
               n,
               coarse,
               (double)total,
               (double)expected);
        // A greedy matching leaves some nodes of a line without a partner.
        SFEM_TEST_ASSERT(strong > 0.6 * n);
        SFEM_TEST_ASSERT(std::abs(total - expected) < sfem::test::tol(1e-8, 2e-4) * expected);
    }
    return SFEM_TEST_SUCCESS;
}

// The numbering of the nodes does not decide the convergence.
int test_cycles_do_not_depend_on_the_axis() {
    const int m = 16;
    int       its[3];
    for (int axis = 0; axis < 3; ++axis) {
        real_t k[3] = {1e-3, 1e-3, 1e-3};
        k[axis]     = 1;
        its[axis]   = cycles(laplacian(m, k));
    }
    printf("  cycles with the strong axis x, y, z: %d %d %d\n", its[0], its[1], its[2]);
    for (const int it : its) SFEM_TEST_ASSERT(it < 60);
    SFEM_TEST_ASSERT(*std::max_element(its, its + 3) <= *std::min_element(its, its + 3) + 5);
    return SFEM_TEST_SUCCESS;
}

// Fewer connections than rows: the workspace still has an entry per row.
int test_more_rows_than_connections() {
    const ptrdiff_t       n   = 100000;
    count_t               nnz = 2;
    ptrdiff_t             m   = n;
    std::vector<idx_t>    row{0, 2}, col{1, 3};
    std::vector<real_t>   value{-1, -1}, near(n, 1);
    PartitionerWorkspace *ws = create_partition_ws(n, nnz);
    SFEM_TEST_ASSERT(partition(nullptr, 1 + 1e-6, near.data(), row.data(), col.data(), value.data(), &nnz, &m, ws) == 0);
    SFEM_TEST_ASSERT(m == n - 2);
    SFEM_TEST_ASSERT(ws->partition[0] == ws->partition[1] && ws->partition[2] == ws->partition[3]);
    free_partition_ws(ws);
    return SFEM_TEST_SUCCESS;
}

// y += A x, for a matrix with empty rows, values that change after its creation and constrained rows.
int test_symmetric_coo_product() {
    const ptrdiff_t     n = 5000;
    std::vector<idx_t>  row, col;
    std::vector<real_t> value, diag(n), x(n), y(n, 1), expected(n, 1);
    for (idx_t i = 0; i < n; ++i) {
        diag[i] = 3 + i % 7;
        x[i]    = std::sin(0.7 * i);
        if (i % 11 == 0) continue;
        for (idx_t j = i + 1; j < std::min<idx_t>(n, i + 40); j += 1 + (i + j) % 9) {
            row.push_back(i);
            col.push_back(j);
            value.push_back(0);
        }
    }
    auto mask   = create_host_buffer<mask_t>(mask_count(n));
    auto values = to_buffer(value);
    auto A      = h_coosym<idx_t, real_t>(mask, to_buffer(row), to_buffer(col), values, to_buffer(diag));
    for (size_t k = 0; k < values->size(); ++k) values->data()[k] = std::cos(0.3 * k);
    mask_set(17, mask->data());

    for (ptrdiff_t i = 0; i < n; ++i) expected[i] += diag[i] * x[i];
    for (size_t k = 0; k < row.size(); ++k) {
        expected[row[k]] += values->data()[k] * x[col[k]];
        expected[col[k]] += values->data()[k] * x[row[k]];
    }
    expected[17] = x[17];

    SFEM_TEST_ASSERT(A->apply(x.data(), y.data()) == SFEM_SUCCESS);
    for (ptrdiff_t i = 0; i < n; ++i) SFEM_TEST_ASSERT(std::abs(y[i] - expected[i]) < sfem::test::tol(1e-12, 4e-6) * (1 + std::abs(expected[i])));
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_pairs_follow_the_strong_axis);
    SFEM_RUN_TEST(test_cycles_do_not_depend_on_the_axis);
    SFEM_RUN_TEST(test_more_rows_than_connections);
    SFEM_RUN_TEST(test_symmetric_coo_product);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
