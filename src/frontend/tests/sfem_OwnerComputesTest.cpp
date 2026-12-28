// The traversal of the host's BSR assembly (owner_computes.hpp): every row gets each of its elements once, from one
// thread, and the busiest thread's share of the elements stays small whatever the numbering of the nodes.
#include "sfem_test.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "ops/generated/owner_computes.hpp"
#include "sfem_API.hpp"
#include "smesh_graph.hpp"

using namespace sfem;

namespace {

    struct Incidence {
        ptrdiff_t      nnodes{0};
        count_t       *ptr{nullptr};
        element_idx_t *idx{nullptr};

        Incidence(const ptrdiff_t nelements, const ptrdiff_t nnodes_, const int nxe, idx_t **const elements) : nnodes(nnodes_) {
            smesh::create_n2e<idx_t, count_t, element_idx_t>(nelements, nnodes, nxe, elements, &ptr, &idx);
            smesh::sort_n2e(nnodes, ptr, idx);
        }
        ~Incidence() {
            SMESH_FREE(ptr);
            SMESH_FREE(idx);
        }
    };

    // The busiest thread's evaluations, or -1 if a row misses an element, gets one twice or is written by two threads.
    template <int NS>
    ptrdiff_t busiest(const ptrdiff_t             nelements,
                      idx_t **const               elements,
                      const Incidence            &map,
                      const std::vector<count_t> &rowptr,
                      const int                   nthreads) {
        struct Visit {
            ptrdiff_t element;
            uint64_t  owned;
        };
        std::vector<std::vector<Visit>> visits((size_t)nthreads);
#ifdef _OPENMP
        omp_set_num_threads(nthreads);
#endif
        codegen::owner_computes(
                NS, map.nnodes, elements, rowptr.data(), map.ptr, map.idx, [&](const ptrdiff_t e, const auto &is_owned) {
                    uint64_t owned = 0;
                    for (int a = 0; a < NS; ++a) owned |= uint64_t(is_owned(elements[a][e])) << a;
                    int t = 0;
#ifdef _OPENMP
                    t = omp_get_thread_num();
#endif
                    visits[(size_t)t].push_back({e, owned});
                });

        std::vector<int> count((size_t)(nelements * NS), 0), owner((size_t)map.nnodes, -1);
        ptrdiff_t        most = 0;
        for (int t = 0; t < nthreads; ++t) {
            most = std::max(most, (ptrdiff_t)visits[(size_t)t].size());
            for (const auto &v : visits[(size_t)t]) {
                for (int a = 0; a < NS; ++a) {
                    if (!((v.owned >> a) & 1)) continue;
                    count[(size_t)(v.element * NS + a)]++;
                    int &o = owner[(size_t)elements[a][v.element]];
                    if (o != -1 && o != t) return -1;
                    o = t;
                }
            }
        }
        for (ptrdiff_t e = 0; e < nelements; ++e)
            for (int a = 0; a < NS; ++a) {
                const idx_t n = elements[a][e];
                if (count[(size_t)(e * NS + a)] != (rowptr[(size_t)n] != rowptr[(size_t)n + 1])) return -1;
            }
        return most;
    }

    // `keep(n)`: whether node n has a row.
    template <typename Keep>
    std::vector<count_t> rows(const ptrdiff_t nnodes, Keep keep) {
        std::vector<count_t> rowptr((size_t)nnodes + 1, 0);
        for (ptrdiff_t n = 0; n < nnodes; ++n) rowptr[(size_t)n + 1] = rowptr[(size_t)n] + (keep(n) ? 1 + n % 5 : 0);
        return rowptr;
    }

    template <int NS>
    int check(const char *const name, const ptrdiff_t nelements, const ptrdiff_t nnodes, idx_t **const elements) {
        const Incidence map(nelements, nnodes, NS, elements);
        for (const int nt : {1, 3, 16}) {
            SFEM_TEST_ASSERT(busiest<NS>(nelements, elements, map, rows(nnodes, [](ptrdiff_t) { return true; }), nt) > 0);
            SFEM_TEST_ASSERT(busiest<NS>(nelements, elements, map, rows(nnodes, [](ptrdiff_t n) { return n % 3 == 1; }), nt) > 0);
            for (int w = 0; w < 4; ++w) {
                const auto window = rows(nnodes, [=](ptrdiff_t n) { return n >= nnodes * w / 4 && n < nnodes * (w + 1) / 4; });
                SFEM_TEST_ASSERT(busiest<NS>(nelements, elements, map, window, nt) >= 0);
            }
            SFEM_TEST_ASSERT(busiest<NS>(nelements, elements, map, rows(nnodes, [](ptrdiff_t) { return false; }), nt) == 0);
        }
        printf("%s: %td elements, %td nodes\n", name, nelements, nnodes);
        return SFEM_TEST_SUCCESS;
    }

}  // namespace

int test_every_row_gets_its_elements_once() {
    auto comm  = Communicator::self();
    auto hex   = Mesh::create_hex8_cube(comm, 7, 6, 5);
    auto tet10 = smesh::promote_to(smesh::TET10, Mesh::create_tet4_cube(comm, 5, 4, 3));
    SFEM_TEST_ASSERT(check<8>("HEX8", hex->n_elements(), hex->n_nodes(), hex->elements(0)->data()) == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(check<10>("TET10", tet10->n_elements(), tet10->n_nodes(), tet10->elements(0)->data()) == SFEM_TEST_SUCCESS);
    // Buckets of several elements, and windows whose rows start in some of them only
    auto tet4 = Mesh::create_tet4_cube(comm, 16, 16, 16);
    SFEM_TEST_ASSERT(check<4>("TET4", tet4->n_elements(), tet4->n_nodes(), tet4->elements(0)->data()) == SFEM_TEST_SUCCESS);

    // Elements in random order, and a block of a mesh: rows of other blocks have entries but no elements here.
    const ptrdiff_t  ne = hex->n_elements(), part = ne / 3;
    auto             shuffled = create_host_buffer<idx_t>(8, ne);
    std::vector<int> order((size_t)ne);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), std::mt19937(7));
    for (int a = 0; a < 8; ++a)
        for (ptrdiff_t e = 0; e < ne; ++e) shuffled->data()[a][e] = hex->elements(0)->data()[a][order[(size_t)e]];
    SFEM_TEST_ASSERT(check<8>("HEX8, random order", ne, hex->n_nodes(), shuffled->data()) == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(check<8>("HEX8, a block", part, hex->n_nodes(), hex->elements(0)->data()) == SFEM_TEST_SUCCESS);

    // Wedges and tetrahedra as HEX8 with repeated nodes: the node's list has the element twice, or more often
    const int as_hex8[3][8] = {{0, 1, 2, 2, 4, 5, 6, 6}, {0, 2, 3, 3, 4, 6, 7, 7}, {0, 1, 3, 3, 4, 4, 4, 4}};
    auto      repeated      = create_host_buffer<idx_t>(8, ne);
    for (int i = 0; i < 8; ++i)
        for (ptrdiff_t e = 0; e < ne; ++e) repeated->data()[i][e] = hex->elements(0)->data()[as_hex8[e % 3][i]][e];
    SFEM_TEST_ASSERT(check<8>("HEX8, repeated nodes", ne, hex->n_nodes(), repeated->data()) == SFEM_TEST_SUCCESS);
    return SFEM_TEST_SUCCESS;
}

// Edge nodes numbered after the corners: a range of node numbers is far from a range of elements.
int test_the_busiest_thread_has_few_elements() {
#ifdef _OPENMP
    const int  nt  = 16;
    auto       m   = smesh::promote_to(smesh::TET10, Mesh::create_tet4_cube(Communicator::self(), 24, 24, 24));
    const auto all = rows(m->n_nodes(), [](ptrdiff_t) { return true; });
    const auto ne  = m->n_elements();
    omp_set_num_threads(nt);
    int threads = 1;
#pragma omp parallel
#pragma omp single
    threads = omp_get_num_threads();
    if (threads != nt) return SFEM_TEST_SKIPPED;

    const Incidence map(ne, m->n_nodes(), 10, m->elements(0)->data());
    const ptrdiff_t most = busiest<10>(ne, m->elements(0)->data(), map, all, nt);
    printf("TET10, %d threads: the busiest evaluates %.2f of an equal share\n", nt, double(most) * nt / double(ne));
    SFEM_TEST_ASSERT(most > 0 && double(most) * nt < 2 * double(ne));
#endif
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_every_row_gets_its_elements_once);
    SFEM_RUN_TEST(test_the_busiest_thread_has_few_elements);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
