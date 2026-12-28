// The nodes the generated kernels add to atomically (NodeSharing): all those that more than one thread's share of the
// elements has, for any number of threads and range of elements, or two threads would add to a node at once; and no
// others, or the kernels would be slow.
#include "sfem_test.hpp"

#include <algorithm>
#include <cstdio>
#include <set>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "ops/generated/element_share.hpp"
#include "ops/sfem_NodeSharing.hpp"
#include "sfem_API.hpp"
#include "smesh_mesh_reorder.hpp"

using namespace sfem;

namespace {

    // How many nodes are marked, or -1 if they are not the ones that several shares have.
    ptrdiff_t marked(NodeSharing &sharing, const Mesh &mesh, const ElementRange &range, const int nthreads) {
        const auto                  view     = sharing.of(range, mesh.n_nodes());
        const auto                  elements = mesh.block(0)->elements();
        std::vector<std::set<int>>  threads((size_t)mesh.n_nodes());
        std::vector<int>            seen((size_t)(range.end - range.begin), 0);
        bool                        same = true;
#pragma omp parallel num_threads(nthreads)
        {
            int t = 0;
#ifdef _OPENMP
            t = omp_get_thread_num();
#endif
            // The marks are the same from inside of the region, where a kernel's team asks for them.
            const auto                  mine = sharing.of(range, mesh.n_nodes());
            const codegen::ElementShare share(range.begin, range.end, mine.threads, mine.shared);
#pragma omp critical
            {
                same = same && mine.shared == view.shared && mine.threads == view.threads;
                for (ptrdiff_t e = share.begin; e < share.end; ++e) {
                    seen[(size_t)(e - range.begin)]++;
                    for (size_t k = 0; k < elements->extent(0); ++k) threads[(size_t)elements->data()[k][e]].insert(t);
                }
            }
#pragma omp barrier
#pragma omp critical
            for (ptrdiff_t e = share.begin; e < share.end; ++e) {
                for (size_t k = 0; k < elements->extent(0); ++k) {
                    const auto node = elements->data()[k][e];
                    same            = same && share.shares(node) == (threads[(size_t)node].size() > 1);
                }
            }
        }
        if (!same || std::any_of(seen.begin(), seen.end(), [](const int n) { return n != 1; })) return -1;
        return std::count_if(threads.begin(), threads.end(), [](const std::set<int> &t) { return t.size() > 1; });
    }

    // The threads a region really gets: a runtime may give fewer.
    int threads_of(const int nthreads) {
        int ret = 1;
#ifdef _OPENMP
        omp_set_num_threads(nthreads);
#pragma omp parallel
#pragma omp single
        ret = omp_get_num_threads();
#endif
        return ret;
    }

    int check(const char *const name, const std::shared_ptr<Mesh> &mesh) {
        NodeSharing     sharing(mesh->block(0));
        const ptrdiff_t n = mesh->n_elements();
        // The number of threads changes back and forth: every split keeps its own marks.
        for (const int nt : {1, 2, 5, 16, 5, 1}) {
            if (threads_of(nt) != nt) return SFEM_TEST_SKIPPED;
            for (const ElementRange range : {ElementRange{0, n}, ElementRange{0, n / 3}, ElementRange{n / 3, n}, ElementRange{n - 3, n}}) {
                const ptrdiff_t shared = marked(sharing, *mesh, range, nt);
                SFEM_TEST_ASSERT(shared >= 0);
                SFEM_TEST_ASSERT(nt > 1 || shared == 0);
            }
            printf("%s, %d threads: %td of %td nodes are shared\n", name, nt, marked(sharing, *mesh, {0, n}, nt), mesh->n_nodes());
        }
        return SFEM_TEST_SUCCESS;
    }

}  // namespace

int test_the_marks_are_the_nodes_of_several_shares() {
    auto comm = Communicator::self();
    for (const int ret : {check("HEX8", Mesh::create_hex8_cube(comm, 9, 8, 7)),
                          check("TET4", Mesh::create_tet4_cube(comm, 8, 7, 6)),
                          check("TET10", smesh::promote_to(smesh::TET10, Mesh::create_tet4_cube(comm, 5, 4, 3))),
                          check("SSHEX8", smesh::to_semistructured(4, Mesh::create_hex8_cube(comm, 5, 4, 3), true, false)),
                          check("TRI3", Mesh::create_tri3_square(comm, 13, 11, 0, 0, 1, 1))}) {
        if (ret != SFEM_TEST_SUCCESS) return ret;
    }
    return SFEM_TEST_SUCCESS;
}

// An operator outlives a renumbering of its mesh: the marks of the old numbering are of no use.
int test_a_reordered_mesh_is_marked_again() {
    const int nt = 8;
    if (threads_of(nt) != nt) return SFEM_TEST_SKIPPED;
    auto        mesh = Mesh::create_hex8_cube(Communicator::self(), 12, 11, 10);
    NodeSharing sharing(mesh->block(0));
    SFEM_TEST_ASSERT(marked(sharing, *mesh, {0, mesh->n_elements()}, nt) > 0);
    smesh::SFC::create_from_env()->reorder(*mesh);
    SFEM_TEST_ASSERT(marked(sharing, *mesh, {0, mesh->n_elements()}, nt) > 0);
    return SFEM_TEST_SUCCESS;
}

// Inside of a region nothing can be marked: every node is then taken for shared.
int test_without_marks_every_node_is_shared() {
    const int nt = 4;
    if (threads_of(nt) != nt) return SFEM_TEST_SKIPPED;
    auto        mesh = Mesh::create_hex8_cube(Communicator::self(), 6, 5, 4);
    NodeSharing sharing(mesh->block(0));
    int         wrong = 0;
#pragma omp parallel num_threads(nt) reduction(+ : wrong)
    {
        const auto                  view = sharing.of({0, mesh->n_elements()}, mesh->n_nodes());
        const codegen::ElementShare share(0, mesh->n_elements(), view.threads, view.shared);
        for (ptrdiff_t node = 0; node < mesh->n_nodes(); ++node) wrong += !share.shares(node);
    }
    SFEM_TEST_ASSERT(wrong == 0);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_the_marks_are_the_nodes_of_several_shares);
    SFEM_RUN_TEST(test_a_reordered_mesh_is_marked_again);
    SFEM_RUN_TEST(test_without_marks_every_node_is_shared);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
