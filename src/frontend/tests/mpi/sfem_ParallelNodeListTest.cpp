// Dirichlet conditions given by lists of nodes (`nodes:`, `format: file`, SFEM_DIRICHLET_NODESET) name
// the nodes by their number in the mesh file: the same nodes must be constrained, each by its own value,
// when the mesh is read whole, by blocks, packed, reordered, and on several ranks.
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "sfem_ElasticityCase.hpp"
#include "sfem_Function.hpp"
#include "sfem_Playground.hpp"
#include "sfem_test.hpp"

using namespace sfem;

namespace {

    std::string folder;

    bool at(const geom_t a, const double b) { return std::fabs(a - b) < 1e-6; }

    // The value the condition gives the node: names the node by its place.
    real_t value_at(const real_t y, const real_t z) { return 1 + 2 * y + 16 * z; }

    // A bar of blocks "default" and "near" (x < 0.5), and the nodes of its ends x = 0 and x = 1.
    void write_input() {
        auto bar    = Mesh::create_hex8_cube(Communicator::self(), 6, 2, 2, 0, 0, 0, 1, 0.5, 0.5);
        auto picked = bar->select_elements([](const geom_t x, const geom_t, const geom_t) { return x < 0.5; });
        bar->split_block(picked[0].second, "near");
        bar->write(smesh::Path(folder + "/bar"));

        std::vector<idx_t>  nodes;
        std::vector<real_t> values;
        auto                p = bar->points()->data();
        // From the last to the first: the list has its own order.
        for (ptrdiff_t i = bar->n_nodes() - 1; i >= 0; --i) {
            if (!at(p[0][i], 0) && !at(p[0][i], 1)) continue;
            nodes.push_back((idx_t)i);
            values.push_back(value_at(p[1][i], p[2][i]));
        }
        std::ofstream(folder + "/nodes.raw", std::ios::binary)
                .write(reinterpret_cast<const char *>(nodes.data()), nodes.size() * sizeof(idx_t));
        std::ofstream(folder + "/values.raw", std::ios::binary)
                .write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(real_t));

        std::ofstream list(folder + "/list.txt");
        for (size_t i = 0; i < nodes.size(); ++i) list << (i ? ", " : "") << nodes[i];
    }

    std::string contents(const std::string &path) {
        std::ifstream is(path);
        return std::string(std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>());
    }

    // The nodes of this rank that do not hold what the condition gives them, over all ranks.
    ptrdiff_t n_wrong(const std::shared_ptr<FunctionSpace> &fs,
                      const std::vector<real_t>            &x,
                      const bool                            constant,
                      ptrdiff_t                            *n_set) {
        const int       bs    = fs->block_size();
        const auto      p     = fs->mesh()->points()->data();
        const ptrdiff_t n     = fs->mesh()->n_nodes();
        ptrdiff_t       wrong = 0, set = 0;
        for (ptrdiff_t i = 0; i < n; ++i) {
            const bool   end      = at(p[0][i], 0) || at(p[0][i], 1);
            const real_t expected = !end ? 0 : constant ? 2 : value_at(p[1][i], p[2][i]);
            wrong += std::fabs(x[i * bs] - expected) > 1e-5;
            set += end && i < fs->n_dofs_owned() / bs;
        }
        *n_set = fs->mesh()->comm()->sum(set);
        return fs->mesh()->comm()->sum(wrong);
    }

    // `expected` nodes of the ends are in the part of the mesh the options read.
    int check(const std::vector<std::string> &options, const ptrdiff_t expected) {
        auto        comm = Communicator::world();
        std::string label;
        for (const auto &o : options) label += o + " ";

        const std::string list[] = {
                "format: expr, nodes: [" + contents(folder + "/list.txt") + "], component: 0, value: 2",
                "format: file, path: " + folder + "/nodes.raw, component: 0, value: {path: " + folder + "/values.raw}"};
        for (int k = 0; k < 2; ++k) {
            const std::string yaml   = "mesh: {path: " + folder +
                                       "/bar}\nmaterial: {type: GeneratedLinearElasticity, mu: 1, lmbda: 2}\n" +
                                       "regime: steady\ndirichlet_conditions:\n  - {" + list[k] + "}\n";
            auto              config = ElasticityCase::parse(yaml, "", options);
            SFEM_TEST_ASSERT(config != nullptr);
            auto playground = Playground::create(comm, *config);
            SFEM_TEST_ASSERT(playground != nullptr);

            auto                fs = playground->function()->space();
            std::vector<real_t> x(fs->n_dofs(), 0);
            playground->function()->apply_constraints(x.data());
            ptrdiff_t       n_set = 0;
            const ptrdiff_t wrong = n_wrong(fs, x, k == 0, &n_set);
            if (!comm->rank())
                printf("%d ranks, %s%s: %ld nodes, %ld wrong\n",
                       comm->size(),
                       label.c_str(),
                       k ? "file" : "nodes",
                       (long)n_set,
                       (long)wrong);
            SFEM_TEST_ASSERT(wrong == 0 && n_set == expected);

            setenv("SFEM_DIRICHLET_NODESET", (folder + "/nodes.raw").c_str(), 1);
            setenv("SFEM_DIRICHLET_VALUE", ("path:" + folder + "/values.raw").c_str(), 1);
            setenv("SFEM_DIRICHLET_COMPONENT", "0", 1);
            auto env = DirichletConditions::create_from_env(fs);
            SFEM_TEST_ASSERT(env != nullptr);
            std::fill(x.begin(), x.end(), real_t(0));
            env->apply(x.data());
            SFEM_TEST_ASSERT(n_wrong(fs, x, false, &n_set) == 0);
        }
        return SFEM_TEST_SUCCESS;
    }

    // The nodes of the file are the first of the refined mesh: each listed one gets its value.
    int check_refined() {
        for (const char *packed : {"false", "true"}) {
            auto config = ElasticityCase::parse(
                    "mesh: {path: " + folder + "/bar, semistructured_level: 2, packed: " + packed + "}\n" +
                            "material: {type: GeneratedLinearElasticity, mu: 1, lmbda: 2}\nregime: steady\n" +
                            "dirichlet_conditions:\n  - {format: file, path: " + folder +
                            "/nodes.raw, component: 0, value: {path: " + folder + "/values.raw}}\n",
                    "",
                    {});
            SFEM_TEST_ASSERT(config != nullptr);
            auto playground = Playground::create(Communicator::world(), *config);
            SFEM_TEST_ASSERT(playground != nullptr);
            auto                fs = playground->function()->space();
            auto                p  = fs->mesh()->points()->data();
            std::vector<real_t> x(fs->n_dofs(), 0);
            playground->function()->apply_constraints(x.data());
            ptrdiff_t set = 0, wrong = 0;
            for (ptrdiff_t i = 0; i < fs->mesh()->n_nodes(); ++i) {
                if (x[3 * i] == 0) continue;
                ++set;
                wrong += !(at(p[0][i], 0) || at(p[0][i], 1)) || std::fabs(x[3 * i] - value_at(p[1][i], p[2][i])) > 1e-5;
            }
            printf("refined, packed %s: %ld nodes, %ld wrong\n", packed, (long)set, (long)wrong);
            SFEM_TEST_ASSERT(set == 18 && wrong == 0);
        }
        return SFEM_TEST_SUCCESS;
    }

}  // namespace

int test_whole_mesh() {
    SFEM_TEST_ASSERT(check({"mesh.packed=false"}, 18) == SFEM_TEST_SUCCESS);
    if (Communicator::world()->size() == 1) SFEM_TEST_ASSERT(check_refined() == SFEM_TEST_SUCCESS);
    return check({"mesh.packed=true"}, 18);
}

int test_one_block() {
    for (const char *block : {"near", "default"}) {
        const std::string blocks = std::string("mesh.blocks=[") + block + "]";
        SFEM_TEST_ASSERT(check({blocks, "mesh.packed=false"}, 9) == SFEM_TEST_SUCCESS);
        SFEM_TEST_ASSERT(check({blocks, "mesh.packed=true"}, 9) == SFEM_TEST_SUCCESS);
    }
    return SFEM_TEST_SUCCESS;
}

// The nodes of a reordered mesh keep their numbers in the file.
int test_reordered() {
    const std::string reorder = "mesh.reorder=hilbert3";
    for (const char *packed : {"mesh.packed=false", "mesh.packed=true"}) {
        SFEM_TEST_ASSERT(check({reorder, packed}, 18) == SFEM_TEST_SUCCESS);
        SFEM_TEST_ASSERT(check({"mesh.blocks=[near]", reorder, packed}, 9) == SFEM_TEST_SUCCESS);
    }
    return SFEM_TEST_SUCCESS;
}

// Meshes that do not keep the numbers of the file: refused, not guessed.
int test_lost_numbers() {
    if (Communicator::world()->size() > 1) return SFEM_TEST_SUCCESS;
    for (const char *options : {"blocks: [default], semistructured_level: 2", "reorder: hilbert3, semistructured_level: 2"}) {
        auto config =
                ElasticityCase::parse("mesh: {path: " + folder + "/bar, " + options + "}\n" +
                                              "material: {type: GeneratedLinearElasticity, mu: 1, lmbda: 2}\nregime: steady\n" +
                                              "dirichlet_conditions:\n  - {format: expr, nodes: [6], component: 0, value: 2}\n",
                                      "",
                                      {});
        SFEM_TEST_ASSERT(config != nullptr);
        SFEM_TEST_ASSERT(Playground::create(Communicator::world(), *config) == nullptr);
    }
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    auto comm = Communicator::world();
    folder    = "/tmp/sfem_node_list." + std::to_string(comm->max((ptrdiff_t)getpid()));
    if (!comm->rank()) {
        std::filesystem::create_directories(folder);
        write_input();
    }
    comm->barrier();

    SFEM_RUN_TEST(test_whole_mesh);
    SFEM_RUN_TEST(test_one_block);
    SFEM_RUN_TEST(test_reordered);
    SFEM_RUN_TEST(test_lost_numbers);

    comm->barrier();
    if (!comm->rank()) std::filesystem::remove_all(folder);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
