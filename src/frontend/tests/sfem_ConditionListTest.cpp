// Lists of boundary conditions with a mistake in them are refused, and loads and pressures in the assembly of a matrix.
#include "sfem_test.hpp"

#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_LinearOperatorFactory.hpp"
#include "sfem_NeumannConditions.hpp"

using namespace sfem;

namespace {

    std::shared_ptr<Sideset> plane(const std::shared_ptr<Mesh> &mesh, const geom_t at) {
        return Sideset::create_from_selector(
                mesh, [=](const geom_t x, const geom_t, const geom_t) { return x > at - 1e-5 && x < at + 1e-5; })[0];
    }

    std::shared_ptr<FunctionSpace> cube(const int block_size) {
        return FunctionSpace::create(Mesh::create_hex8_cube(Communicator::self(), 2, 2, 2, 0, 0, 0, 1, 1, 1), block_size);
    }

    NeumannConditions::Condition load(const std::shared_ptr<Sideset> &sides, const int component, const bool pressure) {
        NeumannConditions::Condition c;
        c.sidesets          = {sides};
        c.component         = component;
        c.value             = 0.5;
        c.follower_pressure = pressure;
        return c;
    }

}  // namespace

int test_components_outside_the_block() {
    auto fs    = cube(3);
    auto sides = plane(fs->mesh(), 1);
    for (const int component : {-1, 3}) {
        DirichletConditions::Condition d;
        d.sidesets  = {sides};
        d.component = component;
        SFEM_TEST_ASSERT(!DirichletConditions::create(fs, {d}));
        SFEM_TEST_ASSERT(!create_dirichlet_conditions(fs, {d}, EXECUTION_SPACE_HOST));
        SFEM_TEST_ASSERT(!NeumannConditions::create(fs, {load(sides, component, false)}));
        SFEM_TEST_ASSERT(!create_neumann_conditions(fs, {load(sides, component, false)}, EXECUTION_SPACE_HOST));
    }
    // A pressure has no component.
    SFEM_TEST_ASSERT(NeumannConditions::create(fs, {load(sides, -1, true)}) != nullptr);
    return SFEM_TEST_SUCCESS;
}

int test_scalar_matrix_with_a_load() {
    auto fs = cube(1);
    auto op = create_op(fs, "Laplacian", EXECUTION_SPACE_HOST);
    SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
    const ptrdiff_t     n = fs->n_dofs();
    std::vector<real_t> h(n), expected(n), actual(n);
    for (ptrdiff_t i = 0; i < n; ++i) h[i] = std::sin(real_t(i));

    for (const bool empty : {true, false}) {
        auto f = Function::create(fs);
        f->add_operator(op);
        f->add_operator(empty ? std::make_shared<NeumannConditions>(fs)
                              : NeumannConditions::create(fs, {load(plane(fs->mesh(), 1), 0, false)}));
        for (const char *const format : {"CRS", "CRS_SYM"}) {
            auto A = create_linear_operator(format, f, nullptr, EXECUTION_SPACE_HOST);
            SFEM_TEST_ASSERT(A != nullptr);
            std::fill(expected.begin(), expected.end(), 0);
            std::fill(actual.begin(), actual.end(), 0);
            SFEM_TEST_ASSERT(op->apply(nullptr, h.data(), expected.data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(A->apply(h.data(), actual.data()) == SFEM_SUCCESS);
            for (ptrdiff_t i = 0; i < n; ++i) SFEM_TEST_APPROXEQ(expected[i], actual[i], sfem::test::tol(1e-12, 5e-7));
        }
    }
    return SFEM_TEST_SUCCESS;
}

int test_pressure_in_crs_is_refused() {
    auto                fs    = cube(3);
    auto                nc    = NeumannConditions::create(fs, {load(plane(fs->mesh(), 1), 0, true)});
    auto                graph = fs->dof_to_dof_graph();
    const ptrdiff_t     nnz   = graph->nnz();
    std::vector<real_t> x(fs->n_dofs(), 0);
    // The former assembly wrote blocks of nine: room for them, so that the test can look.
    std::vector<real_t> values(9 * nnz, 0);
    SFEM_TEST_ASSERT(nc->hessian_crs(x.data(), graph->rowptr()->data(), graph->colidx()->data(), values.data()) != SFEM_SUCCESS);
    for (const real_t v : values) SFEM_TEST_ASSERT(v == 0);
    return SFEM_TEST_SUCCESS;
}

int test_lists_from_the_environment() {
    auto              fs     = cube(3);
    const std::string folder = "test_condition_list_sideset";
    SFEM_TEST_ASSERT(plane(fs->mesh(), 1)->write(smesh::Path(folder)) == SFEM_SUCCESS);

    const auto dirichlet = [&](const char *const component, const char *const value) {
        setenv("SFEM_DIRICHLET_SIDESET", folder.c_str(), 1);
        setenv("SFEM_DIRICHLET_COMPONENT", component, 1);
        setenv("SFEM_DIRICHLET_VALUE", value, 1);
        auto ret = DirichletConditions::create_from_env(fs);
        for (const char *const v : {"SFEM_DIRICHLET_SIDESET", "SFEM_DIRICHLET_COMPONENT", "SFEM_DIRICHLET_VALUE"}) unsetenv(v);
        return ret;
    };
    const auto neumann = [&](const char *const component, const char *const value) {
        setenv("SFEM_NEUMANN_SIDESET", folder.c_str(), 1);
        setenv("SFEM_NEUMANN_COMPONENT", component, 1);
        setenv("SFEM_NEUMANN_VALUE", value, 1);
        auto ret = NeumannConditions::create_from_env(fs);
        for (const char *const v : {"SFEM_NEUMANN_SIDESET", "SFEM_NEUMANN_COMPONENT", "SFEM_NEUMANN_VALUE"}) unsetenv(v);
        return ret;
    };

    SFEM_TEST_ASSERT(dirichlet("2", "1") != nullptr);
    SFEM_TEST_ASSERT(!dirichlet("0,1,2", "1"));
    SFEM_TEST_ASSERT(!dirichlet("0", "1,1,1"));
    SFEM_TEST_ASSERT(!dirichlet("3", "1"));
    SFEM_TEST_ASSERT(neumann("2", "1") != nullptr);
    SFEM_TEST_ASSERT(!neumann("0,1,2", "1"));
    SFEM_TEST_ASSERT(!neumann("0", "1,1,1"));
    SFEM_TEST_ASSERT(!neumann("3", "1"));

    // Prisms have sides of two types: the sideset's faces say which
    fs = FunctionSpace::create(smesh::extrude(Mesh::create_tri3_square(Communicator::self(), 2, 2, 0, 0, 1, 1), 1, 2), 3);
    SFEM_TEST_ASSERT(plane(fs->mesh(), 1)->write(smesh::Path(folder)) == SFEM_SUCCESS);
    auto on_prisms = neumann("2", "3");
    SFEM_TEST_ASSERT(on_prisms != nullptr);
    std::vector<real_t> x(fs->n_dofs(), 0), g(fs->n_dofs(), 0);
    SFEM_TEST_ASSERT(on_prisms->gradient(x.data(), g.data()) == SFEM_SUCCESS);
    real_t sum = 0;
    for (const real_t v : g) sum += v;
    SFEM_TEST_ASSERT(std::abs(std::abs(sum) - 3) < 1e-5);
    return SFEM_TEST_SUCCESS;
}

#ifdef SFEM_ENABLE_RYAML
int test_lists_from_yaml() {
    auto          fs = cube(3);
    SidesetLookup lookup;
    lookup.named["left"] = {plane(fs->mesh(), 0)};

    const auto accepted = [&](const bool dirichlet, const std::string &item) {
        const std::string doc  = "list:\n- {" + item + "}\n";
        ryml::Tree        tree = ryml::parse_in_arena(ryml::to_csubstr(doc));
        return dirichlet ? DirichletConditions::create_from_yaml(fs, tree["list"], lookup) != nullptr
                         : NeumannConditions::create_from_yaml(fs, tree["list"], lookup) != nullptr;
    };

    const std::string left = "type: sideset, format: name, name: left";
    for (const bool dirichlet : {true, false}) {
        SFEM_TEST_ASSERT(accepted(dirichlet, left + ", component: 0, value: 2"));
        SFEM_TEST_ASSERT(accepted(dirichlet, left + ", component: [0, 1, 2], value: [0, 1.5, -1e-3]"));
        SFEM_TEST_ASSERT(accepted(dirichlet, left + ", component: 0, value: 2, profile: {type: linear_ramp, end_time: 1}"));
        for (const char *const wrong : {", component: 3, value: 2",
                                        ", component: -1, value: 2",
                                        ", component: 0",
                                        ", value: 2",
                                        ", component: 0, value: abc",
                                        ", component: 0, value: '1,5'",
                                        ", component: 0, value: []",
                                        ", component: [0, 1, 2], value: 0",
                                        ", component: 0, value: 2, profil: {type: linear_ramp, end_time: 1}"}) {
            SFEM_TEST_ASSERT(!accepted(dirichlet, left + wrong));
        }
        for (const char *const wrong : {"type: side_set, format: name, name: left",
                                        "type: sideset, format: names, name: left",
                                        "type: sideset, name: left",
                                        "type: sideset, format: name",
                                        "type: sideset, format: name, name: right",
                                        "type: sideset, format: file",
                                        "type: sideset, format: expr, parent: [0, 1], lfi: [0]",
                                        "type: sideset, format: expr, parent: [0]"}) {
            SFEM_TEST_ASSERT(!accepted(dirichlet, std::string(wrong) + ", component: 0, value: 2"));
        }
    }

    SFEM_TEST_ASSERT(accepted(true, "nodes: [0, 26], component: 0, value: 2"));
    SFEM_TEST_ASSERT(accepted(true, "type: nodeset, format: expr, nodes: [0, 26], component: 0, value: 2"));
    SFEM_TEST_ASSERT(!accepted(true, "type: nodeset, component: 0, value: 2"));

    const std::string pressure = "type: pressure, format: name, name: left";
    SFEM_TEST_ASSERT(accepted(false, pressure + ", value: 2"));
    SFEM_TEST_ASSERT(!accepted(false, pressure));
    SFEM_TEST_ASSERT(!accepted(false, pressure + ", value: [1, 2, 3]"));
    SFEM_TEST_ASSERT(!accepted(false, "type: presure, format: name, name: left, component: 0, value: 2"));
    return SFEM_TEST_SUCCESS;
}
#endif

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_components_outside_the_block);
    SFEM_RUN_TEST(test_scalar_matrix_with_a_load);
    SFEM_RUN_TEST(test_pressure_in_crs_is_refused);
    SFEM_RUN_TEST(test_lists_from_the_environment);
#ifdef SFEM_ENABLE_RYAML
    SFEM_RUN_TEST(test_lists_from_yaml);
#endif
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
