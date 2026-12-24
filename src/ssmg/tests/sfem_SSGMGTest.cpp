#include <memory>

#include "sfem_test.hpp"

#include "sfem_Function.hpp"

#include "sfem_CRS.hpp"
#include "sfem_aliases.hpp"
#include "sfem_base.hpp"


#include "matrixio_array.h"

#include "sfem_API.hpp"
#include "sfem_ssgmg.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_Function_incore_cuda.hpp"
#include "sfem_BLAS_cuda.hpp"
#include "sfem_solver_cuda.hpp"
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include <vector>

int test_linear_problem(const std::shared_ptr<sfem::Function> &f, const smesh::Path &name) {
    auto fs  = f->space();
    auto x   = sfem::create_buffer<real_t>(fs->n_dofs(), f->execution_space());
    auto rhs = sfem::create_buffer<real_t>(fs->n_dofs(), f->execution_space());
    f->apply_constraints(x->data());
    f->apply_constraints(rhs->data());

    auto mg = create_ssgmg(f, f->execution_space());
    SFEM_TEST_ASSERT(mg->apply(rhs->data(), x->data()) == SFEM_SUCCESS);

    int SFEM_ENABLE_OUTPUT = 0;
    SFEM_READ_ENV(SFEM_ENABLE_OUTPUT, atoi);
    if (SFEM_ENABLE_OUTPUT) {
        smesh::create_directory(name);
        smesh::create_directory(name / "fields");
        smesh::semistructured_export_as_standard(fs->mesh(), name / "mesh");

        sfem::Output out(fs);
        out.enable_AoS_to_SoA(true);

        out.set_output_dir(name / "fields");
        SFEM_TEST_ASSERT(out.write("u", smesh::to_host(x)->data()) == SFEM_SUCCESS);
    }
    return SFEM_TEST_SUCCESS;
}

static int test_ssgmg_poisson(const geom_t Ly, const char *const name) {
    auto     es   = sfem::EXECUTION_SPACE_HOST;

    const char *SFEM_EXECUTION_SPACE{nullptr};
    SFEM_READ_ENV(SFEM_EXECUTION_SPACE, );

    if (SFEM_EXECUTION_SPACE) {
        es = sfem::execution_space_from_string(SFEM_EXECUTION_SPACE);
    }

    const char *SFEM_OPERATOR = "Laplacian";
    // const char *SFEM_OPERATOR       = "em:Laplacian";

    int SFEM_ELEMENT_REFINE_LEVEL = 4;
    SFEM_READ_ENV(SFEM_ELEMENT_REFINE_LEVEL, atoi);

    int SFEM_BASE_RESOLUTION = 4;
    SFEM_READ_ENV(SFEM_BASE_RESOLUTION, atoi);

    geom_t Lx = 1;
    auto   m  = sfem::Mesh::create_hex8_cube(sfem::Communicator::world(),
                                          SFEM_BASE_RESOLUTION * 1,
                                          SFEM_BASE_RESOLUTION * 1,
                                          SFEM_BASE_RESOLUTION * 1,
                                          0,
                                          0,
                                          0,
                                          Lx,
                                          Ly,
                                          1);

    m = smesh::to_semistructured(SFEM_ELEMENT_REFINE_LEVEL, m, true, false);

    int  block_size = 1;
    auto fs         = sfem::FunctionSpace::create(m, block_size);

    auto f  = sfem::Function::create(fs);
    auto op = sfem::create_op(fs, SFEM_OPERATOR, es);
    op->initialize();
    f->add_operator(op);

    auto bottom_ss = sfem::Sideset::create_from_selector(
            m, [=](const geom_t /*x*/, const geom_t y, const geom_t /*z*/) -> bool { return y > -1e-5 && y < 1e-5; });

    auto right_ss = sfem::Sideset::create_from_selector(
            m, [=](const geom_t x, const geom_t /*y*/, const geom_t /*z*/) -> bool { return x > (Lx - 1e-5) && x < (Lx + 1e-5); });

    sfem::DirichletConditions::Condition left{.sidesets = bottom_ss, .value = -1, .component = 0};
    sfem::DirichletConditions::Condition right{.sidesets = right_ss, .value = 1, .component = 0};

    auto conds = sfem::create_dirichlet_conditions(fs, {left, right}, es);
    f->add_constraint(conds);

    return test_linear_problem(f, smesh::Path(name));
}

int test_ssgmg_poisson_cube() { return test_ssgmg_poisson(1, "test_ssgmg_poisson_cube"); }

// The largest eigenvalue of D^-1 A is above 2 here (1.5 on cubes): Jacobi without damping amplifies the
// error, and the cycles do not converge.
int test_ssgmg_poisson_flat_elements() { return test_ssgmg_poisson(geom_t(1) / 3, "test_ssgmg_poisson_flat_elements"); }

static int linear_elasticity_cube(const char *const SFEM_OPERATOR) {
    auto     es   = sfem::EXECUTION_SPACE_HOST;

    const char *SFEM_EXECUTION_SPACE{nullptr};
    SFEM_READ_ENV(SFEM_EXECUTION_SPACE, );

    if (SFEM_EXECUTION_SPACE) {
        es = sfem::execution_space_from_string(SFEM_EXECUTION_SPACE);
    }

    int SFEM_ELEMENT_REFINE_LEVEL = 4;
    SFEM_READ_ENV(SFEM_ELEMENT_REFINE_LEVEL, atoi);

    int SFEM_BASE_RESOLUTION = 4;
    SFEM_READ_ENV(SFEM_BASE_RESOLUTION, atoi);

    geom_t Lx = 1;
    auto   m  = sfem::Mesh::create_hex8_cube(sfem::Communicator::world(),
                                          SFEM_BASE_RESOLUTION * 1,
                                          SFEM_BASE_RESOLUTION * 1,
                                          SFEM_BASE_RESOLUTION * 1,
                                          0,
                                          0,
                                          0,
                                          Lx,
                                          1,
                                          1);

    m = smesh::to_semistructured(SFEM_ELEMENT_REFINE_LEVEL, m, true, false);

    int  block_size = 3;
    auto fs         = sfem::FunctionSpace::create(m, block_size);

    auto f  = sfem::Function::create(fs);
    auto op = sfem::create_op(fs, SFEM_OPERATOR, es);
    op->initialize();
    f->add_operator(op);

    auto left_ss = sfem::Sideset::create_from_selector(
            m, [=](const geom_t x, const geom_t /*y*/, const geom_t /*z*/) -> bool { return x > -1e-5 && x < 1e-5; });

    auto right_ss = sfem::Sideset::create_from_selector(
            m, [=](const geom_t x, const geom_t /*y*/, const geom_t /*z*/) -> bool { return x > (Lx - 1e-5) && x < (Lx + 1e-5); });

    sfem::DirichletConditions::Condition left{.sidesets = left_ss, .value = -1, .component = 0};
    sfem::DirichletConditions::Condition right0{.sidesets = right_ss, .value = 1, .component = 0};
    sfem::DirichletConditions::Condition right1{.sidesets = right_ss, .value = 0, .component = 1};
    sfem::DirichletConditions::Condition right2{.sidesets = right_ss, .value = 0, .component = 2};

    auto conds = sfem::create_dirichlet_conditions(fs, {left, right0, right1, right2}, es);
    f->add_constraint(conds);

    return test_linear_problem(f, smesh::Path("test_ssgmg_linear_elasticity_cube"));
}

int test_ssgmg_linear_elasticity_cube() { return linear_elasticity_cube("LinearElasticity"); }

// Block diagonals, no point diagonal: every level, the coarse solver's included, is preconditioned by blocks.
int test_ssgmg_generated_linear_elasticity_cube() { return linear_elasticity_cube("GeneratedLinearElasticity"); }

int test_ssgmg_sstet4_em_linear_elasticity_cube() {
    auto es = sfem::EXECUTION_SPACE_HOST;

    const char *SFEM_EXECUTION_SPACE{nullptr};
    SFEM_READ_ENV(SFEM_EXECUTION_SPACE, );

    if (SFEM_EXECUTION_SPACE) {
        es = sfem::execution_space_from_string(SFEM_EXECUTION_SPACE);
    }

    if (es == sfem::EXECUTION_SPACE_DEVICE) {
        fprintf(stderr,
                "warning: skipping test_ssgmg_sstet4_em_linear_elasticity_cube on DEVICE: "
                "gpu:em:LinearElasticity supports HEX8 / SSHEX8 blocks only\n");
        return SFEM_TEST_SKIPPED;
    }

    const char *SFEM_OPERATOR = "em:LinearElasticity";

    int SFEM_ELEMENT_REFINE_LEVEL = 4;
    SFEM_READ_ENV(SFEM_ELEMENT_REFINE_LEVEL, atoi);

    int SFEM_BASE_RESOLUTION = 2;
    SFEM_READ_ENV(SFEM_BASE_RESOLUTION, atoi);

    geom_t Lx = 1;
    auto   m  = sfem::Mesh::create_tet4_cube(sfem::Communicator::world(),
                                           SFEM_BASE_RESOLUTION,
                                           SFEM_BASE_RESOLUTION,
                                           SFEM_BASE_RESOLUTION,
                                           0,
                                           0,
                                           0,
                                           Lx,
                                           1,
                                           1);

    auto left_ss = sfem::Sideset::create_from_selector(
            m, [=](const geom_t x, const geom_t /*y*/, const geom_t /*z*/) -> bool { return x > -1e-5 && x < 1e-5; });

    auto right_ss = sfem::Sideset::create_from_selector(
            m, [=](const geom_t x, const geom_t /*y*/, const geom_t /*z*/) -> bool { return x > (Lx - 1e-5) && x < (Lx + 1e-5); });

    m = smesh::to_semistructured(SFEM_ELEMENT_REFINE_LEVEL, m, true, false);

    int  block_size = 3;
    auto fs         = sfem::FunctionSpace::create(m, block_size);

    auto f  = sfem::Function::create(fs);
    auto op = sfem::create_op(fs, SFEM_OPERATOR, es);
    op->initialize();
    f->add_operator(op);

    sfem::DirichletConditions::Condition left{.sidesets = left_ss, .value = -1, .component = 0};
    sfem::DirichletConditions::Condition right0{.sidesets = right_ss, .value = 1, .component = 0};
    sfem::DirichletConditions::Condition right1{.sidesets = right_ss, .value = 0, .component = 1};
    sfem::DirichletConditions::Condition right2{.sidesets = right_ss, .value = 0, .component = 2};

    auto conds = sfem::create_dirichlet_conditions(fs, {left, right0, right1, right2}, es);
    f->add_constraint(conds);

    return test_linear_problem(f, smesh::Path("test_ssgmg_sstet4_em_linear_elasticity_cube"));
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);

    SFEM_RUN_TEST(test_ssgmg_poisson_cube);
    SFEM_RUN_TEST(test_ssgmg_poisson_flat_elements);
    SFEM_RUN_TEST(test_ssgmg_linear_elasticity_cube);
    SFEM_RUN_TEST(test_ssgmg_generated_linear_elasticity_cube);
    SFEM_RUN_TEST(test_ssgmg_sstet4_em_linear_elasticity_cube);

    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}

