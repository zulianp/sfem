#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "sfem_test.hpp"

#include "sfem_Function.hpp"

#include "sfem_CRS.hpp"
#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

#include "sfem_API.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_Function_incore_cuda.hpp"
#include "sfem_BLAS_cuda.hpp"
#include "sfem_solver_cuda.hpp"
#endif

#include "sfem_ssmgc.hpp"

struct EnvOptions {
    sfem::ExecutionSpace execution_space;
    int                  base_resolution;
    real_t               disp_y;
    int                  enable_output;
    int                  element_refine_level;
    geom_t               y_top;
    std::string          operator_name;
    std::string          contact_case;
    int                  use_spmg;
    int                  enable_top_bc;
    std::string          ssmgc_yaml;
    int                  n_spheres;
    int                  resolution_ratio;
    std::string          element_type;

    static EnvOptions read() {
        EnvOptions ret{.execution_space      = sfem::EXECUTION_SPACE_HOST,
                       .base_resolution      = smesh::Env::read("SFEM_BASE_RESOLUTION", int(1)),
                       .disp_y               = smesh::Env::read("SFEM_DISP_Y", real_t(-0.05)),
                       .enable_output        = smesh::Env::read("SFEM_ENABLE_OUTPUT", int(0)),
                       .element_refine_level = smesh::Env::read("SFEM_ELEMENT_REFINE_LEVEL", int(2)),
                       .y_top                = smesh::Env::read("SFEM_Y_TOP", geom_t(0.05)),
                       .operator_name        = smesh::Env::read_string("SFEM_OPERATOR", "LinearElasticity"),
                       .contact_case         = smesh::Env::read_string("SFEM_CONTACT_CASE", "sphere"),
                       .use_spmg             = smesh::Env::read("SFEM_USE_SPMG", int(1)),
                       .enable_top_bc        = smesh::Env::read("SFEM_ENABLE_TOP_BC", int(0)),
                       .ssmgc_yaml           = smesh::Env::read_string("SFEM_SSMGC_YAML", ""),
                       .n_spheres            = smesh::Env::read("SFEM_N_SPHERES", int(2)),
                       .resolution_ratio     = smesh::Env::read("SFEM_RESOLUTION_RATIO", int(20)),
                       .element_type         = smesh::Env::read_string("SFEM_ELEMENT_TYPE", "HEX8")};

        const std::string execution_space = smesh::Env::read_string("SFEM_EXECUTION_SPACE", "");
        if (!execution_space.empty()) {
            ret.execution_space = sfem::execution_space_from_string(execution_space.c_str());
        }

        return ret;
    }
};

static void write_sdf_output(const std::shared_ptr<sfem::Communicator> &comm, const std::shared_ptr<smesh::Grid<geom_t>> &sdf) {
    if (!sdf) {
        return;
    }
    if (!comm || comm->rank() == 0) {
        sdf->to_file(smesh::Path("test_contact/sdf"));
    }
    if (comm) {
        comm->barrier();
    }
}

// The contact side may enter the obstacle by no more than this at the solution, 2e-3 of the
// imposed 0.05. The solver converges the linearised constraint, so what is left geometrically is
// the last linearisation's error, which the solver settings set: 2e-9 to 6e-6 across the cases
// with the defaults, up to 3.5e-5 with bench_MaMAL's (SFEM_ATOL=1e-8, capped coarse solve), as
// much as with trilinear sampling (3.4e-5).
static const real_t penetration_tol = 1e-4;

// The deepest penetration of the contact side into the obstacle at the displacement x: the gap
// sampled at the deformed contact nodes, over all ranks. Host data only.
static real_t max_penetration(const std::shared_ptr<sfem::ContactConditions> &contact_conds,
                              const std::shared_ptr<sfem::Communicator>      &comm,
                              const real_t *const                             x) {
    const ptrdiff_t     n = contact_conds->n_constrained_dofs();
    std::vector<real_t> g(n > 0 ? n : 1, 0);
    contact_conds->signed_distance(x, g.data());
    real_t deepest = 0;
    for (ptrdiff_t i = 0; i < n; ++i) {
        deepest = std::max(deepest, -g[i]);
    }
    deepest = comm ? comm->max(deepest) : deepest;
    printf("max penetration %g\n", (double)deepest);
    return deepest;
}

std::shared_ptr<sfem::ContactConditions> build_cuboid_sphere_contact(const std::shared_ptr<sfem::Function> &f,
                                                                     const EnvOptions                      &opts) {
    auto         fs               = f->space();
    auto         m                = fs->mesh();
    auto         comm             = m->comm();
    auto         es               = f->execution_space();
    const real_t disp_y           = opts.disp_y;
    const geom_t y_top            = opts.y_top;
    const int    resolution_ratio = opts.resolution_ratio;

    if (opts.enable_top_bc) {
        auto top_ss = sfem::Sideset::create_from_selector(m, [=](const geom_t /*x*/, const geom_t y, const geom_t /*z*/) -> bool {
            return y > (y_top - 1e-5) && y < (y_top + 1e-5);
        });

        sfem::DirichletConditions::Condition xtop{.sidesets = top_ss, .value = 0, .component = 0};
        sfem::DirichletConditions::Condition ytop{.sidesets = top_ss, .value = disp_y, .component = 1};
        sfem::DirichletConditions::Condition ztop{.sidesets = top_ss, .value = 0, .component = 2};

        auto conds = sfem::create_dirichlet_conditions(fs, {xtop, ytop, ztop}, es);
        f->add_constraint(conds);

    } else {
        auto left_right = sfem::Sideset::create_from_selector(
                m, [=](const geom_t x, const geom_t /*y*/, const geom_t /*z*/) -> bool { return fabs(x) < 1e-8 || fabs(x - 1) < 1e-8; });

        sfem::DirichletConditions::Condition x_bc{.sidesets = left_right, .value = 0, .component = 0};
        sfem::DirichletConditions::Condition y_bc{.sidesets = left_right, .value = disp_y, .component = 1};
        sfem::DirichletConditions::Condition z_bc{.sidesets = left_right, .value = 0, .component = 2};

        auto conds = sfem::create_dirichlet_conditions(fs, {x_bc, y_bc, z_bc}, es);
        f->add_constraint(conds);
    }

    auto bottom_ss = sfem::Sideset::create_from_selector(
            m, [=](const geom_t /*x*/, const geom_t y, const geom_t /*z*/) -> bool { return y > -1e-5 && y < 1e-5; });

    ptrdiff_t n_contact_faces = 0;
    for (const auto &s : bottom_ss) {
        n_contact_faces += s ? s->size() : 0;
    }
    if (comm->sum(real_t(n_contact_faces)) <= 0) {
        SFEM_ERROR("test_contact: no contact faces on any rank\n");
    }

    const ptrdiff_t n  = static_cast<ptrdiff_t>(opts.base_resolution) * smesh::semistructured_level(*fs->mesh());
    const ptrdiff_t nx = n * resolution_ratio * 2;
    const ptrdiff_t ny = n * 2;
    const ptrdiff_t nz = n * resolution_ratio * 2;

    auto sdf = smesh::create_sdf(comm,
                                 nx,
                                 ny,
                                 nz,
                                 -0.1,
                                 -0.2,
                                 -0.1,
                                 1.1,
                                 y_top * 0.5,
                                 1.1,
                                 [](const geom_t x, const geom_t y, const geom_t z) -> geom_t {
                                     // Half-sphere
                                     geom_t cx = 0.5, cy = -0.5, cz = 0.5;
                                     geom_t radius = 0.5;

                                     geom_t dx = cx - x;
                                     geom_t dy = cy - y;
                                     geom_t dz = cz - z;

                                     geom_t dd = radius - sqrt(dx * dx + dy * dy + dz * dz);
                                     return dd;
                                 });

    if (opts.enable_output) write_sdf_output(comm, sdf);

    auto contact_conds = sfem::ContactConditions::create(fs, sdf, bottom_ss, es);
    return contact_conds;
}

std::shared_ptr<sfem::ContactConditions> build_cuboid_highfreq_contact(const std::shared_ptr<sfem::Function> &f,
                                                                       const EnvOptions                      &opts) {
    auto         fs               = f->space();
    auto         m                = fs->mesh();
    auto         comm             = m->comm();
    auto         es               = f->execution_space();
    const real_t disp_y           = opts.disp_y;
    const geom_t y_top            = opts.y_top;
    const int    resolution_ratio = opts.resolution_ratio;

    if (opts.enable_top_bc) {
        auto top_ss = sfem::Sideset::create_from_selector(m, [=](const geom_t /*x*/, const geom_t y, const geom_t /*z*/) -> bool {
            return y > (y_top - 1e-5) && y < (y_top + 1e-5);
        });

        sfem::DirichletConditions::Condition xtop{.sidesets = top_ss, .value = 0, .component = 0};
        sfem::DirichletConditions::Condition ytop{.sidesets = top_ss, .value = disp_y, .component = 1};
        sfem::DirichletConditions::Condition ztop{.sidesets = top_ss, .value = 0, .component = 2};

        auto conds = sfem::create_dirichlet_conditions(fs, {xtop, ytop, ztop}, es);
        f->add_constraint(conds);

    } else {
        auto ss = sfem::Sideset::create_from_selector(
                m, [=](const geom_t x, const geom_t /*y*/, const geom_t /*z*/) -> bool { return fabs(x) < 1e-8 || fabs(x - 1) < 1e-8; });

        sfem::DirichletConditions::Condition x_bc{.sidesets = ss, .value = 0, .component = 0};
        sfem::DirichletConditions::Condition y_bc{.sidesets = ss, .value = disp_y, .component = 1};
        sfem::DirichletConditions::Condition z_bc{.sidesets = ss, .value = 0, .component = 2};

        auto conds = sfem::create_dirichlet_conditions(fs, {x_bc, y_bc, z_bc}, es);
        f->add_constraint(conds);
    }

    auto bottom_ss = sfem::Sideset::create_from_selector(
            m, [=](const geom_t /*x*/, const geom_t y, const geom_t /*z*/) -> bool { return y > -1e-5 && y < 1e-5; });

    const int n   = opts.base_resolution * smesh::semistructured_level(*fs->mesh());
    auto      sdf = smesh::create_sdf(comm,
                                 n * resolution_ratio * 2,
                                 n * 1 * 2,
                                 n * resolution_ratio * 2,
                                 0.1,
                                 -0.2,
                                 0.1,
                                 0.9,
                                 y_top * 0.5,
                                 0.9,
                                 [](const geom_t x, const geom_t y, const geom_t z) -> geom_t {
                                     // High-freq surface
                                     const geom_t cx = 0.6 * (1 - (x - .5) * (x - .5));
                                     const geom_t cz = 0.6 * (1 - (z - .5) * (z - .5));

                                     geom_t fx = 0.1 * cos(cx * 3.14 * 8) * cx * cx + 0.02 * cos(cx * 3.14 * 16);
                                     geom_t fz = 0.1 * cos(cz * 3.14 * 8) * cz * cz + 0.02 * cos(cx * 3.14 * 16);
                                     fx += 0.005 * cos(cx * 3.14 * 32);
                                     fz += 0.005 * cos(cz * 3.14 * 32);
                                     fx += 0.0025 * cos(cx * 3.14 * 64);
                                     fz += 0.0025 * cos(cz * 3.14 * 64);

                                     fx += 0.001 * cos(3.14 + cx * 3.14 * 128);
                                     fz += 0.001 * cos(3.14 + cz * 3.14 * 128);
                                     fx += 0.001 * cos(cx * 3.14 * 256);
                                     fz += 0.001 * cos(cz * 3.14 * 256);

                                     fx += 0.001 * cos(cx * 3.14 * 512);
                                     fz += 0.001 * cos(cz * 3.14 * 512);

                                     const geom_t obstacle = -0.1 - fx - fz;
                                     return obstacle - y;
                                 });

    if (opts.enable_output) write_sdf_output(comm, sdf);

    auto contact_conds = sfem::ContactConditions::create(fs, sdf, {bottom_ss}, es);
    return contact_conds;
}

std::shared_ptr<sfem::ContactConditions> build_cuboid_multisphere_contact(const std::shared_ptr<sfem::Function> &f,
                                                                          const EnvOptions                      &opts) {
    auto         fs     = f->space();
    auto         m      = fs->mesh();
    auto         comm   = m->comm();
    auto         es     = f->execution_space();
    const real_t disp_y = opts.disp_y;
    const geom_t y_top  = opts.y_top;

    if (opts.enable_top_bc) {
        auto top_ss = sfem::Sideset::create_from_selector(m, [=](const geom_t /*x*/, const geom_t y, const geom_t /*z*/) -> bool {
            return y > (y_top - 1e-5) && y < (y_top + 1e-5);
        });

        sfem::DirichletConditions::Condition xtop{.sidesets = top_ss, .value = 0, .component = 0};
        sfem::DirichletConditions::Condition ytop{.sidesets = top_ss, .value = disp_y, .component = 1};
        sfem::DirichletConditions::Condition ztop{.sidesets = top_ss, .value = 0, .component = 2};

        auto conds = sfem::create_dirichlet_conditions(fs, {xtop, ytop, ztop}, es);
        f->add_constraint(conds);

    } else {
        auto ss = sfem::Sideset::create_from_selector(
                m, [=](const geom_t x, const geom_t /*y*/, const geom_t /*z*/) -> bool { return fabs(x) < 1e-8 || fabs(x - 1) < 1e-8; });

        sfem::DirichletConditions::Condition x_bc{.sidesets = ss, .value = 0, .component = 0};
        sfem::DirichletConditions::Condition y_bc{.sidesets = ss, .value = disp_y, .component = 1};
        sfem::DirichletConditions::Condition z_bc{.sidesets = ss, .value = 0, .component = 2};

        auto conds = sfem::create_dirichlet_conditions(fs, {x_bc, y_bc, z_bc}, es);
        f->add_constraint(conds);
    }

    auto bottom_ss = sfem::Sideset::create_from_selector(
            m, [=](const geom_t /*x*/, const geom_t y, const geom_t /*z*/) -> bool { return y > -1e-5 && y < 1e-5; });

    const int n         = opts.base_resolution * smesh::semistructured_level(*fs->mesh());
    const int n_spheres = opts.n_spheres;
    auto      sdf       = smesh::create_sdf(comm,
                                 n * 5 * 2,
                                 n * 1 * 2,
                                 n * 5 * 2,
                                 -0.1,
                                 -0.2,
                                 -0.1,
                                 1.1,
                                 y_top * 0.5,
                                 1.1,
                                 [n_spheres](const geom_t x, const geom_t y, const geom_t z) -> geom_t {
                                     geom_t       dd = 1000000;
                                     const geom_t hx = 1. / (n_spheres + 1);
                                     const geom_t hz = 1. / (n_spheres + 1);

                                     for (int i = 0; i < n_spheres; i++) {
                                         for (int j = 0; j < n_spheres; j++) {
                                             geom_t cx = hx + i * hx, cy = -0.1, cz = hz + j * hz;
                                             geom_t radius = 1. / (8 + n_spheres);

                                             const geom_t dx = cx - x;
                                             const geom_t dy = cy - y;
                                             const geom_t dz = cz - z;

                                             const geom_t ddij = radius - sqrt(dx * dx + dy * dy + dz * dz);
                                             dd                = fabs(ddij) < fabs(dd) ? ddij : dd;
                                         }
                                     }

                                     return dd;
                                 });

    if (opts.enable_output) write_sdf_output(comm, sdf);

    auto contact_conds = sfem::ContactConditions::create(fs, sdf, {bottom_ss}, es);
    return contact_conds;
}

int test_contact() {
    auto             comm = sfem::Communicator::world();
    const EnvOptions opts = EnvOptions::read();

    const sfem::ExecutionSpace es               = opts.execution_space;
    const geom_t               y_top            = opts.y_top;
    const int                  resolution_ratio = opts.resolution_ratio;

    const ptrdiff_t nx = opts.base_resolution * resolution_ratio;
    const ptrdiff_t ny = opts.base_resolution * 1;
    const ptrdiff_t nz = opts.base_resolution * resolution_ratio;

    std::shared_ptr<sfem::Mesh> mesh;
    {
        std::string et = opts.element_type;
        for (auto &c : et) {
            c = static_cast<char>(::toupper(static_cast<unsigned char>(c)));
        }
        if (et == "TET4" || et == "SSTET4" || et == "TET") {
            mesh = sfem::Mesh::create_tet4_cube(comm, nx, ny, nz, 0, 0, 0, 1, y_top, 1);
        } else {
            mesh = sfem::Mesh::create_hex8_cube(comm, nx, ny, nz, 0, 0, 0, 1, y_top, 1);
        }
    }
    SFEM_TEST_ASSERT(mesh != nullptr);

    SFEM_TEST_ASSERT(opts.element_refine_level > 1);

    mesh = smesh::to_semistructured(opts.element_refine_level, mesh, true, false);
    SFEM_TEST_ASSERT(mesh != nullptr);
    if (!smesh::is_hex_ss_family(mesh->element_type(0))) {
        setenv("SFEM_COARSE_OP_TYPE", sfem::op_type::MATRIX_FREE, 1);
    }
    const int block_size = mesh->spatial_dimension();
    auto      fs         = sfem::FunctionSpace::create(mesh, block_size);

    auto f  = sfem::Function::create(fs);
    auto op = sfem::create_op(fs, opts.operator_name, es);
    op->initialize();

    f->add_operator(op);

    if (opts.enable_output) smesh::create_directory("test_contact");

    std::shared_ptr<sfem::ContactConditions> contact_conds;

    if (opts.contact_case == "hifreq") {
        contact_conds = build_cuboid_highfreq_contact(f, opts);
    } else if (opts.contact_case == "sphere") {
        contact_conds = build_cuboid_sphere_contact(f, opts);
    } else if (opts.contact_case == "multisphere") {
        contact_conds = build_cuboid_multisphere_contact(f, opts);
    } else {
        SFEM_ERROR("SFEM_CONTACT_CASE=%s not valid!\n", opts.contact_case.c_str());
    }

    const ptrdiff_t ndofs = fs->n_dofs();
    auto            x     = sfem::create_buffer<real_t>(ndofs, es);
    auto            rhs   = sfem::create_buffer<real_t>(ndofs, es);
    auto            gap   = sfem::create_buffer<real_t>(ndofs, es);

    f->apply_constraints(rhs->data());
    // contact_conds->update(x->data()); // FIXME
    contact_conds->init();

    f->apply_constraints(x->data());

    if (opts.use_spmg) {
        std::shared_ptr<sfem::Input> in;

        if (!opts.ssmgc_yaml.empty()) {
            in = sfem::YAMLNoIndent::create_from_file(opts.ssmgc_yaml.c_str());
        }

        auto solver = sfem::create_ssmgc(f, contact_conds, in);
        SFEM_TEST_ASSERT(solver->apply(rhs->data(), x->data()) == SFEM_SUCCESS);
    } else {
        auto solver = sfem::create_shifted_penalty(f, contact_conds, nullptr);
        SFEM_TEST_ASSERT(solver->apply(rhs->data(), x->data()) == SFEM_SUCCESS);
    }

    if (es != sfem::EXECUTION_SPACE_DEVICE) {
        SFEM_TEST_ASSERT(max_penetration(contact_conds, comm, x->data()) < penetration_tol);
    }

    if (opts.enable_output) {
        contact_conds->update(x->data());

        if (smesh::semistructured_export_as_standard(fs->mesh(), smesh::Path("test_contact/mesh")) != SFEM_SUCCESS) {
            SFEM_ERROR("test_contact: failed to export mesh\n");
        }

        auto out = f->output();
        out->set_output_dir(smesh::Path("test_contact/out"));
        out->enable_AoS_to_SoA(true);

        if (es != sfem::EXECUTION_SPACE_DEVICE) {
            contact_conds->signed_distance_for_mesh_viz(x->data(), gap->data());
            out->write("gap", gap->data());
        }

        out->write("rhs", smesh::to_host(rhs)->data());
        x = smesh::to_host(x);

        out->write("disp", x->data());

        // FIXME
        if (es != sfem::EXECUTION_SPACE_DEVICE) {
            auto blas = sfem::blas<real_t>(es);
            blas->zeros(rhs->size(), rhs->data());
            f->gradient(x->data(), rhs->data());

            blas->zeros(x->size(), x->data());
            contact_conds->full_apply_boundary_mass_inverse(rhs->data(), x->data());
            out->write("contact_stress", x->data());
        }
    }

    return SFEM_TEST_SUCCESS;
}

static ptrdiff_t sideset_n_local(const std::vector<std::shared_ptr<sfem::Sideset>> &ss) {
    ptrdiff_t n = 0;
    for (const auto &s : ss) {
        n += s ? s->size() : 0;
    }
    return n;
}

static int run_ssmgc_on_ss_mesh(const std::shared_ptr<sfem::Mesh>                 &ss,
                                const int                                          block_size,
                                const std::vector<std::shared_ptr<sfem::Sideset>> &contact_sides,
                                const std::shared_ptr<smesh::Grid<geom_t>>        &sdf,
                                const geom_t                                       disp_y,
                                const char                                        *op_name  = "LinearElasticity",
                                const char                                        *out_dir  = nullptr,
                                std::vector<real_t>                               *solution = nullptr,
                                const sfem::ExecutionSpace                         es       = sfem::EXECUTION_SPACE_HOST,
                                const bool                                         levels   = true) {
    SFEM_TEST_ASSERT(ss != nullptr);
    SFEM_TEST_ASSERT(!contact_sides.empty());
    auto comm = ss->comm();
    if (comm->sum(real_t(sideset_n_local(contact_sides))) <= 0) {
        SFEM_ERROR("run_ssmgc_on_ss_mesh: no contact faces on any rank\n");
    }

    for (const auto &block : ss->blocks()) {
        if (!smesh::is_hex_ss_family(block->element_type())) setenv("SFEM_COARSE_OP_TYPE", sfem::op_type::MATRIX_FREE, 1);
    }

    auto fs = sfem::FunctionSpace::create(ss, block_size);
    auto f  = sfem::Function::create(fs);
    auto op = sfem::create_op(fs, op_name, es);
    SFEM_TEST_ASSERT(op != nullptr);
    SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
    f->add_operator(op);
    // The linear materials take SSMGC's linear path, the others its nonlinear one.
    const bool linear = std::string(op_name) == "LinearElasticity";
    SFEM_TEST_ASSERT(f->is_linear() == linear);

    const int dim  = ss->spatial_dimension();
    auto      wall = sfem::Sideset::create_from_selector(ss, [](const geom_t x, const geom_t /*y*/, const geom_t /*z*/) -> bool {
        return fabs(x) < 1e-8 || fabs(x - 1) < 1e-8;
    });
    if (comm->sum(real_t(sideset_n_local(wall))) <= 0) {
        SFEM_ERROR("run_ssmgc_on_ss_mesh: no wall faces on any rank\n");
    }

    std::vector<sfem::DirichletConditions::Condition> dcs;
    for (int c = 0; c < dim; ++c) {
        dcs.push_back(
                sfem::DirichletConditions::Condition{.sidesets = wall, .value = (c == 1 ? disp_y : real_t(0)), .component = c});
    }
    f->add_constraint(sfem::create_dirichlet_conditions(fs, dcs, es));

    auto contact_conds = sfem::ContactConditions::create(fs, sdf, contact_sides, es);
    SFEM_TEST_ASSERT(contact_conds != nullptr);
    if (comm->sum(real_t(contact_conds->n_constrained_dofs())) <= 0) {
        SFEM_ERROR("run_ssmgc_on_ss_mesh: no constrained contact dofs on any rank\n");
    }
    SFEM_TEST_ASSERT(contact_conds->ss_sides() != nullptr);

    const ptrdiff_t ndofs = fs->n_dofs();
    auto            x     = sfem::create_buffer<real_t>(ndofs, es);
    auto            rhs   = sfem::create_buffer<real_t>(ndofs, es);
    auto            blas  = sfem::blas<real_t>(es);
    blas->zeros(ndofs, x->data());
    blas->zeros(ndofs, rhs->data());
    f->apply_constraints(rhs->data());
    contact_conds->init();
    f->apply_constraints(x->data());

    std::shared_ptr<sfem::Operator<real_t>> solver;
    if (levels) {
        solver = sfem::create_ssmgc(f, contact_conds, nullptr);
    } else {
        solver = sfem::create_shifted_penalty(f, contact_conds, nullptr);
    }
    SFEM_TEST_ASSERT(solver != nullptr);
    SFEM_TEST_ASSERT(solver->apply(rhs->data(), x->data()) == SFEM_SUCCESS);
    if (es != sfem::EXECUTION_SPACE_HOST) {
        // The rest reads the solution on the host; a device solution is judged against a host one.
        x = smesh::to_host(x);
        if (solution) solution->assign(x->data(), x->data() + ndofs);
        return SFEM_TEST_SUCCESS;
    }

    real_t nrm = 0;
    for (ptrdiff_t i = 0; i < ndofs; ++i) {
        SFEM_TEST_ASSERT(std::isfinite(x->data()[i]));
        nrm += x->data()[i] * x->data()[i];
    }
    SFEM_TEST_ASSERT(std::isfinite(nrm));
    SFEM_TEST_ASSERT(max_penetration(contact_conds, comm, x->data()) < penetration_tol);
    if (solution) solution->assign(x->data(), x->data() + ndofs);

    const int enable_output = smesh::Env::read("SFEM_ENABLE_OUTPUT", int(0));
    if (enable_output && out_dir && out_dir[0]) {
        const smesh::Path root(out_dir);
        smesh::create_directory(root);
        contact_conds->update(x->data());

        if (smesh::semistructured_export_as_standard(fs->mesh(), root / "mesh") != SFEM_SUCCESS) {
            SFEM_ERROR("run_ssmgc_on_ss_mesh: failed to export mesh to %s\n", out_dir);
        }
        if (sdf && (!comm || comm->rank() == 0)) {
            sdf->to_file(root / "sdf");
        }

        auto gap = sfem::create_host_buffer<real_t>(ndofs);
        std::fill(gap->data(), gap->data() + ndofs, real_t(0));
        contact_conds->signed_distance_for_mesh_viz(x->data(), gap->data());

        auto grad = sfem::create_host_buffer<real_t>(ndofs);
        std::fill(grad->data(), grad->data() + ndofs, real_t(0));
        f->gradient(x->data(), grad->data());
        auto stress = sfem::create_host_buffer<real_t>(ndofs);
        std::fill(stress->data(), stress->data() + ndofs, real_t(0));
        contact_conds->full_apply_boundary_mass_inverse(grad->data(), stress->data());

        auto out = f->output();
        out->set_output_dir(root / "out");
        out->enable_AoS_to_SoA(true);
        out->write("gap", gap->data());
        out->write("rhs", rhs->data());
        out->write("disp", x->data());
        out->write("contact_stress", stress->data());

        if (!comm || comm->rank() == 0) {
            printf("Wrote %s/{mesh,sdf,out/{disp,gap,rhs,contact_stress}}\n", out_dir);
        }
    }
    return SFEM_TEST_SUCCESS;
}

int test_checkerboard_hex_ssmgc() {
    auto hex = sfem::Mesh::create_hex8_checkerboard_cube(sfem::Communicator::self(), 2, 2, 2);
    auto ss  = smesh::to_semistructured(2, hex, true, false);
    SFEM_TEST_ASSERT(ss != nullptr);

    auto contact_ss = sfem::Sideset::create_from_selector(
            ss, [](const geom_t /*x*/, const geom_t y, const geom_t /*z*/) -> bool { return y > -1e-5 && y < 1e-5; });
    SFEM_TEST_ASSERT(contact_ss.size() >= 2);

    auto comm = ss->comm();
    auto sdf  = smesh::create_sdf(
            comm, 16, 8, 16, -0.1, -0.2, -0.1, 1.1, 0.2, 1.1, [](const geom_t x, const geom_t y, const geom_t z) -> geom_t {
                const geom_t cx = 0.5, cy = -0.5, cz = 0.5, radius = 0.5;
                const geom_t dx = cx - x, dy = cy - y, dz = cz - z;
                return radius - sqrt(dx * dx + dy * dy + dz * dz);
            });
    return run_ssmgc_on_ss_mesh(ss, 3, contact_ss, sdf, real_t(-0.05));
}

// The device (SFEM_EXECUTION_SPACE=device) against the host, by create_ssmgc, whose coarse levels are all a derefine of the
// operator, or, without levels, by create_shifted_penalty.
int device_vs_host(const bool levels) {
    if (EnvOptions::read().execution_space != sfem::EXECUTION_SPACE_DEVICE) return SFEM_TEST_SKIPPED;
    auto hex = sfem::Mesh::create_hex8_checkerboard_cube(sfem::Communicator::self(), 2, 2, 2);
    auto ss  = smesh::to_semistructured(4, hex, true, false);
    SFEM_TEST_ASSERT(ss != nullptr);

    auto contact_ss = sfem::Sideset::create_from_selector(
            ss, [](const geom_t /*x*/, const geom_t y, const geom_t /*z*/) -> bool { return y > -1e-5 && y < 1e-5; });
    auto comm = ss->comm();
    auto sdf  = smesh::create_sdf(
            comm, 16, 8, 16, -0.1, -0.2, -0.1, 1.1, 0.2, 1.1, [](const geom_t x, const geom_t y, const geom_t z) -> geom_t {
                const geom_t cx = 0.5, cy = -0.5, cz = 0.5, radius = 0.5;
                const geom_t dx = cx - x, dy = cy - y, dz = cz - z;
                return radius - sqrt(dx * dx + dy * dy + dz * dz);
            });
    std::vector<real_t> host, device;
    for (auto *const u : {&host, &device}) {
        const auto es = u == &host ? sfem::EXECUTION_SPACE_HOST : sfem::EXECUTION_SPACE_DEVICE;
        SFEM_TEST_ASSERT(
                run_ssmgc_on_ss_mesh(ss, 3, contact_ss, sdf, real_t(-0.05), "LinearElasticity", nullptr, u, es, levels) ==
                SFEM_TEST_SUCCESS);
    }
    real_t worst = 0, scale = 0;
    for (size_t i = 0; i < host.size(); ++i) {
        worst = std::max(worst, std::abs(host[i] - device[i]));
        scale = std::max(scale, std::abs(host[i]));
    }
    printf("  level 4: device against host %.3g (max |u| %g)\n", (double)(worst / scale), (double)scale);
    SFEM_TEST_ASSERT(worst <= 1e-5 * scale);
    return SFEM_TEST_SUCCESS;
}

int test_checkerboard_hex_ssmgc_device_vs_host() { return device_vs_host(true); }

int test_checkerboard_hex_shifted_penalty_device_vs_host() { return device_vs_host(false); }

int test_tet_ssmgc() {
    auto tet = sfem::Mesh::create_tet4_cube(sfem::Communicator::world(), 2, 2, 2);
    auto ss  = smesh::to_semistructured(2, tet, true, false);
    SFEM_TEST_ASSERT(ss != nullptr);

    auto contact_ss = sfem::Sideset::create_from_selector(
            ss, [](const geom_t /*x*/, const geom_t y, const geom_t /*z*/) -> bool { return y > -1e-5 && y < 1e-5; });
    SFEM_TEST_ASSERT(!contact_ss.empty());

    auto comm = ss->comm();
    auto sdf  = smesh::create_sdf(
            comm, 16, 8, 16, -0.1, -0.2, -0.1, 1.1, 0.2, 1.1, [](const geom_t x, const geom_t y, const geom_t z) -> geom_t {
                const geom_t cx = 0.5, cy = -0.5, cz = 0.5, radius = 0.5;
                const geom_t dx = cx - x, dy = cy - y, dz = cz - z;
                return radius - sqrt(dx * dx + dy * dy + dz * dz);
            });
    return run_ssmgc_on_ss_mesh(ss, 3, contact_ss, sdf, real_t(-0.05));
}

// The contact on the hexahedra of a mesh, its first block, and on its tetrahedra.
int test_hex8_tet4_ssmgc() {
    auto comm = sfem::Communicator::self();
    auto sdf  = smesh::create_sdf(
            comm, 16, 8, 16, -0.1, -0.2, -0.1, 1.1, 0.2, 1.1, [](const geom_t x, const geom_t y, const geom_t z) -> geom_t {
                const geom_t cx = 0.5, cy = -0.5, cz = 0.5, radius = 0.5;
                const geom_t dx = cx - x, dy = cy - y, dz = cz - z;
                return radius - sqrt(dx * dx + dy * dy + dz * dz);
            });
    for (const bool top : {false, true}) {
        auto mesh = sfem::Mesh::create_hex8_tet4_cube(comm, 2, 2, 2);
        auto x    = mesh->points()->data();
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {  // turned: z = 0, or z = 1, comes to y = 0
            const geom_t y = x[1][i], z = x[2][i];
            x[1][i] = top ? 1 - z : z;
            x[2][i] = top ? y : 1 - y;
        }
        auto ss   = smesh::to_semistructured(2, mesh, true, false);
        auto side = sfem::Sideset::create_from_selector(
                ss, [](const geom_t /*x*/, const geom_t y, const geom_t /*z*/) -> bool { return y > -1e-5 && y < 1e-5; });
        for (const auto &s : side) {
            SFEM_TEST_ASSERT(s->size() == 0 || smesh::is_tet_ss_family(ss->element_type(s->block_id())) == top);
        }
        SFEM_TEST_ASSERT(run_ssmgc_on_ss_mesh(ss, 3, side, sdf, real_t(-0.05)) == SFEM_TEST_SUCCESS);
    }
    return SFEM_TEST_SUCCESS;
}

int test_quad2d_ssmgc() {
    auto quad = sfem::Mesh::create_quad4_square(sfem::Communicator::self(), 2, 2, 0, 0, 1, 1);
    auto ss   = smesh::to_semistructured(2, quad, true, false);
    SFEM_TEST_ASSERT(ss != nullptr);
    SFEM_TEST_EQ(ss->spatial_dimension(), 2);

    auto contact_ss = sfem::Sideset::create_from_selector(
            ss, [](const geom_t /*x*/, const geom_t y, const geom_t /*z*/) -> bool { return y > -1e-5 && y < 1e-5; });
    SFEM_TEST_ASSERT(!contact_ss.empty());

    auto comm = ss->comm();
    auto sdf  = smesh::create_sdf(
            comm, 16, 8, 4, -0.1, -0.2, -0.1, 1.1, 0.2, 0.1, [](const geom_t x, const geom_t y, const geom_t /*z*/) -> geom_t {
                const geom_t cx = 0.5, cy = -0.5, radius = 0.5;
                const geom_t dx = cx - x, dy = cy - y;
                return radius - sqrt(dx * dx + dy * dy);
            });
    return run_ssmgc_on_ss_mesh(ss, 2, contact_ss, sdf, real_t(-0.05));
}

int test_function_is_linear() {
    auto mesh = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 1, 1, 1, 0, 0, 0, 1, 1, 1);
    SFEM_TEST_ASSERT(mesh != nullptr);
    auto fs = sfem::FunctionSpace::create(mesh, 3);
    auto f  = sfem::Function::create(fs);
    SFEM_TEST_ASSERT(f->is_linear());

    auto le = sfem::create_op(fs, "LinearElasticity", sfem::EXECUTION_SPACE_HOST);
    SFEM_TEST_ASSERT(le != nullptr);
    SFEM_TEST_ASSERT(le->initialize() == SFEM_SUCCESS);
    f->add_operator(le);
    SFEM_TEST_ASSERT(f->is_linear());

    auto mass = sfem::create_op(fs, "LumpedMass", sfem::EXECUTION_SPACE_HOST);
    SFEM_TEST_ASSERT(mass != nullptr);
    SFEM_TEST_ASSERT(mass->initialize() == SFEM_SUCCESS);
    f->add_operator(mass);
    SFEM_TEST_ASSERT(f->is_linear());

    auto f_nl = sfem::Function::create(fs);
    auto nh   = sfem::create_op(fs, "NeoHookeanOgden", sfem::EXECUTION_SPACE_HOST);
    SFEM_TEST_ASSERT(nh != nullptr);
    SFEM_TEST_ASSERT(nh->initialize() == SFEM_SUCCESS);
    f_nl->add_operator(nh);
    SFEM_TEST_ASSERT(!f_nl->is_linear());
    return SFEM_TEST_SUCCESS;
}

int test_contact_neohookean() {
    auto comm = sfem::Communicator::world();
    if (comm && comm->size() > 1) {
        return SFEM_TEST_SUCCESS;
    }

    auto hex = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 2, 1, 2, 0, 0, 0, 1, 1, 1);
    auto ss  = smesh::to_semistructured(2, hex, true, false);
    SFEM_TEST_ASSERT(ss != nullptr);

    auto contact_ss = sfem::Sideset::create_from_selector(
            ss, [](const geom_t /*x*/, const geom_t y, const geom_t /*z*/) -> bool { return y > -1e-5 && y < 1e-5; });
    SFEM_TEST_ASSERT(!contact_ss.empty());

    auto sdf = smesh::create_sdf(
            ss->comm(), 8, 4, 8, -0.1, -0.2, -0.1, 1.1, 0.2, 1.1, [](const geom_t x, const geom_t y, const geom_t z) -> geom_t {
                const geom_t cx = 0.5, cy = -0.5, cz = 0.5, radius = 0.5;
                const geom_t dx = cx - x, dy = cy - y, dz = cz - z;
                return radius - sqrt(dx * dx + dy * dy + dz * dz);
            });
    return run_ssmgc_on_ss_mesh(ss, 3, contact_ss, sdf, real_t(-0.05), "NeoHookeanOgden", "test_contact_neohookean");
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);

    SFEM_RUN_TEST(test_contact);
    // SFEM_MGSDF_CONTACT_ONLY=1 runs test_contact alone (workflows/bench_MaMAL): the solver's
    // statistics file (SFEM_SHIFTED_PENALTY_MULTIGRID_STATS_PATH) is then its solve's, which each
    // later test's solve would overwrite.
    if (!smesh::Env::read("SFEM_MGSDF_CONTACT_ONLY", int(0))) {
        SFEM_RUN_TEST(test_checkerboard_hex_ssmgc);
        SFEM_RUN_TEST(test_checkerboard_hex_ssmgc_device_vs_host);
        SFEM_RUN_TEST(test_checkerboard_hex_shifted_penalty_device_vs_host);
        SFEM_RUN_TEST(test_tet_ssmgc);
        SFEM_RUN_TEST(test_hex8_tet4_ssmgc);
        SFEM_RUN_TEST(test_quad2d_ssmgc);
        SFEM_RUN_TEST(test_function_is_linear);
        SFEM_RUN_TEST(test_contact_neohookean);
    }

    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
