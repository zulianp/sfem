#include "sfem_test.hpp"

#include "sfem_API.hpp"
#include "sfem_OpFactory.hpp"

#include <ryml.hpp>
#include <ryml_std.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

// Every element a generated operator meshes has to be reachable, whatever the
// caller asked for.
//
// The wrapper picks affine or isoparametric geometry once per operator, from a
// runtime flag, and then calls one dimension-generic entry point.  That entry
// point switches on the element type and serves only the elements whose kernel
// was generated in the mode it stands for -- and the two modes do not cover the
// same elements.  A constant-P1 simplex has no isoparametric kernel at all,
// because its affine kernel already computes the same numbers, so TET4 and TRI3
// are unreachable with the flag off.  A quadrilateral has no affine kernel in
// 2D, so QUAD4 is unreachable with the flag on.  Whichever way the flag is set,
// some element the operator meshes falls through to `unsupported_dispatch`.
//
// So this drives each element in both settings.  The geometry mode is the
// operator's business, not the caller's, wherever the element leaves no choice.
namespace {

    // "quad4:2" is the QUAD4 mesh refined to level 2.
    std::shared_ptr<sfem::FunctionSpace> space_for(const std::string &mesh, const int block_size) {
        const auto at = mesh.find(':');
        if (at != std::string::npos) {
            auto coarse = space_for(mesh.substr(0, at), block_size)->mesh();
            return sfem::FunctionSpace::create(smesh::to_semistructured(std::stoi(mesh.substr(at + 1)), coarse, true, false),
                                               block_size);
        }
        auto comm = sfem::Communicator::self();
        if (mesh == "tet4") {
            return sfem::FunctionSpace::create(sfem::Mesh::create_tet4_cube(comm, 1, 1, 1), block_size);
        }
        if (mesh == "hex8") {
            return sfem::FunctionSpace::create(sfem::Mesh::create_hex8_cube(comm, 1, 1, 1), block_size);
        }
        if (mesh == "tri3") {
            return sfem::FunctionSpace::create(sfem::Mesh::create_tri3_square(comm, 1, 1, 0, 0, 1, 1), block_size);
        }
        return sfem::FunctionSpace::create(sfem::Mesh::create_quad4_square(comm, 1, 1, 0, 0, 1, 1), block_size);
    }

    int failures = 0;

    void drive(const std::string &op_name, const std::string &mesh, const int block_size, const bool affine) {
        auto space = space_for(mesh, block_size);
        auto op    = sfem::OpFactory::create(space, op_name.c_str(), sfem::EXECUTION_SPACE_HOST);
        if (!op) {
            fprintf(stderr, "%s: no op on %s\n", op_name.c_str(), mesh.c_str());
            ++failures;
            return;
        }
        op->set_option("ASSUME_AFFINE", affine);

        const ptrdiff_t ndofs = space->n_dofs();
        auto            state = sfem::create_host_buffer<real_t>(ndofs);
        auto            out   = sfem::create_host_buffer<real_t>(ndofs);
        for (ptrdiff_t i = 0; i < ndofs; ++i) {
            state->data()[i] = real_t(0.001) * real_t(i % 7);
        }

        if (op->gradient(state->data(), out->data()) != SFEM_SUCCESS) {
            fprintf(stderr,
                    "UNROUTABLE %s gradient on %s with ASSUME_AFFINE=%d\n",
                    op_name.c_str(),
                    mesh.c_str(),
                    (int)affine);
            ++failures;
            return;
        }

        for (ptrdiff_t i = 0; i < ndofs; ++i) {
            if (!std::isfinite(out->data()[i])) {
                fprintf(stderr,
                        "NON-FINITE %s gradient on %s with ASSUME_AFFINE=%d\n",
                        op_name.c_str(),
                        mesh.c_str(),
                        (int)affine);
                ++failures;
                return;
            }
        }
    }

    // A linear operator's energy along x + t h is x.Ax / 2 + t h.Ax + t^2 h.Ah / 2: `value` and `value_steps`
    // against `gradient` and `apply`.
    void energies(const std::string &op_name, const std::string &mesh, const int block_size, const bool affine) {
        auto            space = space_for(mesh, block_size);
        const ptrdiff_t ndofs = space->n_dofs();
        auto            op    = sfem::OpFactory::create(space, op_name.c_str(), sfem::EXECUTION_SPACE_HOST);
        op->set_option("ASSUME_AFFINE", affine);
        auto x = sfem::create_host_buffer<real_t>(ndofs), h = sfem::create_host_buffer<real_t>(ndofs);
        auto g = sfem::create_host_buffer<real_t>(ndofs), a = sfem::create_host_buffer<real_t>(ndofs);
        for (ptrdiff_t i = 0; i < ndofs; ++i) {
            x->data()[i] = std::sin(real_t(i));
            h->data()[i] = std::cos(real_t(3 * i));
        }
        constexpr int nsteps        = 3;
        const real_t  steps[nsteps] = {-0.5, 0.25, 1};
        real_t        stepped[nsteps]{}, value = 0;
        if (op->initialize() != SFEM_SUCCESS || op->gradient(x->data(), g->data()) != SFEM_SUCCESS ||
            op->apply(x->data(), h->data(), a->data()) != SFEM_SUCCESS || op->value(x->data(), &value) != SFEM_SUCCESS ||
            op->value_steps(x->data(), h->data(), nsteps, steps, stepped) != SFEM_SUCCESS) {
            fprintf(stderr, "FAILED %s energies on %s with ASSUME_AFFINE=%d\n", op_name.c_str(), mesh.c_str(), (int)affine);
            ++failures;
            return;
        }
        double xg = 0, hg = 0, ha = 0;
        for (ptrdiff_t i = 0; i < ndofs; ++i) {
            xg += double(x->data()[i]) * g->data()[i];
            hg += double(h->data()[i]) * g->data()[i];
            ha += double(h->data()[i]) * a->data()[i];
        }
        const real_t band = sfem::test::tol(1e-10, 1e-6) * (std::abs(xg) + std::abs(hg) + std::abs(ha));
        bool         ok   = band > 0 && std::abs(value - xg / 2) <= band;
        for (int s = 0; s < nsteps; ++s) {
            const real_t t = steps[s];
            ok = ok && std::abs(stepped[s] - (xg / 2 + t * hg + t * t * ha / 2)) <= band;
        }
        if (!ok) {
            fprintf(stderr, "WRONG %s energies on %s with ASSUME_AFFINE=%d\n", op_name.c_str(), mesh.c_str(), (int)affine);
            ++failures;
        }
    }

}  // namespace

int test_linear_energies_follow_the_gradient() {
    failures = 0;
    for (const bool affine : {false, true}) {
        for (const char *mesh : {"tet4", "hex8", "tri3", "quad4", "tet4:2", "hex8:2", "quad4:2"}) {
            const int dim = !strcmp(mesh, "tri3") || !strncmp(mesh, "quad4", 5) ? 2 : 3;
            energies("Laplace", mesh, 1, affine);
            energies("LinearElasticity", mesh, dim, affine);
        }
    }
    SFEM_TEST_ASSERT(failures == 0);
    return SFEM_TEST_SUCCESS;
}

int test_every_element_routes_in_both_geometry_modes() {
    failures = 0;
    for (const bool affine : {false, true}) {
        drive("Laplace", "tet4", 1, affine);
        drive("Laplace", "hex8", 1, affine);
        drive("Laplace", "tri3", 1, affine);
        drive("Laplace", "quad4", 1, affine);
        drive("LinearElasticity", "tet4", 3, affine);
        drive("LinearElasticity", "hex8", 3, affine);
        drive("LinearElasticity", "tri3", 2, affine);
        drive("LinearElasticity", "quad4", 2, affine);
        drive("LinearElasticity", "quad4:2", 2, affine);
        drive("NeoHookeanOgden", "tet4", 3, affine);
        drive("NeoHookeanOgden", "hex8", 3, affine);
    }
    fprintf(stderr, "unroutable combinations: %d\n", failures);
    SFEM_TEST_ASSERT(failures == 0);
    return SFEM_TEST_SUCCESS;
}

// `assume_affine: true` in a case is the option of the operator: on a hexahedron that is no parallelepiped the two
// geometries differ.
int test_the_case_asks_for_affine_elements() {
    auto space = space_for("hex8", 3);
    space->mesh()->points()->data()[0][space->mesh()->elements(0)->data()[6][0]] += geom_t(0.3);
    const ptrdiff_t ndofs = space->n_dofs();
    auto            x     = sfem::create_host_buffer<real_t>(ndofs);
    for (ptrdiff_t i = 0; i < ndofs; ++i) x->data()[i] = std::sin(real_t(i));

    std::shared_ptr<sfem::Buffer<real_t>> of[3];
    for (int k = 0; k < 3; ++k) {
        ryml::Tree tree = ryml::parse_in_arena(
                ryml::to_csubstr(k == 2 ? "{type: LinearElasticity, assume_affine: true}" : "{type: LinearElasticity}"));
        auto op = sfem::create_op_from_yaml(space, tree.crootref(), sfem::EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(op != nullptr);
        if (k == 1) op->set_option("ASSUME_AFFINE", true);
        of[k] = sfem::create_host_buffer<real_t>(ndofs);
        SFEM_TEST_ASSERT(op->gradient(x->data(), of[k]->data()) == SFEM_SUCCESS);
    }
    double apart[2] = {0, 0};
    for (ptrdiff_t i = 0; i < ndofs; ++i) {
        for (int k = 0; k < 2; ++k) apart[k] = std::max(apart[k], std::abs(double(of[2]->data()[i]) - of[k]->data()[i]));
    }
    printf("  the case's operator is %g from the isoparametric one, %g from the affine one\n", apart[0], apart[1]);
    SFEM_TEST_ASSERT(apart[0] > 1e-3 && apart[1] == 0);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_linear_energies_follow_the_gradient);
    SFEM_RUN_TEST(test_every_element_routes_in_both_geometry_modes);
    SFEM_RUN_TEST(test_the_case_asks_for_affine_elements);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
