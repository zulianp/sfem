#ifndef SFEM_OPERATOR_CONSISTENCY_HPP
#define SFEM_OPERATOR_CONSISTENCY_HPP

// Every output of an operator on an element, against its own residual, against an independent operator of the same form
// and, for a linear one, against the closed form of a linear field, where its execution space is.  lambda != mu, and the
// second block of a mesh is another material: the defaults (1, 1) hide swapped parameters.
//
// The outcome of each check is recorded in a table, one row per operator and element.  Any difference fails, in either
// direction: a repaired operator updates its row in the same commit, and a check that silently stops running is a
// difference as well.
//
//   <test>                      compare all rows with the table
//   <test> print                the body of a new table
//   <test> <operator> <element> one row, with the errors and the library's messages
#include "sfem_test.hpp"

#include "sfem_API.hpp"
#include "sfem_Function.hpp"
#include "sfem_LinearOperatorFactory.hpp"
#include "sfem_OpFactory.hpp"
#include "smesh_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

namespace {
    using Vec = std::vector<real_t>;

    enum Outcome : char { OK = '0', WRONG, REFUSED, ABSENT, ABORT, CRASH };

    const char *const outcome_names[] = {"ok", "WRONG", "refused", "-", "abort", "CRASH"};

    struct Problem {
        std::string op, element;
        int         block_size{0};
        bool        verbose{false};
    };

    struct OpCase {
        const char *op;
        const char *reference;   // An independent operator of the same form on the host, or null
        int         block_size;  // 0: the dimension of the mesh
        bool        affine{false};  // Its kernels assume affine elements
    };

    struct Suite {
        sfem::ExecutionSpace space;
        std::vector<OpCase>  operators;
        const char          *table;
    };

    const Suite *suite{nullptr};

    const char *const elements[] = {"TRI3",
                                    "TRI6",
                                    "QUAD4",
                                    "QUAD9",
                                    "TET4",
                                    "TET10",
                                    "HEX8",
                                    "HEX27",
                                    "SSHEX8",
                                    "SSTET4",
                                    "SSQUAD4",
                                    "MIXED",
                                    "TWOBLOCK",
                                    "SSTWOBLOCK"};

    const OpCase *find_case(const std::string &op) {
        for (auto &c : suite->operators) {
            if (op == c.op) return &c;
        }
        return nullptr;
    }

    bool starts_with(const std::string &s, const char *const prefix) { return s.rfind(prefix, 0) == 0; }

    std::shared_ptr<smesh::Mesh> create_mesh(const std::string &element) {
        using M = smesh::Mesh;
        auto c  = sfem::Communicator::self();
        if (element == "TRI3") return M::create_tri3_square(c, 4, 4, 0, 0, 1, 1);
        if (element == "TRI6") return smesh::promote_to(smesh::TRI6, M::create_tri3_square(c, 3, 3, 0, 0, 1, 1));
        if (element == "QUAD4") return M::create_quad4_square(c, 4, 4, 0, 0, 1, 1);
        if (element == "QUAD9") return smesh::promote_to(smesh::QUAD9, M::create_quad4_square(c, 3, 3, 0, 0, 1, 1));
        if (element == "TET4") return M::create_tet4_cube(c, 3, 3, 3);
        if (element == "TET10") return smesh::promote_to(smesh::TET10, M::create_tet4_cube(c, 2, 2, 2));
        if (element == "HEX8") return M::create_hex8_cube(c, 3, 3, 3);
        if (element == "HEX27") return smesh::promote_to(smesh::HEX27, M::create_hex8_cube(c, 2, 2, 2));
        if (element == "SSHEX8") return smesh::to_semistructured(2, M::create_hex8_cube(c, 2, 2, 2), true, false);
        if (element == "SSTET4") return smesh::to_semistructured(2, M::create_tet4_cube(c, 2, 2, 2), true, false);
        if (element == "SSQUAD4")
            return smesh::to_semistructured(2, M::create_quad4_square(c, 2, 2, 0, 0, 1, 1), true, false);
        if (element == "MIXED") return M::create_hex8_tet4_cube(c);
        if (element == "TWOBLOCK") return M::create_hex8_checkerboard_cube(c, 4, 4, 4);
        if (element == "SSTWOBLOCK")
            return smesh::to_semistructured(2, M::create_hex8_checkerboard_cube(c, 2, 2, 2), true, false);
        return nullptr;
    }

    using Buffer = sfem::SharedBuffer<real_t>;

    Buffer to_space(const Vec &v, const sfem::ExecutionSpace space) {
        auto b = sfem::create_host_buffer<real_t>(v.size());
        std::copy(v.begin(), v.end(), b->data());
#ifdef SFEM_ENABLE_CUDA
        if (space == sfem::EXECUTION_SPACE_DEVICE) return smesh::to_device(b);
#endif
        return b;
    }

    Vec to_vec(Buffer b) {
#ifdef SFEM_ENABLE_CUDA
        if (b->mem_space() == sfem::MEMORY_SPACE_DEVICE) b = smesh::to_host(b);
#endif
        return Vec(b->data(), b->data() + b->size());
    }

    // An operator on host vectors, wherever it runs.
    struct HostView {
        sfem::Op            &op;
        sfem::ExecutionSpace space{op.execution_space()};

        template <typename Call>
        int into(Vec &out, const Call &call) const {
            auto      o      = to_space(out, space);
            const int status = call(o->data());
            out              = to_vec(o);
            return status;
        }

        int update(const Vec &x) const { return op.update(to_space(x, space)->data()); }
        int gradient(const Vec &x, Vec &out) const {
            const auto x_ = to_space(x, space);
            return into(out, [&](real_t *const o) { return op.gradient(x_->data(), o); });
        }
        int apply(const Vec &x, const Vec &h, Vec &out) const {
            const auto x_ = to_space(x, space), h_ = to_space(h, space);
            return into(out, [&](real_t *const o) { return op.apply(x_->data(), h_->data(), o); });
        }
        int value(const Vec &x, real_t *const out) const { return op.value(to_space(x, space)->data(), out); }
    };

    struct Setup {
        std::shared_ptr<sfem::FunctionSpace> space;
        std::shared_ptr<sfem::Function>      function;
        std::shared_ptr<sfem::Op>            op;
        ptrdiff_t                            n{0};
        int                                  block_size{1};
        Vec                                  x, h;

        HostView on_host() const { return HostView{*op}; }
    };

    // Operators of the previous displacement.
    bool has_history(const std::string &op) {
        return op.find("KelvinVoigt") != std::string::npos || op.find("Prony") != std::string::npos;
    }

    struct Parameter {
        const char *name;
        real_t      first, other;  // In the first block of the mesh and in the others
    };

    std::vector<Parameter> parameters_of(const std::string &op) {
        const Parameter mu{"mu", 1, 7}, lambda{"lambda", 3, 2}, eta_s{"eta_s", 0.1, 0.3}, eta_b{"eta_b", 0.2, 0.1};
        if (op.find("ActiveStrain") != std::string::npos) return {mu, lambda};
        if (op == "Laplace") return {{"kappa", 5, 2}};
        if (op == "VectorLaplacian" || op == "SpectralElementLaplacian") return {};
        if (op.find("Mass") != std::string::npos || op == "InertiaPotential") return {{"density", 1.5, 6}};
        if (op == "ModifiedMooneyRivlin") return {{"c1", 1, 4}, {"c2", 2, 0.5}, {"kappa", 5, 2}};
        if (op == "MooneyRivlinKelvinVoigt") return {mu, lambda, eta_s, eta_b};
        if (starts_with(op, "MooneyRivlin") || op == "ContinuedMooneyRivlinProny")
            return {{"C10", 1, 4}, {"C01", 2, 0.5}, {"K", 7, 3}};
        if (op.find("KelvinVoigt") != std::string::npos) return {mu, lambda, eta_s, eta_b};
        return {mu, lambda};
    }

    // Null when the operator does not take the element.
    std::shared_ptr<sfem::Op> create_operator(const std::string                          &name,
                                              const std::shared_ptr<sfem::FunctionSpace> &space,
                                              const sfem::ExecutionSpace                  es,
                                              const std::vector<std::string>             &block_names = {}) {
        auto op = sfem::OpFactory::create(space, name, es);
        if (!op) return nullptr;
        if (has_history(name)) {
            op->set_field("previous", to_space(Vec(space->n_dofs()), es), 0);
        }
        const auto set_parameters = [&]() {
            bool first = true;
            for (auto &block : space->mesh()->blocks()) {
                if (!block_names.empty() && block_names[0] != block->name()) continue;
                for (auto &v : parameters_of(name)) op->set_value_in_block(block->name(), v.name, first ? v.first : v.other);
                first = false;
            }
        };
        // The inertia assembles its lumped mass in initialize; the other operators have no blocks before it.
        const bool inertia = name == "InertiaPotential";
        if (inertia) set_parameters();
        if (op->initialize(block_names) != SFEM_SUCCESS) return nullptr;
        if (!inertia) set_parameters();
        return op;
    }

    std::shared_ptr<sfem::FunctionSpace> create_space(const Problem &p) {
        auto mesh = create_mesh(p.element);
        const auto c    = find_case(p.op);
        if (!c || !c->affine) {
            const bool   small = p.element != "HEX8" && p.element != "TET4" && p.element != "TRI3" && p.element != "QUAD4";
            const real_t size  = small ? 0.004 : 0.02;
            // The hexahedra of the mixed mesh end at a plane of constant z, which has to stay one for the tetrahedra.
            const int n_moved = p.element == "MIXED" ? 2 : mesh->spatial_dimension();
            for (int d = 0; d < n_moved; ++d) {
                auto points = mesh->points()->data()[d];
                for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
                    if (points[i] != 0 && points[i] != 1) points[i] += geom_t(size * std::sin(real_t(7 * i + 3 * d + 1)));
                }
            }
        }
        return sfem::FunctionSpace::create(mesh, p.block_size ? p.block_size : mesh->spatial_dimension());
    }

    bool create_setup(const Problem &p, Setup &s) {
        s.space      = create_space(p);
        s.block_size = s.space->block_size();
        s.function   = sfem::Function::create(s.space);
        s.op         = create_operator(p.op, s.space, suite->space);
        if (!s.op) return false;
        s.function->add_operator(s.op);
        s.n = s.space->n_dofs();
        s.x.resize(s.n);
        s.h.resize(s.n);
        for (ptrdiff_t i = 0; i < s.n; ++i) {
            s.x[i] = 0.001 * std::sin(real_t(1.7 * i));
            s.h[i] = std::cos(real_t(3 * i + 1));
        }
        s.on_host().update(s.x);
        return true;
    }

    real_t dot(const Vec &a, const Vec &b) {
        real_t sum = 0;
        for (size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
        return sum;
    }

    real_t max_abs(const Vec &a) {
        real_t m = 0;
        for (auto v : a) m = std::max(m, std::abs(v));
        return m;
    }

    real_t relative_error(const Vec &actual, const Vec &expected) {
        real_t e = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
            const real_t d = std::abs(actual[i] - expected[i]);
            if (!(d <= e)) e = d;  // also a NaN
        }
        const real_t m = max_abs(expected);
        return m > 0 ? e / m : e;
    }

    Vec moved(const Setup &s, const real_t t) {
        Vec y = s.x;
        for (ptrdiff_t i = 0; i < s.n; ++i) y[i] += t * s.h[i];
        return y;
    }

    Outcome judge(const Problem &p, const char *const what, const real_t error, const real_t tolerance) {
        if (p.verbose) std::printf("%-15s error %.2e (tolerance %.0e)\n", what, double(error), double(tolerance));
        return error <= tolerance ? OK : WRONG;
    }

    // The active-strain products average the tangent over the element.
    bool averages_tangent(const std::string &op) { return op.find("ActiveStrain") != std::string::npos; }

    real_t tangent_tolerance(const Problem &p) { return averages_tangent(p.op) ? 1e-2 : sfem::test::tol(1e-5, 1e-3); }

    // Of two kernels for the same integrals; the coordinates and the cached geometry are in single precision.
    real_t tangent_agreement(const Problem &p) { return averages_tangent(p.op) ? 1e-2 : 1e-5; }

    constexpr real_t fd_step = sfem::by_precision<real_t>(1e-5, 3e-4);

#define REFUSED_UNLESS(status) \
    if ((status) != SFEM_SUCCESS) return REFUSED

    // First in every row: an operator that cannot be created or initialised has no other outcome.
    Outcome check_create(const Problem &p) {
        Setup s;
        return create_setup(p, s) ? OK : REFUSED;
    }

    Outcome check_apply(const Problem &p) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        Vec        gp(s.n), gm(s.n), a(s.n);
        const auto xp = moved(s, fd_step), xm = moved(s, -fd_step);
        REFUSED_UNLESS(s.on_host().gradient(xp, gp));
        REFUSED_UNLESS(s.on_host().gradient(xm, gm));
        s.on_host().update(s.x);
        REFUSED_UNLESS(s.on_host().apply(s.x, s.h, a));
        for (ptrdiff_t i = 0; i < s.n; ++i) gp[i] = (gp[i] - gm[i]) / (2 * fd_step);
        return judge(p, "apply", relative_error(a, gp), tangent_tolerance(p));
    }

    // Against an operator of the same form on the host: another one, or the host's own of a device operator.
    enum ReferenceOutput { REFERENCE_APPLY, REFERENCE_GRADIENT };

    template <ReferenceOutput output>
    Outcome check_reference(const Problem &p) {
        const auto c = find_case(p.op);
        if (!c || !c->reference) return ABSENT;
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        auto reference = create_operator(c->reference, s.space, sfem::EXECUTION_SPACE_HOST);
        if (!reference) return ABSENT;
        reference->update(s.x.data());
        Vec a(s.n), b(s.n);
        if (output == REFERENCE_APPLY) {
            REFUSED_UNLESS(s.on_host().apply(s.x, s.h, a));
            if (reference->apply(s.x.data(), s.h.data(), b.data()) != SFEM_SUCCESS) return ABSENT;
            return judge(p, "reference", relative_error(a, b), tangent_agreement(p));
        }
        REFUSED_UNLESS(s.on_host().gradient(s.x, a));
        if (reference->gradient(s.x.data(), b.data()) != SFEM_SUCCESS) return ABSENT;
        return judge(p, "reference_gradient", relative_error(a, b), std::max(real_t(1e-5), sfem::test::tol(0, 6e-5)));
    }

    // The work of the stress of a linear field on another one, over the unit cube: the closed form of every element, on
    // any interior nodes.  A wrong constant shows here; the other checks compare the operator with itself.
    Outcome check_linear_field(const Problem &p) {
        const bool scalar = p.op == "Laplace";
        if (!scalar && p.op != "LinearElasticity") return ABSENT;
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        const real_t parameters[2] = {1.5, 4};  // The same in all blocks
        if (scalar)
            s.op->set_value_in_block("", "kappa", parameters[0]);
        else {
            s.op->set_value_in_block("", "mu", parameters[0]);
            s.op->set_value_in_block("", "lambda", parameters[1]);
        }
        const int  dim = s.space->mesh()->spatial_dimension(), size = s.block_size;
        const auto slope  = [](const int i, const int d) { return real_t(0.1) * (1 + 3 * i + d); };
        const auto slope_ = [](const int i, const int d) { return real_t(0.2) * (2 + i + 2 * d * d); };
        const auto points = s.space->mesh()->points()->data();
        for (ptrdiff_t i = 0; i < s.n; ++i) {
            s.x[i] = s.h[i] = 0;
            for (int d = 0; d < dim; ++d) {
                s.x[i] += slope(int(i % size), d) * points[d][i / size];
                s.h[i] += slope_(int(i % size), d) * points[d][i / size];
            }
        }
        real_t work = 0, trace = 0, trace_ = 0;
        for (int i = 0; i < size; ++i) {
            for (int d = 0; d < dim; ++d) {
                const real_t strain = scalar ? slope(i, d) : (slope(i, d) + slope(d, i));
                work += parameters[0] * strain * slope_(i, d);
            }
            trace += slope(i, i);
            trace_ += slope_(i, i);
        }
        if (!scalar) work += parameters[1] * trace * trace_;
        Vec g(s.n), a(s.n);
        s.on_host().update(s.x);
        REFUSED_UNLESS(s.on_host().gradient(s.x, g));
        REFUSED_UNLESS(s.on_host().apply(s.x, s.x, a));
        const real_t error = std::max(std::abs(dot(g, s.h) - work), std::abs(dot(a, s.h) - work)) / work;
        return judge(p, "linear_field", error, sfem::test::tol(1e-6, 2e-5));
    }

    Outcome check_adds(const Problem &p) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        Vec a(s.n);
        REFUSED_UNLESS(s.on_host().apply(s.x, s.h, a));
        // As large as the product: a larger one would take digits from it.
        const real_t there = max_abs(a) > 0 ? max_abs(a) : 1;
        Vec          b(s.n, there);
        REFUSED_UNLESS(s.on_host().apply(s.x, s.h, b));
        for (auto &v : b) v -= there;
        return judge(p, "adds", relative_error(b, a), sfem::test::tol(1e-10, 2e-6));
    }

    Outcome check_symmetry(const Problem &p) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        if (!s.op->tangent_is_symmetric()) return ABSENT;
        Vec a(s.n), b(s.n), y(s.n);
        for (ptrdiff_t i = 0; i < s.n; ++i) y[i] = std::sin(real_t(5 * i + 2));
        REFUSED_UNLESS(s.on_host().apply(s.x, s.h, a));
        REFUSED_UNLESS(s.on_host().apply(s.x, y, b));
        real_t scale = 0;
        for (auto v : a) scale += std::abs(v);
        return judge(p, "symmetry", scale > 0 ? std::abs(dot(y, a) - dot(s.h, b)) / scale : 1, sfem::test::tol(1e-8, 3e-7));
    }

    Outcome check_value(const Problem &p) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        if (!s.op->energy_or_potential_based()) return ABSENT;
        real_t     vp = 0, vm = 0;
        Vec        g(s.n);
        const auto xp = moved(s, fd_step), xm = moved(s, -fd_step);
        REFUSED_UNLESS(s.on_host().gradient(s.x, g));
        REFUSED_UNLESS(s.on_host().value(xp, &vp));
        REFUSED_UNLESS(s.on_host().value(xm, &vm));
        real_t scale = 0;
        for (auto v : g) scale += std::abs(v);
        return judge(p, "value", scale > 0 ? std::abs((vp - vm) / (2 * fd_step) - dot(g, s.h)) / scale : 1, sfem::test::tol(1e-5, 5e-3));
    }

    Outcome check_value_steps(const Problem &p) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        if (!s.op->energy_or_potential_based()) return ABSENT;
        const real_t steps[3] = {-0.0002, 0, 0.0003};
        real_t       out[3]   = {0, 0, 0};
        Vec          expected(3), actual(3);
        const auto   x = to_space(s.x, suite->space), h = to_space(s.h, suite->space);
        REFUSED_UNLESS(s.op->value_steps(x->data(), h->data(), 3, steps, out));
        for (int k = 0; k < 3; ++k) {
            const auto y = moved(s, steps[k]);
            REFUSED_UNLESS(s.on_host().value(y, &expected[k]));
            actual[k] = out[k];
        }
        return judge(p, "steps", relative_error(actual, expected), sfem::test::tol(1e-8, 5e-4));
    }

    // The entries A(i, i + offset) inside the diagonal blocks, from products with unit vectors.
    bool block_entries(Setup &s, const int offset, Vec &out) {
        out.assign(s.n, 0);
        for (ptrdiff_t j = offset; j < s.n; ++j) {
            Vec e(s.n), a(s.n);
            e[j] = 1;
            if (s.on_host().apply(s.x, e, a) != SFEM_SUCCESS) return false;
            if ((j - offset) / s.block_size == j / s.block_size) out[j - offset] = a[j - offset];
        }
        return true;
    }

    Outcome check_diag(const Problem &p) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        Vec        d(s.n), expected;
        const auto x = to_space(s.x, suite->space);
        REFUSED_UNLESS(s.on_host().into(d, [&](real_t *const o) { return s.op->hessian_diag(x->data(), o); }));
        if (!block_entries(s, 0, expected)) return REFUSED;
        return judge(p, "diag", relative_error(d, expected), tangent_agreement(p));
    }

    Outcome check_block_diag(const Problem &p) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        if (s.block_size != 3 || !s.op->hessian_block_diag_sym_supported()) return ABSENT;
        Vec        d(s.n * 2), expected(s.n * 2), d0, d1, d2;
        const auto x = to_space(s.x, suite->space);
        REFUSED_UNLESS(s.on_host().into(d, [&](real_t *const o) { return s.op->hessian_block_diag_sym(x->data(), o); }));
        if (!block_entries(s, 0, d0) || !block_entries(s, 1, d1) || !block_entries(s, 2, d2)) return REFUSED;
        for (ptrdiff_t i = 0; i < s.n / 3; ++i) {
            const real_t block[6] = {d0[3 * i], d1[3 * i], d2[3 * i], d0[3 * i + 1], d1[3 * i + 1], d0[3 * i + 2]};
            std::copy(block, block + 6, &expected[6 * i]);
        }
        return judge(p, "block_diag", relative_error(d, expected), tangent_agreement(p));
    }

    Outcome check_inexact(const Problem &p) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        if (!s.op->inexact_supported()) return ABSENT;
        Vec        a(s.n), y(s.n);
        const auto x = to_space(s.x, suite->space), h = to_space(s.h, suite->space);
        REFUSED_UNLESS(s.op->inexact_update(x->data()));
        REFUSED_UNLESS(s.on_host().into(y, [&](real_t *const o) { return s.op->inexact_apply(h->data(), o); }));
        REFUSED_UNLESS(s.on_host().apply(s.x, s.h, a));
        return judge(p, "inexact", relative_error(y, a), 2e-4);
    }

    // The same operator, on the same numbering, with and without the packed layout of the mesh.
    enum PackedOutput { PACKED_APPLY, PACKED_GRADIENT, PACKED_VALUE };

    template <PackedOutput output>
    Outcome check_packed(const Problem &p) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        if (output == PACKED_VALUE && !s.op->energy_or_potential_based()) return ABSENT;
        if (suite->space != sfem::EXECUTION_SPACE_HOST) return ABSENT;
        auto space = sfem::FunctionSpace::create(s.space->mesh(), s.block_size);
        if (space->initialize_packed_mesh() != SFEM_SUCCESS) return ABSENT;
        const std::shared_ptr<sfem::FunctionSpace> spaces[2] = {sfem::FunctionSpace::create(space->mesh(), s.block_size), space};
        Vec                                        out[2];
        for (int k = 0; k < 2; ++k) {
            const auto op = create_operator(p.op, spaces[k], suite->space);
            if (!op) return REFUSED;
            const HostView view{*op};
            out[k].resize(output == PACKED_VALUE ? 1 : s.n);
            view.update(s.x);
            if (output == PACKED_APPLY) REFUSED_UNLESS(view.apply(s.x, s.h, out[k]));
            if (output == PACKED_GRADIENT) REFUSED_UNLESS(view.gradient(s.x, out[k]));
            if (output == PACKED_VALUE) REFUSED_UNLESS(view.value(s.x, out[k].data()));
        }
        const char *const names[] = {"packed_apply", "packed_gradient", "packed_value"};
        // The packed TET4 forms its Jacobian in the kernel, where the compiler may round the last digit of geom_t otherwise
        // than in the stored one.
        const bool own_jacobian = p.element == "TET4" || p.element == "MIXED";
        return judge(p, names[output], relative_error(out[1], out[0]), sfem::test::tol(own_jacobian ? 1e-7 : 1e-12, 1e-6));
    }

    // The operator of a coarser level against one created there; `one_block`: an operator on the first of two blocks.
    template <int to_level, bool one_block>
    Outcome check_derefine(const Problem &p) {
        if (!starts_with(p.element, "SS") || (one_block && p.element != "SSTWOBLOCK")) return ABSENT;
        const auto c      = sfem::Communicator::self();
        auto       coarse = p.element == "SSTET4"       ? smesh::Mesh::create_tet4_cube(c, 2, 2, 2)
                            : p.element == "SSTWOBLOCK" ? smesh::Mesh::create_hex8_checkerboard_cube(c, 2, 2, 2)
                                                        : smesh::Mesh::create_hex8_cube(c, 2, 2, 2);
        auto       mesh   = smesh::to_semistructured(4, coarse, true, false);
        const int  size   = p.block_size ? p.block_size : mesh->spatial_dimension();
        auto       fine   = sfem::FunctionSpace::create(mesh, size);
        auto       space  = fine->derefine(to_level);
        const auto blocks = one_block ? std::vector<std::string>{mesh->block(0)->name()} : std::vector<std::string>{};
        const auto op     = create_operator(p.op, fine, suite->space, blocks);
        if (!op || !space) return REFUSED;
        const auto level = op->derefine(space);
        if (!level) return REFUSED;
        if (has_history(p.op)) level->set_field("previous", to_space(Vec(space->n_dofs()), suite->space), 0);
        const auto reference = create_operator(p.op, space, suite->space, blocks);
        if (!reference) return ABSENT;
        const ptrdiff_t n = space->n_dofs();
        Vec             x(n), h(n), a(n), b(n);
        for (ptrdiff_t i = 0; i < n; ++i) {
            x[i] = 0.001 * std::sin(real_t(1.7 * i));
            h[i] = std::cos(real_t(3 * i + 1));
        }
        const HostView views[2] = {HostView{*level}, HostView{*reference}};
        views[0].update(x);
        views[1].update(x);
        REFUSED_UNLESS(views[0].apply(x, h, a));
        if (views[1].apply(x, h, b) != SFEM_SUCCESS) return ABSENT;
        const char *const name = one_block ? "derefine_block" : to_level == 1 ? "derefine_to_1" : "derefine_to_2";
        return judge(p, name, relative_error(a, b), averages_tangent(p.op) ? 1e-2 : 1e-5);
    }

    // `scalar`: the format holds one value per entry of a scalar problem; otherwise a block per node.
    template <bool scalar>
    Outcome check_format(const Problem &p, const char *const format) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        if (scalar != (s.block_size == 1)) return ABSENT;
        const auto x = to_space(s.x, suite->space), h = to_space(s.h, suite->space);
        auto       A = sfem::create_linear_operator(format, s.function, x, suite->space);
        if (!A) return REFUSED;
        Vec a(s.n), y(s.n);
        REFUSED_UNLESS(s.on_host().apply(s.x, s.h, a));
        REFUSED_UNLESS(s.on_host().into(y, [&](real_t *const o) { return A->apply(h->data(), o); }));
        return judge(p, format, relative_error(y, a), tangent_agreement(p));
    }

    struct Check {
        const char *name;
        Outcome (*run)(const Problem &);
    };

    const Check checks[] = {{"create", check_create},
                            {"apply", check_apply},
                            {"reference", check_reference<REFERENCE_APPLY>},
                            {"reference_gradient", check_reference<REFERENCE_GRADIENT>},
                            {"linear_field", check_linear_field},
                            {"adds", check_adds},
                            {"symmetry", check_symmetry},
                            {"value", check_value},
                            {"steps", check_value_steps},
                            {"diag", check_diag},
                            {"block_diag", check_block_diag},
                            {"inexact", check_inexact},
                            {"packed_apply", check_packed<PACKED_APPLY>},
                            {"packed_gradient", check_packed<PACKED_GRADIENT>},
                            {"packed_value", check_packed<PACKED_VALUE>},
                            {"derefine_to_2", check_derefine<2, false>},
                            {"derefine_to_1", check_derefine<1, false>},
                            {"derefine_block", check_derefine<1, true>},
                            {"CRS", [](const Problem &p) { return check_format<true>(p, "CRS"); }},
                            {"SELL", [](const Problem &p) { return check_format<true>(p, "SELL"); }},
                            {"CRS_SYM", [](const Problem &p) { return check_format<true>(p, "CRS_SYM"); }},
                            {"COO_SYM", [](const Problem &p) { return check_format<true>(p, "COO_SYM"); }},
                            {"SPLITCRS", [](const Problem &p) { return check_format<true>(p, "SPLITCRS"); }},
                            {"BSR", [](const Problem &p) { return check_format<false>(p, "BSR"); }}};

    constexpr int n_checks = sizeof(checks) / sizeof(checks[0]);

    constexpr unsigned check_time_limit = 120;  // Seconds; a check that hangs counts as a crash

    // One process runs the checks of a row and reports each through a pipe; when a check takes it down the next process
    // goes on after it.  The library is initialised in the child only: threads and MPI do not survive a fork.
    struct Row {
        Problem     problem;
        std::string outcomes;
        pid_t       pid{-1};
        int         pipe_end{-1};
    };

    void start(Row &row, char *program) {
        int ends[2];
        if (pipe(ends)) std::exit(EXIT_FAILURE);
        std::fflush(nullptr);
        row.pid = fork();
        if (row.pid < 0) std::exit(EXIT_FAILURE);
        if (row.pid > 0) {
            close(ends[1]);
            row.pipe_end = ends[0];
            return;
        }
        close(ends[0]);
        if (!row.problem.verbose) {
            if (!std::freopen("/dev/null", "w", stderr) || !std::freopen("/dev/null", "w", stdout)) _exit(EXIT_FAILURE);
        }
        int    argc    = 1;
        char  *args[2] = {program, nullptr};
        char **argv    = args;
        auto   context = sfem::initialize(argc, argv);
        for (int i = int(row.outcomes.size()); i < n_checks; ++i) {
            alarm(check_time_limit);
            const char outcome = checks[i].run(row.problem);
            std::fflush(nullptr);
            if (write(ends[1], &outcome, 1) != 1) _exit(EXIT_FAILURE);
            if (i == 0 && outcome != OK) break;
        }
        _exit(EXIT_SUCCESS);
    }

    // Whether the process ended in a memory error, or hung, and not with a message.
    bool crashed(const int status) {
        if (!WIFSIGNALED(status)) return false;
        const int signal = WTERMSIG(status);
        return signal == SIGSEGV || signal == SIGBUS || signal == SIGILL || signal == SIGFPE || signal == SIGTRAP ||
               signal == SIGALRM;
    }

    // The outcomes of a process that has ended.  Returns whether the row is complete.
    bool collect(Row &row, const int status) {
        char outcome;
        while (read(row.pipe_end, &outcome, 1) == 1) row.outcomes += outcome;
        close(row.pipe_end);
        const bool stopped = !row.outcomes.empty() && row.outcomes[0] != OK;
        if (!stopped && int(row.outcomes.size()) < n_checks) row.outcomes += char(crashed(status) ? CRASH : ABORT);
        if (row.outcomes[0] != OK) row.outcomes.resize(n_checks, ABSENT);
        return int(row.outcomes.size()) == n_checks;
    }

    std::string describe(const Row &row) {
        std::ostringstream os;
        os << row.problem.op << ' ' << row.problem.element;
        for (int i = row.outcomes[0] == OK ? 1 : 0; i < n_checks; ++i) {
            if (row.outcomes[i] != ABSENT) os << ' ' << checks[i].name << '=' << outcome_names[row.outcomes[i] - '0'];
        }
        return os.str();
    }

    // The table is of a build without assertions. With them, what is refused or left out may stop at one.
#ifdef NDEBUG
    constexpr bool with_assertions = false;
#else
    constexpr bool with_assertions = true;
#endif
    // And of one without cuSPARSE, where the device refuses the format CRS. With it, all but a wrong matrix will do.
#ifdef SFEM_ENABLE_CUSPARSE
    constexpr bool with_cusparse = true;
#else
    constexpr bool with_cusparse = false;
#endif

    // Word by word; "WRONG|CRASH" in the table stands for a check that reads out of bounds and may do either.
    bool matches(const std::string &recorded, const std::string &now) {
        std::istringstream a(recorded), b(now);
        std::string        x, y;
        while (true) {
            const bool has_x = bool(a >> x);
            const auto name  = has_x ? x.substr(0, x.find('=') + 1) : std::string();
            bool       has_y = bool(b >> y);
            while (with_assertions && has_y && y.size() > 6 && y.compare(y.size() - 6, 6, "=abort") == 0 &&
                   (!has_x || y != name + "abort")) {
                has_y = bool(b >> y);
            }
            if (!has_x || !has_y) return has_x == has_y;
            if (x == y || (with_assertions && x == name + "refused" && y == name + "abort")) continue;
            if (with_cusparse && x == "CRS=refused" && (y == "CRS=ok" || y == "CRS=abort")) continue;
            if (x != name + "WRONG|CRASH" || (y != name + "WRONG" && y != name + "CRASH")) return false;
        }
    }

    void run(std::vector<Row> &rows, char *program) {
        const long n_cores   = sysconf(_SC_NPROCESSORS_ONLN);
        const int  n_running = int(std::max(1L, std::min(16L, n_cores / 2)));
        setenv("OMP_NUM_THREADS", "2", 1);
        setenv("SMESH_ELEMENTS_PER_PACK", "20", 1);  // Several packs, the last one short
        std::map<pid_t, Row *> running;
        auto                   next = rows.begin();
        while (next != rows.end() || !running.empty()) {
            while (next != rows.end() && int(running.size()) < n_running) {
                start(*next, program);
                running[next->pid] = &*next;
                ++next;
            }
            int        status = 0;
            const auto done   = running.find(waitpid(-1, &status, 0));
            if (done == running.end()) continue;
            Row *const row = done->second;
            running.erase(done);
            if (!collect(*row, status)) {
                start(*row, program);
                running[row->pid] = row;
            }
        }
    }

    int operator_consistency(int argc, char *argv[], const Suite &the_suite) {
        suite = &the_suite;
        std::vector<Row> rows;
        if (argc == 3) {
            const auto c = find_case(argv[1]);
            rows.push_back({{argv[1], argv[2], c ? c->block_size : 0, true}, "", -1, -1});
        } else {
            for (auto &c : suite->operators) {
                for (auto e : elements) rows.push_back({{c.op, e, c.block_size, false}, "", -1, -1});
            }
        }
        run(rows, argv[0]);

        if (argc > 1) {
            for (auto &row : rows) std::printf("%s\n", describe(row).c_str());
            return EXIT_SUCCESS;
        }

        std::map<std::string, std::string> recorded;
        std::istringstream                 table(suite->table);
        for (std::string line; std::getline(table, line);) {
            if (line.empty()) continue;
            const auto key                = line.find(' ', line.find(' ') + 1);
            recorded[line.substr(0, key)] = line;
        }

        int n_different = 0, n_wrong = 0, n_abort = 0, n_crash = 0, n_ok = 0;
        for (auto &row : rows) {
            const auto key  = row.problem.op + " " + row.problem.element;
            const auto line = describe(row);
            if (!matches(recorded[key], line)) {
                ++n_different;
                std::printf("recorded: %s\nnow:      %s\n", recorded[key].c_str(), line.c_str());
            }
            recorded.erase(key);
            n_ok += int(std::count(row.outcomes.begin(), row.outcomes.end(), OK));
            n_wrong += int(std::count(row.outcomes.begin(), row.outcomes.end(), WRONG));
            n_abort += int(std::count(row.outcomes.begin(), row.outcomes.end(), ABORT));
            n_crash += int(std::count(row.outcomes.begin(), row.outcomes.end(), CRASH));
        }
        for (auto &r : recorded) {
            ++n_different;
            std::printf("recorded, no longer run: %s\n", r.second.c_str());
        }
        std::printf("%zu rows, %d checks pass; known failures: %d wrong, %d crash, %d abort; %d rows differ from the table\n",
                    rows.size(),
                    n_ok,
                    n_wrong,
                    n_crash,
                    n_abort,
                    n_different);
        return n_different ? EXIT_FAILURE : EXIT_SUCCESS;
    }
}  // namespace

#endif  // SFEM_OPERATOR_CONSISTENCY_HPP
