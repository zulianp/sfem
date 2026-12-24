// Every output of every host operator on every element, against its own residual and against an independent operator of the
// same form.  lambda != mu, and the second block of a mesh is another material: the defaults (1, 1) hide swapped parameters.
//
// The outcome of each check is recorded in sfem_OperatorConsistencyTable.hpp.  Any difference fails, in either direction:
// a repaired operator updates its row in the same commit, and a check that silently stops running is a difference as well.
//
//   sfem_OperatorConsistencyTest                      compare all rows with the table
//   sfem_OperatorConsistencyTest print                the body of a new table
//   sfem_OperatorConsistencyTest <operator> <element> one row, with the errors and the library's messages
#include "sfem_OperatorConsistencyTable.hpp"
#include "sfem_test.hpp"

#include "sfem_API.hpp"
#include "sfem_Function.hpp"
#include "sfem_LinearOperatorFactory.hpp"
#include "sfem_OpFactory.hpp"
#include "smesh_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

namespace {
    using Vec = std::vector<real_t>;

    enum Outcome : char { OK = '0', WRONG, REFUSED, ABSENT, ABORT };

    const char *const outcome_names[] = {"ok", "WRONG", "refused", "-", "abort"};

    struct Problem {
        std::string op, element;
        int         block_size{0};
        bool        verbose{false};
    };

    struct OpCase {
        const char *op;
        const char *reference;   // An independent operator of the same form, or null
        int         block_size;  // 0: the dimension of the mesh
    };

    const OpCase op_cases[] = {{"Laplacian", "GeneratedLaplace", 1},
                               {"PackedLaplacian", "GeneratedLaplace", 1},
                               {"SpectralElementLaplacian", nullptr, 1},
                               {"em:Laplacian", "GeneratedLaplace", 1},
                               {"VectorLaplacian", nullptr, 0},
                               {"Mass", nullptr, 1},
                               {"LumpedMass", nullptr, 0},
                               {"InertiaPotential", nullptr, 0},
                               {"LinearElasticity", "GeneratedLinearElasticity", 0},
                               {"LinearElasticityHyTeG", nullptr, 0},
                               {"em:LinearElasticity", "GeneratedLinearElasticity", 0},
                               {"NeoHookeanOgden", "GeneratedNeoHookeanOgden", 0},
                               {"NeoHookeanOgdenPacked", "GeneratedNeoHookeanOgden", 0},
                               {"NeoHookeanOgdenActiveStrainPacked", "GeneratedNeoHookeanOgden", 0},
                               {"MooneyRivlinActiveStrainPacked", nullptr, 0},
                               {"Hyperelasticity", "GeneratedNeoHookeanOgden", 0},
                               {"GeneratedLaplace", "Laplacian", 1},
                               {"GeneratedVectorMass", nullptr, 0},
                               {"GeneratedLinearElasticity", "LinearElasticity", 0},
                               {"GeneratedLinearKelvinVoigt", nullptr, 0},
                               {"GeneratedNeoHookeanOgden", nullptr, 0},
                               {"GeneratedStableNeoHookean", nullptr, 0},
                               {"GeneratedSaintVenantKirchhoff", nullptr, 0},
                               {"GeneratedModifiedMooneyRivlin", nullptr, 0},
                               {"GeneratedMooneyRivlinProny", nullptr, 0},
                               {"GeneratedContinuedMooneyRivlinProny", nullptr, 0},
                               {"GeneratedNeoHookeanKelvinVoigt", nullptr, 0},
                               {"GeneratedMooneyRivlinKelvinVoigt", nullptr, 0}};

    const char *const elements[] =
            {"TRI3", "TRI6", "QUAD4", "QUAD9", "TET4", "TET10", "HEX8", "HEX27", "SSHEX8", "SSTET4", "MIXED", "TWOBLOCK"};

    const OpCase *find_case(const std::string &op) {
        for (auto &c : op_cases) {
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
        if (element == "MIXED") return M::create_hex8_tet4_cube(c);
        if (element == "TWOBLOCK") return M::create_hex8_checkerboard_cube(c, 4, 4, 4);
        return nullptr;
    }

    struct Setup {
        std::shared_ptr<sfem::FunctionSpace> space;
        std::shared_ptr<sfem::Function>      function;
        std::shared_ptr<sfem::Op>            op;
        ptrdiff_t                            n{0};
        int                                  block_size{1};
        sfem::SharedBuffer<real_t>           x;
        Vec                                  h;
    };

    // Null when the operator does not take the element.
    std::shared_ptr<sfem::Op> create_operator(const std::string &name, const std::shared_ptr<sfem::FunctionSpace> &space) {
        auto op = sfem::OpFactory::create(space, name, sfem::EXECUTION_SPACE_HOST);
        if (!op) return nullptr;
        if (name.find("KelvinVoigt") != std::string::npos || name.find("Prony") != std::string::npos) {
            op->set_field("previous", sfem::create_host_buffer<real_t>(space->n_dofs()), 0);
        }
        if (op->initialize() != SFEM_SUCCESS) return nullptr;
        int b = 0;
        for (auto &block : space->mesh()->blocks()) {
            op->set_value_in_block(block->name(), "mu", b ? 7 : 1);
            op->set_value_in_block(block->name(), "lambda", b ? 2 : 3);
            op->set_value_in_block(block->name(), "lmbda", b ? 2 : 3);
            ++b;
        }
        return op;
    }

    bool create_setup(const Problem &p, Setup &s) {
        auto mesh = create_mesh(p.element);
        // The generated kernels hold on any geometry; most of the hand-written ones assume affine elements.
        if (starts_with(p.op, "Generated")) {
            const bool   small = p.element != "HEX8" && p.element != "TET4" && p.element != "TRI3" && p.element != "QUAD4";
            const real_t size  = small ? 0.004 : 0.02;
            for (int d = 0; d < mesh->spatial_dimension(); ++d) {
                auto points = mesh->points()->data()[d];
                for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
                    points[i] += geom_t(size * std::sin(real_t(7 * i + 3 * d + 1)));
                }
            }
        }
        s.block_size = p.block_size ? p.block_size : mesh->spatial_dimension();
        s.space      = sfem::FunctionSpace::create(mesh, s.block_size);
        s.function   = sfem::Function::create(s.space);
        s.op         = create_operator(p.op, s.space);
        if (!s.op) return false;
        s.function->add_operator(s.op);
        s.n = s.space->n_dofs();
        s.x = sfem::create_host_buffer<real_t>(s.n);
        s.h.resize(s.n);
        for (ptrdiff_t i = 0; i < s.n; ++i) {
            s.x->data()[i] = 0.001 * std::sin(real_t(1.7 * i));
            s.h[i]         = std::cos(real_t(3 * i + 1));
        }
        s.op->update(s.x->data());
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
        Vec y(s.x->data(), s.x->data() + s.n);
        for (ptrdiff_t i = 0; i < s.n; ++i) y[i] += t * s.h[i];
        return y;
    }

    Outcome judge(const Problem &p, const char *const what, const real_t error, const real_t tolerance) {
        if (p.verbose) std::printf("%-15s error %.2e (tolerance %.0e)\n", what, double(error), double(tolerance));
        return error <= tolerance ? OK : WRONG;
    }

    // The hand-written hyperelastic products average the tangent over the element.
    real_t tangent_tolerance(const Problem &p) {
        const bool averaged = p.op == "NeoHookeanOgden" || p.op == "NeoHookeanOgdenPacked" || p.op == "Hyperelasticity" ||
                              p.op == "NeoHookeanOgdenActiveStrainPacked" || p.op == "MooneyRivlinActiveStrainPacked";
        return averaged ? 1e-2 : 1e-5;
    }

    constexpr real_t fd_step = 1e-5;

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
        REFUSED_UNLESS(s.op->gradient(xp.data(), gp.data()));
        REFUSED_UNLESS(s.op->gradient(xm.data(), gm.data()));
        s.op->update(s.x->data());
        REFUSED_UNLESS(s.op->apply(s.x->data(), s.h.data(), a.data()));
        for (ptrdiff_t i = 0; i < s.n; ++i) gp[i] = (gp[i] - gm[i]) / (2 * fd_step);
        return judge(p, "apply", relative_error(a, gp), tangent_tolerance(p));
    }

    Outcome check_reference(const Problem &p) {
        const auto c = find_case(p.op);
        if (!c || !c->reference) return ABSENT;
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        // On the same mesh: a generated kernel is compared where the hand-written one is exact.
        Problem r = p;
        if (starts_with(p.op, "Generated")) {
            r.op = c->reference;
            if (!create_setup(r, s)) return ABSENT;
        }
        auto reference = create_operator(starts_with(p.op, "Generated") ? p.op : c->reference, s.space);
        if (!reference) return ABSENT;
        reference->update(s.x->data());
        Vec a(s.n), b(s.n);
        REFUSED_UNLESS(s.op->apply(s.x->data(), s.h.data(), a.data()));
        REFUSED_UNLESS(reference->apply(s.x->data(), s.h.data(), b.data()));
        return judge(p, "reference", relative_error(a, b), tangent_tolerance(r));
    }

    Outcome check_adds(const Problem &p) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        Vec a(s.n), b(s.n, 1);
        REFUSED_UNLESS(s.op->apply(s.x->data(), s.h.data(), a.data()));
        REFUSED_UNLESS(s.op->apply(s.x->data(), s.h.data(), b.data()));
        for (auto &v : b) v -= 1;
        return judge(p, "adds", relative_error(b, a), 1e-10);
    }

    Outcome check_symmetry(const Problem &p) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        if (!s.op->tangent_is_symmetric()) return ABSENT;
        Vec a(s.n), b(s.n), y(s.n);
        for (ptrdiff_t i = 0; i < s.n; ++i) y[i] = std::sin(real_t(5 * i + 2));
        REFUSED_UNLESS(s.op->apply(s.x->data(), s.h.data(), a.data()));
        REFUSED_UNLESS(s.op->apply(s.x->data(), y.data(), b.data()));
        real_t scale = 0;
        for (auto v : a) scale += std::abs(v);
        return judge(p, "symmetry", scale > 0 ? std::abs(dot(y, a) - dot(s.h, b)) / scale : 1, 1e-8);
    }

    Outcome check_value(const Problem &p) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        if (!s.op->energy_or_potential_based()) return ABSENT;
        real_t     vp = 0, vm = 0;
        Vec        g(s.n);
        const auto xp = moved(s, fd_step), xm = moved(s, -fd_step);
        REFUSED_UNLESS(s.op->gradient(s.x->data(), g.data()));
        REFUSED_UNLESS(s.op->value(xp.data(), &vp));
        REFUSED_UNLESS(s.op->value(xm.data(), &vm));
        real_t scale = 0;
        for (auto v : g) scale += std::abs(v);
        return judge(p, "value", scale > 0 ? std::abs((vp - vm) / (2 * fd_step) - dot(g, s.h)) / scale : 1, 1e-5);
    }

    Outcome check_value_steps(const Problem &p) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        if (!s.op->energy_or_potential_based()) return ABSENT;
        const real_t steps[3] = {-0.0002, 0, 0.0003};
        real_t       out[3]   = {0, 0, 0};
        Vec          expected(3), actual(3);
        REFUSED_UNLESS(s.op->value_steps(s.x->data(), s.h.data(), 3, steps, out));
        for (int k = 0; k < 3; ++k) {
            const auto y = moved(s, steps[k]);
            REFUSED_UNLESS(s.op->value(y.data(), &expected[k]));
            actual[k] = out[k];
        }
        return judge(p, "steps", relative_error(actual, expected), 1e-8);
    }

    // The entries A(i, i + offset) inside the diagonal blocks, from products with unit vectors.
    bool block_entries(Setup &s, const int offset, Vec &out) {
        out.assign(s.n, 0);
        for (ptrdiff_t j = offset; j < s.n; ++j) {
            Vec e(s.n), a(s.n);
            e[j] = 1;
            if (s.op->apply(s.x->data(), e.data(), a.data()) != SFEM_SUCCESS) return false;
            if ((j - offset) / s.block_size == j / s.block_size) out[j - offset] = a[j - offset];
        }
        return true;
    }

    Outcome check_diag(const Problem &p) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        Vec d(s.n), expected;
        REFUSED_UNLESS(s.op->hessian_diag(s.x->data(), d.data()));
        if (!block_entries(s, 0, expected)) return REFUSED;
        return judge(p, "diag", relative_error(d, expected), tangent_tolerance(p));
    }

    Outcome check_block_diag(const Problem &p) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        if (s.block_size != 3 || !s.op->hessian_block_diag_sym_supported()) return ABSENT;
        Vec d(s.n * 2), expected(s.n * 2), d0, d1, d2;
        REFUSED_UNLESS(s.op->hessian_block_diag_sym(s.x->data(), d.data()));
        if (!block_entries(s, 0, d0) || !block_entries(s, 1, d1) || !block_entries(s, 2, d2)) return REFUSED;
        for (ptrdiff_t i = 0; i < s.n / 3; ++i) {
            const real_t block[6] = {d0[3 * i], d1[3 * i], d2[3 * i], d0[3 * i + 1], d1[3 * i + 1], d0[3 * i + 2]};
            std::copy(block, block + 6, &expected[6 * i]);
        }
        return judge(p, "block_diag", relative_error(d, expected), tangent_tolerance(p));
    }

    Outcome check_inexact(const Problem &p) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        if (!s.op->inexact_supported()) return ABSENT;
        Vec a(s.n), y(s.n);
        REFUSED_UNLESS(s.op->inexact_update(s.x->data()));
        REFUSED_UNLESS(s.op->inexact_apply(s.h.data(), y.data()));
        REFUSED_UNLESS(s.op->apply(s.x->data(), s.h.data(), a.data()));
        return judge(p, "inexact", relative_error(y, a), 2e-4);
    }

    // The same operator, on the same numbering, with and without the packed layout of the mesh.
    enum PackedOutput { PACKED_APPLY, PACKED_GRADIENT, PACKED_VALUE };

    template <PackedOutput output>
    Outcome check_packed(const Problem &p) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        if (output == PACKED_VALUE && !s.op->energy_or_potential_based()) return ABSENT;
        auto space = sfem::FunctionSpace::create(s.space->mesh(), s.block_size);
        if (space->initialize_packed_mesh() != SFEM_SUCCESS) return ABSENT;
        const std::shared_ptr<sfem::Op> ops[2] = {create_operator(p.op, sfem::FunctionSpace::create(space->mesh(), s.block_size)),
                                                  create_operator(p.op, space)};
        Vec                             out[2];
        for (int k = 0; k < 2; ++k) {
            if (!ops[k]) return REFUSED;
            out[k].resize(output == PACKED_VALUE ? 1 : s.n);
            ops[k]->update(s.x->data());
            const auto o = out[k].data();
            if (output == PACKED_APPLY) REFUSED_UNLESS(ops[k]->apply(s.x->data(), s.h.data(), o));
            if (output == PACKED_GRADIENT) REFUSED_UNLESS(ops[k]->gradient(s.x->data(), o));
            if (output == PACKED_VALUE) REFUSED_UNLESS(ops[k]->value(s.x->data(), o));
        }
        const char *const names[] = {"packed_apply", "packed_gradient", "packed_value"};
        return judge(p, names[output], relative_error(out[1], out[0]), 1e-7);
    }

    // `scalar`: the format holds one value per entry of a scalar problem; otherwise a block per node.
    template <bool scalar>
    Outcome check_format(const Problem &p, const char *const format) {
        Setup s;
        if (!create_setup(p, s)) return REFUSED;
        if (scalar != (s.block_size == 1)) return ABSENT;
        auto A = sfem::create_linear_operator(format, s.function, s.x, sfem::EXECUTION_SPACE_HOST);
        if (!A) return REFUSED;
        Vec a(s.n), y(s.n);
        REFUSED_UNLESS(s.op->apply(s.x->data(), s.h.data(), a.data()));
        REFUSED_UNLESS(A->apply(s.h.data(), y.data()));
        return judge(p, format, relative_error(y, a), tangent_tolerance(p));
    }

    struct Check {
        const char *name;
        Outcome (*run)(const Problem &);
    };

    const Check checks[] = {{"create", check_create},
                            {"apply", check_apply},
                            {"reference", check_reference},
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
                            {"CRS", [](const Problem &p) { return check_format<true>(p, "CRS"); }},
                            {"SELL", [](const Problem &p) { return check_format<true>(p, "SELL"); }},
                            {"CRS_SYM", [](const Problem &p) { return check_format<true>(p, "CRS_SYM"); }},
                            {"COO_SYM", [](const Problem &p) { return check_format<true>(p, "COO_SYM"); }},
                            {"SPLITCRS", [](const Problem &p) { return check_format<true>(p, "SPLITCRS"); }},
                            {"BSR", [](const Problem &p) { return check_format<false>(p, "BSR"); }},
                            {"BSR_SYM", [](const Problem &p) { return check_format<false>(p, "BSR_SYM"); }}};

    constexpr int n_checks = sizeof(checks) / sizeof(checks[0]);

    constexpr unsigned check_time_limit = 120;  // Seconds; a check that hangs counts as an abort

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

    // The outcomes of a process that has ended.  Returns whether the row is complete.
    bool collect(Row &row) {
        char outcome;
        while (read(row.pipe_end, &outcome, 1) == 1) row.outcomes += outcome;
        close(row.pipe_end);
        const bool stopped = !row.outcomes.empty() && row.outcomes[0] != OK;
        if (!stopped && int(row.outcomes.size()) < n_checks) row.outcomes += char(ABORT);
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

    // Word by word; "WRONG|abort" in the table stands for a check that reads out of bounds and may do either.
    bool matches(const std::string &recorded, const std::string &now) {
        std::istringstream a(recorded), b(now);
        std::string        x, y;
        while (true) {
            const bool has_x = bool(a >> x), has_y = bool(b >> y);
            if (!has_x || !has_y) return has_x == has_y;
            if (x == y) continue;
            const auto name = x.substr(0, x.find('=') + 1);
            if (x != name + "WRONG|abort" || (y != name + "WRONG" && y != name + "abort")) return false;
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
            const auto done = running.find(waitpid(-1, nullptr, 0));
            if (done == running.end()) continue;
            Row *const row = done->second;
            running.erase(done);
            if (!collect(*row)) {
                start(*row, program);
                running[row->pid] = row;
            }
        }
    }
}  // namespace

int main(int argc, char *argv[]) {
    std::vector<Row> rows;
    if (argc == 3) {
        const auto c = find_case(argv[1]);
        rows.push_back({{argv[1], argv[2], c ? c->block_size : 0, true}, "", -1, -1});
    } else {
        for (auto &c : op_cases) {
            for (auto e : elements) rows.push_back({{c.op, e, c.block_size, false}, "", -1, -1});
        }
    }
    run(rows, argv[0]);

    if (argc > 1) {
        for (auto &row : rows) std::printf("%s\n", describe(row).c_str());
        return EXIT_SUCCESS;
    }

    std::map<std::string, std::string> recorded;
    std::istringstream                 table(operator_consistency_table);
    for (std::string line; std::getline(table, line);) {
        if (line.empty()) continue;
        const auto key = line.find(' ', line.find(' ') + 1);
        recorded[line.substr(0, key)] = line;
    }

    int n_different = 0, n_wrong = 0, n_abort = 0, n_ok = 0;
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
    }
    for (auto &r : recorded) {
        ++n_different;
        std::printf("recorded, no longer run: %s\n", r.second.c_str());
    }
    std::printf("%zu rows, %d checks pass; known failures: %d wrong, %d abort; %d rows differ from the table\n",
                rows.size(),
                n_ok,
                n_wrong,
                n_abort,
                n_different);
    return n_different ? EXIT_FAILURE : EXIT_SUCCESS;
}
