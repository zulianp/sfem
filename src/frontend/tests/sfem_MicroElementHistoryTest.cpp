// Integration-point state on a semi-structured mesh whose operators integrate over its micro
// elements: every micro element has its own. The reference is the same mesh written out as HEX8 or
// TET4, on the same nodes: relaxation (energy, force, tangent, blocks, norms, decoded terms) and the
// strain-rate history of the Kelvin-Voigt material, on the host and, where there is one, the device.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_Function.hpp"
#include "sfem_HistoryDependent.hpp"
#include "sfem_MultistepStrainRate.hpp"
#include "sfem_PointFields.hpp"
#include "sfem_PronySeries.hpp"
#include "sfem_RelaxationGroups.hpp"
#include "sfem_TimeScheme.hpp"
#include "sfem_test.hpp"
#include "hierarchy/sstet4/smesh_sstet4_transfer.impl.hpp"
#include "smesh_sshex8.hpp"
#include "smesh_sstet4.hpp"

using namespace sfem;

namespace {

    std::vector<ExecutionSpace> spaces() {
#ifdef SFEM_ENABLE_CUDA
        return {EXECUTION_SPACE_HOST, EXECUTION_SPACE_DEVICE};
#else
        return {EXECUTION_SPACE_HOST};
#endif
    }

    // A distorted box of `level`^3 micro elements an element, and the same elements as HEX8 or TET4
    struct Meshes {
        std::shared_ptr<Mesh> refined, plain;
        ptrdiff_t             n_macro{0};
        int                   level{1};
    };

    void distort(Mesh &mesh) {
        auto p = mesh.points()->data();
        for (ptrdiff_t i = 0; i < mesh.n_nodes(); ++i) {
            const real_t x = p[0][i], y = p[1][i], z = p[2][i];
            p[0][i] += geom_t(0.05 * std::sin(3 * y + z));
            p[1][i] += geom_t(0.05 * std::sin(2 * x - z));
            p[2][i] += geom_t(0.05 * x * y);
        }
    }

    // `curved`: the nodes are moved after the refinement, and the micro elements of a macro element have
    // each their own Jacobian; before it, the macro tetrahedra stay affine.
    Meshes tetrahedra(const int level, const bool curved) {
        Meshes ret;
        ret.level = level;
        auto box  = Mesh::create_tet4_cube(Communicator::self(), 2, 1, 1, 0, 0, 0, 1.5, 1, 1);
        if (!curved) distort(*box);
        ret.refined = smesh::to_semistructured(level, box, true, false);
        if (curved) distort(*ret.refined);
        ret.n_macro = ret.refined->n_elements();

        const ptrdiff_t n_micro = level * level * level;
        auto            rows    = create_host_buffer<idx_t>(4, ret.n_macro * n_micro);
        auto            macro   = ret.refined->elements(0)->data();
        int             m       = 0;
        smesh::sstet4_transfer::for_each_microtet(level, [&](const int *const ev) {
            for (ptrdiff_t e = 0; e < ret.n_macro; ++e) {
                for (int v = 0; v < 4; ++v) rows->data()[v][e * n_micro + m] = macro[ev[v]][e];
            }
            ++m;
        });
        ret.plain = std::make_shared<Mesh>(Communicator::self(), smesh::TET4, rows, ret.refined->points());
        return ret;
    }

    Meshes hexahedra(const int level) {
        Meshes ret;
        ret.level   = level;
        auto box    = Mesh::create_hex8_cube(Communicator::self(), 3, 2, 2, 0, 0, 0, 1.5, 1, 1);
        ret.refined = smesh::to_semistructured(level, box, true, false);
        ret.n_macro = ret.refined->n_elements();
        distort(*ret.refined);

        static const int corner[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
        const ptrdiff_t  n_micro      = level * level * level;
        auto             rows         = create_host_buffer<idx_t>(8, ret.n_macro * n_micro);
        auto             macro        = ret.refined->elements(0)->data();
        for (ptrdiff_t e = 0; e < ret.n_macro; ++e) {
            for (int m = 0; m < n_micro; ++m) {
                const int x = m % level, y = (m / level) % level, z = m / (level * level);
                for (int v = 0; v < 8; ++v) {
                    rows->data()[v][e * n_micro + m] =
                            macro[smesh::sshex8_lidx(level, x + corner[v][0], y + corner[v][1], z + corner[v][2])][e];
                }
            }
        }
        ret.plain = std::make_shared<Mesh>(Communicator::self(), smesh::HEX8, rows, ret.refined->points());
        return ret;
    }

    enum class Elements { HEXAHEDRA, TETRAHEDRA, CURVED_TETRAHEDRA };

    Meshes meshes(const int level, const Elements elements = Elements::HEXAHEDRA) {
        return elements == Elements::HEXAHEDRA ? hexahedra(level) : tetrahedra(level, elements == Elements::CURVED_TETRAHEDRA);
    }

    // The metric of a tetrahedron is of single precision, and that of a micro element is taken in another order of
    // its corners than the plain mesh has.
    real_t rounding(const Elements elements) { return elements == Elements::HEXAHEDRA ? sfem::test::tol(1e-11, 5e-6) : 1e-5; }

    const char *to_string(const Elements elements) {
        return elements == Elements::HEXAHEDRA    ? "HEX8"
               : elements == Elements::TETRAHEDRA ? "TET4"
                                                  : "curved TET4";
    }

    void displacement(const Mesh &mesh, const real_t amplitude, real_t *const u) {
        auto p = mesh.points()->data();
        for (ptrdiff_t i = 0; i < mesh.n_nodes(); ++i) {
            const real_t x = p[0][i], y = p[1][i], z = p[2][i];
            u[3 * i]     = amplitude * std::sin(2 * x + y);
            u[3 * i + 1] = amplitude * std::cos(x - 2 * z);
            u[3 * i + 2] = amplitude * x * y * z;
        }
    }

    real_t relative_difference(const real_t *const a, const real_t *const b, const ptrdiff_t n) {
        real_t worst = 0, scale = 0;
        for (ptrdiff_t i = 0; i < n; ++i) {
            worst = std::max(worst, std::abs(a[i] - b[i]));
            scale = std::max(scale, std::abs(b[i]));
        }
        return scale > 0 ? worst / scale : real_t(1);
    }

    SharedBuffer<real_t> on(const ExecutionSpace es, const SharedBuffer<real_t> &x) {
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) return to_device(x);
#endif
        (void)es;
        return x;
    }

    SharedBuffer<real_t> on_host(const SharedBuffer<real_t> &x) { return to_host(x); }

    std::shared_ptr<Op> create(const std::shared_ptr<Mesh> &mesh, const char *const name, const ExecutionSpace es) {
        auto fs = FunctionSpace::create(mesh, 3);
        auto op = OpFactory::create(fs, name, es);
        if (!op || op->initialize() != SFEM_SUCCESS) return nullptr;
        return op;
    }

    // What an operator gives after three committed steps, evaluated in a fourth
    struct Outcome {
        real_t               value{0};
        SharedBuffer<real_t> gradient, action, blocks;
        std::vector<real_t>  norms;
    };

    int evaluate(const std::shared_ptr<Op> &op, const Mesh &mesh, const ExecutionSpace es, Outcome &out) {
        const ptrdiff_t n = 3 * mesh.n_nodes();
        auto            u = create_host_buffer<real_t>(n), h = create_host_buffer<real_t>(n);
        displacement(mesh, 0.16, u->data());
        for (ptrdiff_t i = 0; i < n; ++i) h->data()[i] = std::sin(real_t(0.37) * (i + 1));
        auto x = on(es, u), dx = on(es, h);
        auto g = create_buffer<real_t>(n, es), a = create_buffer<real_t>(n, es), d = create_buffer<real_t>(2 * n, es);
        SFEM_TEST_ASSERT(op->value(x->data(), &out.value) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->gradient(x->data(), g->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->apply(x->data(), dx->data(), a->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->hessian_block_diag_sym(x->data(), d->data()) == SFEM_SUCCESS);
        out.gradient = on_host(g);
        out.action   = on_host(a);
        out.blocks   = on_host(d);
        return SFEM_TEST_SUCCESS;
    }

    int commit_steps(HistoryDependent &history, const Mesh &mesh, const ExecutionSpace es, const int first, const int last) {
        const ptrdiff_t n  = 3 * mesh.n_nodes();
        auto            u0 = create_host_buffer<real_t>(n), u1 = create_host_buffer<real_t>(n);
        for (int step = first; step <= last; ++step) {
            displacement(mesh, 0.04 * (step - 1), u0->data());
            displacement(mesh, 0.04 * step, u1->data());
            auto x_n = on(es, u0), x = on(es, u1);
            history.begin_step(0.1 * step, 0.1, x_n->data());
            if (step < last) history.advance(x_n->data(), x->data());
        }
        return SFEM_TEST_SUCCESS;
    }

    int compare(const char *const what, const Outcome &a, const Outcome &b, const real_t tol) {
        const ptrdiff_t n     = b.gradient->size();
        const real_t    e[4]  = {std::abs(a.value - b.value) / std::abs(b.value),
                                 relative_difference(a.gradient->data(), b.gradient->data(), n),
                                 relative_difference(a.action->data(), b.action->data(), n),
                                 relative_difference(a.blocks->data(), b.blocks->data(), 2 * n)};
        real_t          norms = 0;
        SFEM_TEST_ASSERT(a.norms.size() == b.norms.size());
        for (size_t i = 0; i < b.norms.size(); ++i) norms = std::max(norms, std::abs(a.norms[i] - b.norms[i]) / b.norms[i]);
        printf("  %-52s energy %.1e, force %.1e, product %.1e, blocks %.1e, norms %.1e\n",
               what,
               (double)e[0],
               (double)e[1],
               (double)e[2],
               (double)e[3],
               (double)norms);
        for (const real_t x : e) SFEM_TEST_ASSERT(x <= tol);
        SFEM_TEST_ASSERT(norms <= tol);
        return SFEM_TEST_SUCCESS;
    }

    int relaxation(const char *const    name,
                   const int            level,
                   const HistoryStorage storage,
                   const real_t         tol,
                   const Elements       elements = Elements::HEXAHEDRA) {
        const Meshes m = meshes(level, elements);
        Outcome      host;
        for (const ExecutionSpace es : spaces()) {
            if (storage == HistoryStorage::QUANT_GRID && es == EXECUTION_SPACE_DEVICE) continue;  // host only
            Outcome out[2], parent;
            for (int s = 0; s < 2; ++s) {
                const auto &mesh = s ? m.plain : m.refined;
                auto        op   = create(mesh, name, es);
                SFEM_TEST_ASSERT(op != nullptr);
                auto history = std::dynamic_pointer_cast<HistoryDependent>(op);
                SFEM_TEST_ASSERT(history != nullptr);
                if (s) SFEM_TEST_ASSERT(evaluate(op, *mesh, es, parent) == SFEM_TEST_SUCCESS);

                auto                    &groups = *history->relaxation_state();
                PronyRelaxation::Options options;
                options.history_storage   = storage;
                options.history_tolerance = 1e-8;
                groups.set_series("", "iso", PronySeries({0.4, 0.3}, {0.3, 5}), options);
                SFEM_TEST_ASSERT(commit_steps(*history, *mesh, es, 1, 4) == SFEM_TEST_SUCCESS);
                SFEM_TEST_ASSERT(evaluate(op, *mesh, es, out[s]) == SFEM_TEST_SUCCESS);

                const std::string block = mesh->block(0)->name();
                SFEM_TEST_ASSERT(groups.n_micro_elements(block) == (s ? 1 : level * level * level));
                auto x_n = create_host_buffer<real_t>(3 * mesh->n_nodes());
                displacement(*mesh, 0.12, x_n->data());
                out[s].norms.resize(2);
                groups.squared_norms(block, "iso", 3, on(es, x_n)->data(), out[s].norms.data());
            }
            // The history has to matter for its place to be tested
            SFEM_TEST_ASSERT(relative_difference(out[1].gradient->data(), parent.gradient->data(), out[1].gradient->size()) >
                             1e-2);
            const std::string what = std::string(name) + ", " + to_string(elements) + " level " + std::to_string(level) + ", " +
                                     to_string(storage) +
                                     (es == EXECUTION_SPACE_DEVICE ? ", device" : "");
            SFEM_TEST_ASSERT(compare(what.c_str(), out[0], out[1], tol) == SFEM_TEST_SUCCESS);
            if (es == EXECUTION_SPACE_HOST) {
                host = out[0];
            } else {
                SFEM_TEST_ASSERT(compare("  against the host", out[0], host, tol) == SFEM_TEST_SUCCESS);
            }
        }
        return SFEM_TEST_SUCCESS;
    }

    // A multistep history of two given states, nothing else
    class TwoStates final : public TimeScheme {
    public:
        SharedBuffer<real_t> u0, u1;

        real_t        shift() const override { return 1.5; }
        const real_t *history() const override { return nullptr; }
        real_t        weight(const char *) const override { return 0; }
        void          begin_step(real_t, real_t) override {}
        void          advance(const real_t *const) override {}
        void          start(real_t *const) const override {}
        void          reconstruct(const real_t *const, real_t *const, real_t *const) const override {}
        void          carried_state(real_t *const, real_t *const) const override {}
        int           multistep_terms() const override { return 2; }
        real_t        multistep_coefficient(const int k) const override { return k == 0 ? -2 : 0.5; }
        const real_t *multistep_state(const int k) const override { return k == 0 ? u0->data() : u1->data(); }
    };

    // h . A(0) h of a fixed direction: the operator's stiffness at rest as one number
    real_t rayleigh_quotient(Op &op, const Mesh &mesh) {
        const ptrdiff_t n = 3 * mesh.n_nodes();
        auto            u = create_host_buffer<real_t>(n), h = create_host_buffer<real_t>(n), a = create_host_buffer<real_t>(n);
        for (ptrdiff_t i = 0; i < n; ++i) h->data()[i] = std::sin(real_t(0.37) * (i + 1));
        op.apply(u->data(), h->data(), a->data());
        real_t ret = 0;
        for (ptrdiff_t i = 0; i < n; ++i) ret += h->data()[i] * a->data()[i];
        return ret;
    }

}  // namespace

int test_relaxation_of_the_micro_elements() {
    for (const int level : {2, 3, 4}) {
        for (const Elements elements : {Elements::HEXAHEDRA, Elements::TETRAHEDRA, Elements::CURVED_TETRAHEDRA}) {
            SFEM_TEST_ASSERT(relaxation("GeneratedMooneyRivlinProny", level, HistoryStorage::FULL, rounding(elements), elements) ==
                             SFEM_TEST_SUCCESS);
        }
    }
    return relaxation("GeneratedContinuedMooneyRivlinProny", 2, HistoryStorage::FULL, sfem::test::tol(1e-11, 5e-6));
}

// A scaled store has one scale per term and element, the largest over its micro elements here: the
// states agree to the store's precision
int test_reduced_storages_of_the_micro_elements() {
    static const struct {
        HistoryStorage storage;
        real_t         tol;
    } cases[] = {{HistoryStorage::FLOAT32, sfem::test::tol(1e-6, 5e-6)},
                 {HistoryStorage::FLOAT16_SCALED, 5e-3},
                 {HistoryStorage::INT16_SCALED, 1e-3},
                 {HistoryStorage::QUANT_GRID, sfem::test::tol(1e-6, 5e-6)},
                 {HistoryStorage::QUANT_BLOCK, sfem::test::tol(1e-6, 5e-6)}};
    for (const auto &c : cases) {
        SFEM_TEST_ASSERT(relaxation("GeneratedMooneyRivlinProny", 2, c.storage, c.tol) == SFEM_TEST_SUCCESS);
    }
    return SFEM_TEST_SUCCESS;
}

int test_strain_rate_history_of_the_micro_elements() {
    static const struct {
        int      level;
        Elements elements;
    } cases[] = {{2, Elements::HEXAHEDRA},
                 {3, Elements::HEXAHEDRA},
                 {2, Elements::TETRAHEDRA},
                 {3, Elements::TETRAHEDRA},
                 {4, Elements::CURVED_TETRAHEDRA}};
    for (const auto &c : cases) {
        const int    level = c.level;
        const Meshes m     = meshes(level, c.elements);
        Outcome      host;
        for (const ExecutionSpace es : spaces()) {
            Outcome out[2], without;
            for (int s = 0; s < 2; ++s) {
                const auto &mesh = s ? m.plain : m.refined;
                auto        op   = create(mesh, "GeneratedNeoHookeanKelvinVoigt", es);
                SFEM_TEST_ASSERT(op != nullptr);
                const std::string block = mesh->block(0)->name();
                op->set_value_in_block(block, "mu", 3);
                op->set_value_in_block(block, "lmbda", 2);
                op->set_value_in_block(block, "eta_s", real_t(0.7));
                op->set_value_in_block(block, "eta_b", real_t(0.4));
                op->set_value_in_block(block, "kv_shift", real_t(1.5));
                if (s) SFEM_TEST_ASSERT(evaluate(op, *mesh, es, without) == SFEM_TEST_SUCCESS);

                SFEM_TEST_ASSERT(has_multistep_strain_rate(*op, *mesh));
                TwoStates scheme;
                auto u0 = create_host_buffer<real_t>(3 * mesh->n_nodes()), u1 = create_host_buffer<real_t>(3 * mesh->n_nodes());
                displacement(*mesh, 0.12, u0->data());
                displacement(*mesh, 0.08, u1->data());
                scheme.u0 = on(es, u0);
                scheme.u1 = on(es, u1);
                SFEM_TEST_ASSERT(set_multistep_strain_rate(*op, scheme, *mesh) == SFEM_SUCCESS);
                SFEM_TEST_ASSERT(evaluate(op, *mesh, es, out[s]) == SFEM_TEST_SUCCESS);

                PointFields::View view;
                auto             *fields = dynamic_cast<PointFields *>(op.get());
                SFEM_TEST_ASSERT(fields && fields->point_field("kv_rate_offset", block, view) == SFEM_SUCCESS);
                SFEM_TEST_ASSERT(view.n_micro_elements * view.n_elements == m.plain->n_elements());
            }
            SFEM_TEST_ASSERT(relative_difference(out[1].gradient->data(), without.gradient->data(), out[1].gradient->size()) >
                             1e-2);
            const std::string what = std::string("GeneratedNeoHookeanKelvinVoigt, ") + to_string(c.elements) + " level " +
                                     std::to_string(level) +
                                     (es == EXECUTION_SPACE_DEVICE ? ", device" : "");
            SFEM_TEST_ASSERT(compare(what.c_str(), out[0], out[1], rounding(c.elements)) == SFEM_TEST_SUCCESS);
            if (es == EXECUTION_SPACE_HOST) {
                host = out[0];
            } else {
                SFEM_TEST_ASSERT(compare("  against the host", out[0], host, sfem::test::tol(1e-11, 5e-6)) == SFEM_TEST_SUCCESS);
            }
        }
    }
    return SFEM_TEST_SUCCESS;
}

// Terms decoded for output: micro element m of element e at [m][c][q][e] is element e * L^3 + m of the mesh
// written out
int decoded_history(const Elements elements) {
    const Meshes        m = meshes(2, elements);
    std::vector<real_t> values[2];
    for (int s = 0; s < 2; ++s) {
        const auto &mesh    = s ? m.plain : m.refined;
        auto        op      = create(mesh, "GeneratedMooneyRivlinProny", EXECUTION_SPACE_HOST);
        auto        history = std::dynamic_pointer_cast<HistoryDependent>(op);
        SFEM_TEST_ASSERT(history != nullptr);
        auto &groups = *history->relaxation_state();
        groups.set_series("", "iso", PronySeries({0.4, 0.3}, {0.3, 5}));
        SFEM_TEST_ASSERT(commit_steps(*history, *mesh, EXECUTION_SPACE_HOST, 1, 4) == SFEM_TEST_SUCCESS);
        const std::string block = mesh->block(0)->name();
        const auto       &r     = groups.relaxation(block, "iso");
        values[s].resize(static_cast<size_t>(r.n_components()) * r.n_qp() * r.n_elements());
        auto x_n = create_host_buffer<real_t>(3 * mesh->n_nodes());
        displacement(*mesh, 0.12, x_n->data());
        groups.decode_history(block, "iso", 1, x_n->data(), values[s].data());
    }
    SFEM_TEST_ASSERT(values[0].size() == values[1].size());
    const ptrdiff_t     n_micro = 8, n_elements = m.plain->n_elements(), per_micro = (ptrdiff_t)values[0].size() / n_micro;
    const ptrdiff_t     rows = per_micro / m.n_macro;
    std::vector<real_t> reordered(values[0].size());
    for (ptrdiff_t i = 0; i < n_micro; ++i) {
        for (ptrdiff_t r = 0; r < rows; ++r) {
            for (ptrdiff_t e = 0; e < m.n_macro; ++e) {
                reordered[r * n_elements + e * n_micro + i] = values[0][i * per_micro + r * m.n_macro + e];
            }
        }
    }
    const real_t e = relative_difference(reordered.data(), values[1].data(), (ptrdiff_t)reordered.size());
    printf("  decoded term against %s: %.1e\n", to_string(elements), (double)e);
    SFEM_TEST_ASSERT(e < rounding(elements));
    return SFEM_TEST_SUCCESS;
}

int test_the_decoded_history_is_ordered_by_micro_element() {
    SFEM_TEST_ASSERT(decoded_history(Elements::HEXAHEDRA) == SFEM_TEST_SUCCESS);
    return decoded_history(Elements::TETRAHEDRA);
}

// The coarse operator of a multigrid hierarchy relaxes as the fine one does in the step it is in
int test_the_coarse_operator_follows_the_step() {
    const Meshes m  = meshes(4);
    auto         fs = FunctionSpace::create(m.refined, 3);
    auto         op = OpFactory::create(fs, "GeneratedMooneyRivlinProny", EXECUTION_SPACE_HOST);
    SFEM_TEST_ASSERT(op && op->initialize() == SFEM_SUCCESS);
    auto        history = std::dynamic_pointer_cast<HistoryDependent>(op);
    auto       &groups  = *history->relaxation_state();
    const auto &block   = m.refined->block(0)->name();

    auto coarse_space = fs->derefine(2);
    auto coarse       = op->derefine(coarse_space);
    SFEM_TEST_ASSERT(coarse != nullptr);
    const real_t elastic = rayleigh_quotient(*coarse, *coarse_space->mesh());

    groups.set_series("", "iso", PronySeries({0.6, 0.3}, {0.1, 1}));
    auto zero = create_host_buffer<real_t>(fs->n_dofs());
    for (const real_t dt : {real_t(1e-3), real_t(1), real_t(100)}) {
        history->begin_step(dt, dt, zero->data());
        const real_t gamma = groups.gamma(block, "iso");
        const real_t q     = rayleigh_quotient(*coarse, *coarse_space->mesh());

        // The volumetric part does not relax: the parent material with its shear stiffness times gamma
        auto reference = OpFactory::create(coarse_space, "GeneratedMooneyRivlinProny", EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(reference && reference->initialize() == SFEM_SUCCESS);
        auto reference_history = std::dynamic_pointer_cast<HistoryDependent>(reference);
        reference_history->relaxation_state()->set_series("", "iso", PronySeries({0.6, 0.3}, {0.1, 1}));
        auto coarse_zero = create_host_buffer<real_t>(coarse_space->n_dofs());
        reference_history->begin_step(dt, dt, coarse_zero->data());
        const real_t want = rayleigh_quotient(*reference, *coarse_space->mesh());
        printf("  dt %g: gamma %.3f, stiffness %.6g of the coarse operator, %.6g of one stepped there, %.6g without relaxation\n",
               (double)dt,
               (double)gamma,
               (double)q,
               (double)want,
               (double)elastic);
        SFEM_TEST_ASSERT(std::abs(q - want) <= 1e-12 * std::abs(want));
        if (dt > 0.5) SFEM_TEST_ASSERT(q < 0.9 * elastic);
    }
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_relaxation_of_the_micro_elements);
    SFEM_RUN_TEST(test_reduced_storages_of_the_micro_elements);
    SFEM_RUN_TEST(test_strain_rate_history_of_the_micro_elements);
    SFEM_RUN_TEST(test_the_decoded_history_is_ordered_by_micro_element);
    SFEM_RUN_TEST(test_the_coarse_operator_follows_the_step);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
