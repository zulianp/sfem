// Every function of the named operators on one mesh, timed in turns and compared, as rows of a CSV file.
//
// The operators see the same mesh, state and direction.  A round calls each of them once per function, for at least
// SFEM_BENCH_MIN_TIME, so that a slow spell of the machine falls on all; the time of a row is the median of the rounds.
//
// Environment:
//   SFEM_OPS="<name>:<function>+<function> <name>:..."   operators by their key; the first is the reference of
//                                   `difference`.  A name may carry parameters: "X{mu=2,lmbda=3}:apply".  The functions:
//                                     value value_steps gradient update apply diag block_diag crs bsr
//                                     bsr_psd   the matrix of the projected tangent
//                                     stored_update_<store>_<encoding> stored_apply_<store>_<encoding>   the stored
//                                     tangent of a generated operator in a format of InexactOptions: points_f16
//   SFEM_ELEM_TYPE=HEX8             TRI3 TRI6 QUAD4 TET4 TET10 HEX8 HEX27 HEX64 (cubic, PROTEUS_HEX64)
//   SFEM_BASE_RESOLUTION=<n>        elements per side, default 32
//   SFEM_ELEMENT_REFINE_LEVEL=<L>   a semi-structured mesh of level L (> 1), default 0
//   SFEM_BLOCK_SIZE=<n>             unknowns per node, default 1
//   SFEM_BENCH_GEOMETRY=affine      or isoparametric
//   SFEM_BENCH_LAYOUT=standard      or packed, packed_two_pass (host)
//   SFEM_BENCH_DISTORT=<s>          moves the nodes by s element sizes, default 0: a box, whose elements are affine
//                                   (up to 0.15: beyond, tetrahedra are turned inside out, and what single-precision
//                                   geometry makes of the flat ones is all that `difference` shows)
//   SFEM_EXECUTION_SPACE=host       or device
//   SFEM_BENCH_ROUNDS=15, SFEM_BENCH_MIN_TIME=0.01 (seconds per operator, function and round)
//   SFEM_BENCH_CSV=<file>           rows are appended, with a header if the file is new; default: standard output only
//   SFEM_BENCH_COMMIT, SFEM_BENCH_MACHINE   copied into the rows
#include "sfem_API.hpp"
#include "sfem_Function.hpp"
#include "sfem_InexactOptions.hpp"
#include "sfem_OpFactory.hpp"

#include "smesh_env.hpp"
#include "smesh_mesh.hpp"
#include "smesh_mesh_reorder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
    using Buffer = sfem::SharedBuffer<real_t>;

    struct Parameter {
        std::string name;
        real_t      value;
    };

    struct Request {
        std::string              name;
        std::vector<Parameter>   parameters;
        std::vector<std::string> functions;
    };

    std::vector<std::string> split(const std::string &text, const char separator) {
        std::vector<std::string> out;
        std::stringstream        in(text);
        for (std::string item; std::getline(in, item, separator);) {
            if (!item.empty()) out.push_back(item);
        }
        return out;
    }

    // <name>[{<parameter>=<value>,...}]:<function>+<function>...
    Request parse_request(const std::string &text) {
        Request     r;
        const auto  colon = text.rfind(':');
        std::string name  = text.substr(0, colon);
        if (colon == std::string::npos) SFEM_ERROR("SFEM_OPS: %s names no function\n", text.c_str());
        r.functions      = split(text.substr(colon + 1), '+');
        const auto brace = name.find('{');
        if (brace != std::string::npos) {
            for (auto &p : split(name.substr(brace + 1, name.size() - brace - 2), ',')) {
                const auto equal = p.find('=');
                r.parameters.push_back({p.substr(0, equal), real_t(std::atof(p.c_str() + equal + 1))});
            }
            name.resize(brace);
        }
        r.name = name;
        return r;
    }

    std::shared_ptr<smesh::Mesh> create_mesh(const std::shared_ptr<sfem::Communicator> &comm,
                                             const std::string                          &element,
                                             const int                                   n,
                                             const int                                   level,
                                             const real_t                                distort) {
        using M = smesh::Mesh;
        std::shared_ptr<M> mesh;
        const bool         quadratic = element == "TRI6" || element == "TET10" || element == "HEX27";
        if (element == "TRI3" || element == "TRI6") {
            mesh = M::create_tri3_square(comm, n, n, 0, 0, 1, 1);
        } else if (element == "QUAD4") {
            mesh = M::create_quad4_square(comm, n, n, 0, 0, 1, 1);
        } else if (element == "TET4" || element == "TET10") {
            mesh = M::create_tet4_cube(comm, n, n, n, 0, 0, 0, 1, 1, 1);
        } else if (element == "HEX8" || element == "HEX27" || element == "HEX64") {
            mesh = M::create_hex8_cube(comm, n, n, n, 0, 0, 0, 1, 1, 1);
        } else {
            SFEM_ERROR("SFEM_ELEM_TYPE=%s: no mesh of it here\n", element.c_str());
        }
        smesh::SFC::create_from_env()->reorder(*mesh);
        if (quadratic) mesh = smesh::promote_to(smesh::type_from_string(element.c_str()), mesh);
        if (distort != 0) {
            for (int d = 0; d < mesh->spatial_dimension(); ++d) {
                auto points = mesh->points()->data()[d];
#pragma omp parallel for
                for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) points[i] += geom_t(distort / n * std::sin(real_t(7 * i + 3 * d + 1)));
            }
        }
        if (element == "HEX64") {
            mesh = smesh::to_semistructured(3, mesh, true, false);
        } else if (level > 1) {
            mesh = smesh::to_semistructured(level, mesh, true, false);
        }
        return mesh;
    }

    Buffer to_space(const Buffer &host, const sfem::ExecutionSpace es) {
#ifdef SFEM_ENABLE_CUDA
        if (es == sfem::EXECUTION_SPACE_DEVICE) return smesh::to_device(host);
#endif
        SFEM_UNUSED(es);
        return host;
    }

    Buffer to_host(const Buffer &b) {
#ifdef SFEM_ENABLE_CUDA
        if (b->mem_space() == sfem::MEMORY_SPACE_DEVICE) return smesh::to_host(b);
#endif
        return b;
    }

    // One function of one operator: what a call computes, where, and how long the calls took.
    struct Case {
        std::string            op, function;
        std::function<int()>   call;
        Buffer                 out;
        int                    status{SFEM_SUCCESS};
        int                    repeat{1};
        std::vector<double>    seconds;
        double                 difference{-1};
    };

    double relative_difference(const Buffer &reference, const Buffer &candidate) {
        const auto a = to_host(reference), b = to_host(candidate);
        if (a->size() != b->size()) return -1;
        double     diff = 0, norm = 0;
        const auto n = ptrdiff_t(a->size());
#pragma omp parallel for reduction(+ : diff, norm)
        for (ptrdiff_t i = 0; i < n; ++i) {
            const double d = double(b->data()[i]) - double(a->data()[i]);
            diff += d * d;
            norm += double(a->data()[i]) * double(a->data()[i]);
        }
        return norm > 0 ? std::sqrt(diff / norm) : std::sqrt(diff);
    }

    bool starts_with(const std::string &text, const char *const with) { return text.compare(0, std::strlen(with), with) == 0; }

    bool is_stored(const std::string &function) {
        return starts_with(function, "stored_update_") || starts_with(function, "stored_apply_");
    }

    struct Graph {
        sfem::SharedBuffer<count_t> rowptr;
        sfem::SharedBuffer<idx_t>   colidx;
        ptrdiff_t                   nnz{0};
    };

    struct Bench {
        std::shared_ptr<sfem::FunctionSpace> space;
        sfem::ExecutionSpace                 es{sfem::EXECUTION_SPACE_HOST};
        Buffer                               x, h;
        ptrdiff_t                            n{0};
        int                                  block_size{1};
        Graph                                crs, bsr;

        Graph graph_of(const std::shared_ptr<smesh::CRSGraph<count_t, idx_t>> &g) const {
            Graph out{g->rowptr(), g->colidx(), ptrdiff_t(g->nnz())};
#ifdef SFEM_ENABLE_CUDA
            if (es == sfem::EXECUTION_SPACE_DEVICE) {
                out.rowptr = smesh::to_device(g->rowptr());
                out.colidx = smesh::to_device(g->colidx());
            }
#endif
            return out;
        }

        Buffer buffer(const ptrdiff_t size) const { return sfem::create_buffer<real_t>(size, es); }

        Case make(const std::shared_ptr<sfem::Op> &op, const std::string &name, const std::string &function) {
            Case c;
            c.op                 = name;
            c.function           = function;
            const real_t *const u = x->data(), *const v = h->data();
            if (function == "value") {
                c.out  = sfem::create_host_buffer<real_t>(1);
                c.call = [=, o = c.out]() { return op->value(u, o->data()); };
            } else if (function == "value_steps") {
                // Nine trial steps, as a line search asks for.
                static const real_t steps[9] = {-2, -1, -0.9, -2. / 3, -0.5, -0.25, -0.125, -1. / 32, -1. / 128};
                c.out                        = sfem::create_host_buffer<real_t>(9);
                c.call                       = [=, o = c.out]() { return op->value_steps(u, v, 9, steps, o->data()); };
            } else if (function == "gradient") {
                c.out  = buffer(n);
                c.call = [=, o = c.out]() { return op->gradient(u, o->data()); };
            } else if (function == "update") {
                c.call = [=]() { return op->update(u); };
            } else if (function == "apply") {
                c.out  = buffer(n);
                c.call = [=, o = c.out]() { return op->apply(u, v, o->data()); };
            } else if (function == "diag") {
                c.out  = buffer(n);
                c.call = [=, o = c.out]() { return op->hessian_diag(u, o->data()); };
            } else if (function == "block_diag") {
                c.out  = buffer(n / block_size * (block_size * (block_size + 1) / 2));
                c.call = [=, o = c.out]() { return op->hessian_block_diag_sym(u, o->data()); };
            } else if (function == "crs") {
                if (!crs.rowptr) crs = graph_of(space->dof_to_dof_graph());
                c.out  = buffer(crs.nnz);
                c.call = [=, g = crs, o = c.out]() { return op->hessian_crs(u, g.rowptr->data(), g.colidx->data(), o->data()); };
            } else if (function == "bsr" || function == "bsr_psd") {
                if (function == "bsr_psd") {
                    if (!op->tangent_projection_supported()) SFEM_ERROR("%s does not project its tangent\n", name.c_str());
                    op->set_tangent_projection(true);
                }
                if (!bsr.rowptr) bsr = graph_of(space->element_node_graph());
                c.out  = buffer(bsr.nnz * block_size * block_size);
                c.call = [=, g = bsr, o = c.out]() { return op->hessian_bsr(u, g.rowptr->data(), g.colidx->data(), o->data()); };
            } else if (is_stored(function)) {
                const auto   format   = function.substr(function.find('_', std::strlen("stored_")) + 1);
                const size_t encoding = format.rfind('_');
                if (encoding == std::string::npos) SFEM_ERROR("SFEM_OPS: %s names no <store>_<encoding>\n", function.c_str());
                op->set_inexact_options(sfem::InexactOptions::from_strings(format.substr(0, encoding), format.substr(encoding + 1)));
                if (!op->inexact_supported()) {
                    c.status = SFEM_FAILURE;
                } else if (starts_with(function, "stored_update_")) {
                    c.call = [=]() { return op->inexact_update(u); };
                } else {
                    if (op->inexact_update(u) != SFEM_SUCCESS) c.status = SFEM_FAILURE;
                    c.out  = buffer(n);
                    c.call = [=, o = c.out]() { return op->inexact_apply(v, o->data()); };
                }
            } else {
                SFEM_ERROR("SFEM_OPS: no function %s\n", function.c_str());
            }
            return c;
        }

        void clear(const Case &c) const {
            if (!c.out) return;
            const auto where = c.out->mem_space() == sfem::MEMORY_SPACE_DEVICE ? sfem::EXECUTION_SPACE_DEVICE : sfem::EXECUTION_SPACE_HOST;
            sfem::blas<real_t>(where)->zeros(c.out->size(), c.out->data());
        }

        // Seconds per call of `repeat` calls.
        double time(Case &c, const int repeat) const {
            sfem::device_synchronize();
            const double start = smesh::time_seconds();
            for (int i = 0; i < repeat && c.status == SFEM_SUCCESS; ++i) c.status = c.call();
            sfem::device_synchronize();
            return (smesh::time_seconds() - start) / repeat;
        }
    };

    double median(std::vector<double> v) {
        std::sort(v.begin(), v.end());
        const size_t m = v.size() / 2;
        return v.size() % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
    }
}  // namespace

int main(int argc, char *argv[]) {
    sfem::Context context(argc, argv);
    {
        using smesh::Env;
        const std::string element    = Env::read_string("SFEM_ELEM_TYPE", "HEX8");
        const int         resolution = Env::read("SFEM_BASE_RESOLUTION", 32);
        const int         level      = Env::read("SFEM_ELEMENT_REFINE_LEVEL", 0);
        const int         rounds     = Env::read("SFEM_BENCH_ROUNDS", 15);
        const double      min_time   = Env::read("SFEM_BENCH_MIN_TIME", 0.01);
        const std::string geometry   = Env::read_string("SFEM_BENCH_GEOMETRY", "affine");
        const std::string layout     = Env::read_string("SFEM_BENCH_LAYOUT", "standard");
        const std::string file       = Env::read_string("SFEM_BENCH_CSV", "");
        if (rounds < 1) SFEM_ERROR("SFEM_BENCH_ROUNDS=%d: at least one\n", rounds);
        if (geometry != "affine" && geometry != "isoparametric") SFEM_ERROR("SFEM_BENCH_GEOMETRY=%s\n", geometry.c_str());

        std::vector<Request> requests;
        for (auto &text : split(Env::read_string("SFEM_OPS", ""), ' ')) requests.push_back(parse_request(text));
        if (requests.empty()) SFEM_ERROR("SFEM_OPS names no operator\n");

        Bench b;
        b.es         = smesh::execution_space_from_string(Env::read_string("SFEM_EXECUTION_SPACE", "host").c_str());
        b.block_size = Env::read("SFEM_BLOCK_SIZE", 1);

        auto mesh = create_mesh(context.communicator(), element, resolution, level, Env::read("SFEM_BENCH_DISTORT", real_t(0)));
        if (layout == "standard") {
            b.space = sfem::FunctionSpace::create(mesh, b.block_size);
        } else if (layout == "packed" || layout == "packed_two_pass") {
            setenv("SFEM_PACKED_TWO_PASS", layout == "packed_two_pass" ? "1" : "0", 1);
            b.space = sfem::FunctionSpace::create(
                    sfem::FunctionSpace::PackedMesh::create(mesh, {}, true, Env::read("SFEM_ELEMENTS_PER_PACK", 0)), b.block_size);
        } else {
            SFEM_ERROR("SFEM_BENCH_LAYOUT=%s\n", layout.c_str());
        }
        if (element == "HEX64") b.space->set_semi_structured_basis(sfem::FunctionSpace::SemiStructuredBasis::HIGH_ORDER);

        // A smooth state with gradients of some percent, a direction without structure, small enough for the elements
        // to stay the right way round at every trial step.
        b.n        = b.space->n_dofs();
        auto x     = sfem::create_host_buffer<real_t>(b.n), h = sfem::create_host_buffer<real_t>(b.n);
        auto xyz   = mesh->points()->data();
        const int    dim   = mesh->spatial_dimension();
        const bool   quadratic = element == "TET10" || element == "TRI6" || element == "HEX27" || element == "HEX64";
        const real_t small     = real_t(quadratic ? 0.02 : 0.05) / (resolution * std::max(level, 1));
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
            for (int c = 0; c < b.block_size; ++c) {
                const real_t p = xyz[c % dim][i], q = xyz[(c + 1) % dim][i];
                x->data()[i * b.block_size + c] = real_t(0.03) * p * q + real_t(0.02) * std::sin(real_t(2) * q + c);
                h->data()[i * b.block_size + c] = small * std::sin(real_t(0.37) * real_t(i * b.block_size + c + 1));
            }
        }
        b.x = to_space(x, b.es);
        b.h = to_space(h, b.es);

        std::vector<Case> cases;
        const auto        create = [&](const Request &r) {
            auto op = sfem::create_op(b.space, r.name.c_str(), b.es);
            if (!op) SFEM_ERROR("could not create %s\n", r.name.c_str());
            op->set_option("ASSUME_AFFINE", geometry == "affine");
            if (op->initialize() != SFEM_SUCCESS) SFEM_ERROR("could not initialize %s on %s\n", r.name.c_str(), element.c_str());
            for (auto &p : r.parameters) op->set_value_in_block("default", p.name, p.value);
            op->update(b.x->data());
            return op;
        };
        for (auto &r : requests) {
            const auto op = create(r);
            // An operator holds its tangent in one format, and its matrix is of the exact tangent or of the projected one.
            for (auto &f : r.functions) cases.push_back(b.make(is_stored(f) || f == "bsr_psd" ? create(r) : op, r.name, f));
        }

        // The result of one call, against the first operator with the function, and the number of calls per round.
        for (auto &c : cases) {
            if (c.status != SFEM_SUCCESS) continue;
            b.time(c, 1);
            b.clear(c);
            const double once = b.time(c, 1);
            c.repeat          = std::max(1, std::min(1000000, int(std::ceil(min_time / std::max(once, 1e-7)))));
            if (c.status != SFEM_SUCCESS || !c.out) continue;
            for (auto &reference : cases) {
                if (&reference == &c || reference.status != SFEM_SUCCESS || !reference.out) continue;
                if (reference.function != c.function && !(reference.function == "apply" && starts_with(c.function, "stored_apply_")))
                    continue;
                if (&reference < &c) c.difference = relative_difference(reference.out, c.out);
                break;
            }
        }

        for (int r = 0; r < rounds; ++r) {
            for (auto &c : cases) {
                if (c.status == SFEM_SUCCESS) c.seconds.push_back(b.time(c, c.repeat));
            }
        }

        int threads = 1;
#ifdef _OPENMP
        threads = omp_get_max_threads();
#endif
        const char *const header =
                "commit,machine,space,threads,real_bits,scalar_bits,element,level,geometry,distort,layout,operator,function,elements,dofs,"
                "rounds,seconds_median,seconds_min,mdof_per_s,difference\n";
        FILE *csv = nullptr;
        if (!file.empty()) {
            csv = std::fopen(file.c_str(), "a");
            if (!csv) SFEM_ERROR("could not open %s\n", file.c_str());
            std::fseek(csv, 0, SEEK_END);
            if (std::ftell(csv) == 0) std::fputs(header, csv);
        }
        std::fputs(header, stdout);
        for (auto &c : cases) {
            const bool   ok   = c.status == SFEM_SUCCESS;
            const double time = ok ? median(c.seconds) : -1;
            char         row[1024];
            std::snprintf(row,
                          sizeof(row),
                          "%s,%s,%s,%d,%d,%d,%s,%d,%s,%g,%s,%s,%s,%td,%td,%d,%.6g,%.6g,%.5g,%.2g\n",
                          Env::read_string("SFEM_BENCH_COMMIT", "").c_str(),
                          Env::read_string("SFEM_BENCH_MACHINE", "").c_str(),
                          b.es == sfem::EXECUTION_SPACE_DEVICE ? "device" : "host",
                          threads,
                          int(8 * sizeof(real_t)),
                          int(8 * sizeof(scalar_t)),
                          element.c_str(),
                          level > 1 ? level : 1,
                          geometry.c_str(),
                          double(Env::read("SFEM_BENCH_DISTORT", real_t(0))),
                          layout.c_str(),
                          c.op.c_str(),
                          c.function.c_str(),
                          mesh->n_elements(),
                          b.n,
                          ok ? rounds : 0,
                          time,
                          ok ? *std::min_element(c.seconds.begin(), c.seconds.end()) : -1,
                          ok ? 1e-6 * double(b.n) / time : -1,
                          c.difference);
            std::fputs(row, stdout);
            if (csv) std::fputs(row, csv);
        }
        if (csv) std::fclose(csv);
    }
    return SFEM_SUCCESS;
}
