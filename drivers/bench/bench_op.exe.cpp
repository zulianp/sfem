#include <memory>
#include "smesh_base.hpp"
#include "sfem_Function.hpp"

#include "matrixio_array.h"
#include "sfem_CRS.hpp"
#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

#include "sfem_API.hpp"
#include "smesh_env.hpp"
// #include "sfem_P1toP2.hpp"

#include "smesh_mesh_reorder.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_Function_incore_cuda.hpp"
#include "sfem_BLAS_cuda.hpp"
#include "sfem_solver_cuda.hpp"
#endif

#include <vector>

typedef struct OpDesc {
    std::string name;
    std::string type;
    int         block_size;
    int         rows{0}, cols{0};  // 0: not measured
    double      elapsed;
    double      throughput;
    double      bandwidth;
    double      setup;

    template <class Op, class X, class Y>
    void measure(Op op, X x, Y y, int repeat) {
        // Warm-up
        for (int i = 0; i < 2; i++) {
            op->apply(x, y);
        }

        sfem::device_synchronize();

        double start = smesh::time_seconds();

        for (int r = 0; r < repeat; r++) {
            op->apply(x, y);
        }

        sfem::device_synchronize();
        double stop = smesh::time_seconds();
        rows        = op->rows();
        cols        = op->cols();
        elapsed     = (stop - start) / repeat;
        throughput  = 1e-6 * op->rows() / elapsed;
        bandwidth   = 1e-6 * (op->rows() + op->cols()) / elapsed;
    }

    static const char *header() {
        return "Operation                 Type           Time [s]    Rate [MDOF/s]    BW [MDOF/s]    Setup [s]    Dimensions\n"
               "-----------------------   ------------   ---------   -------------    -----------    ---------    ------------\n";
    }

    void print(std::ostream &os) {
        char buf[256];
        snprintf(buf,
                 sizeof(buf),
                 "%-23s   %-12s   %9.3e   %13.3f    %11.3f    %9.3e    (%d, %d)\n",
                 name.c_str(),
                 type.c_str(),
                 elapsed,
                 throughput,
                 bandwidth,
                 setup,
                 rows,
                 cols);
        os << buf;
    }

} OpDesc_t;

void add_matrix_free_scalar_ops(smesh::ElemType                 element_type,
                                const bool                      semi_structured,
                                const enum sfem::ExecutionSpace es,
                                std::vector<OpDesc_t>          &ops) {
    ops.push_back({.name = "Laplacian", .type = sfem::op_type::MATRIX_FREE, .block_size = 1});

    if (semi_structured) {
        ops.push_back({.name = "em:Laplacian", .type = sfem::op_type::MATRIX_FREE, .block_size = 1});
        if (es == sfem::EXECUTION_SPACE_DEVICE) {
            ops.push_back({.name = "EMWarpOp", .type = sfem::op_type::MATRIX_FREE, .block_size = 1});
        }
    } else {
        if (es == sfem::EXECUTION_SPACE_HOST) {
            ops.push_back({.name = "PackedLaplacian", .type = sfem::op_type::MATRIX_FREE, .block_size = 1});
        }
    }

    if (es == sfem::EXECUTION_SPACE_HOST && element_type == smesh::HEX8 && !semi_structured) {
        ops.push_back({.name = "Mass", .type = sfem::op_type::MATRIX_FREE, .block_size = 1});
    }
}

void add_matrix_based_scalar_ops(smesh::ElemType                 /*element_type*/,
                                 const bool                      semi_structured,
                                 const enum sfem::ExecutionSpace /*es*/,
                                 std::vector<OpDesc_t>          &ops) {
    if (!semi_structured) {
        ops.push_back({.name = "Laplacian", .type = sfem::op_type::CRS, .block_size = 1});
        // ops.push_back({.name = "Laplacian", .type = SPLITCRS, .block_size = 1});
        ops.push_back({.name = "Laplacian", .type = sfem::op_type::ALIGNEDCRS, .block_size = 1});
        ops.push_back({.name = "Laplacian", .type = sfem::op_type::SPLITDACRS, .block_size = 1});
        ops.push_back({.name = "Laplacian", .type = sfem::op_type::SELL, .block_size = 1});
    }
}

void add_matrix_free_vector_ops(const int                       dim,
                                smesh::ElemType                 element_type,
                                const bool                      semi_structured,
                                const enum sfem::ExecutionSpace es,
                                std::vector<OpDesc_t>          &ops) {
    ops.push_back({.name = "LinearElasticity", .type = sfem::op_type::MATRIX_FREE, .block_size = dim});

    if (semi_structured) {
        ops.push_back({.name = "em:LinearElasticity", .type = sfem::op_type::MATRIX_FREE, .block_size = dim});
        if (es == sfem::EXECUTION_SPACE_DEVICE) {
            ops.push_back({.name = "EMMultiVectorWarpOp", .type = sfem::op_type::MATRIX_FREE, .block_size = dim});
        }
    }

    if (es == sfem::EXECUTION_SPACE_HOST) {
        // if ((element_type == smesh::TET4 && !semi_structured) || element_type == smesh::HEX8) {
        ops.push_back({.name = "NeoHookeanOgden", .type = sfem::op_type::MATRIX_FREE, .block_size = dim});
        // }

        if (!semi_structured && (element_type == smesh::HEX8 || element_type == smesh::TET10)) {
            ops.push_back({.name = "NeoHookeanOgdenPacked", .type = sfem::op_type::MATRIX_FREE, .block_size = dim});
        }

        if ((!semi_structured && element_type == smesh::HEX8) || element_type == smesh::TET10 || element_type == smesh::TET4 ||
            element_type == smesh::QUAD4 || element_type == smesh::TRI3) {
            ops.push_back({.name = "GeneratedNeoHookeanOgden", .type = sfem::op_type::MATRIX_FREE, .block_size = dim});
        }
    }
}

void add_matrix_based_vector_ops(const int                       dim,
                                 smesh::ElemType                 element_type,
                                 const bool                      semi_structured,
                                 const enum sfem::ExecutionSpace /*es*/,
                                 std::vector<OpDesc_t>          &ops) {
    if (element_type == smesh::TET10 || semi_structured) return;
    ops.push_back({.name = "LinearElasticity", .type = sfem::op_type::BSR, .block_size = dim});

    if (element_type == smesh::HEX8) {
        ops.push_back({.name = "NeoHookeanOgden", .type = sfem::op_type::BSR, .block_size = dim});
    }
}

//: One operator named at run time, so an assembly this list does not carry can
//: still be timed here rather than in a benchmark of its own.  `setup` is the
//: assembly: `create_linear_operator` builds the matrix, and for a matrix type
//: that is the element kernel plus the scatter.  The viscoelastic operator is
//: the case this exists for -- its tangent kernel is generated for the combined
//: residual unit, which no entry above names.
void add_named_op(const int dim, std::vector<OpDesc_t> &ops) {
    const std::string name = smesh::Env::read("SFEM_EXTRA_OP", std::string(""));
    if (name.empty()) return;
    ops.push_back({.name       = name,
                   .type       = smesh::Env::read("SFEM_EXTRA_OP_TYPE", std::string(sfem::op_type::BSR)),
                   .block_size = smesh::Env::read("SFEM_EXTRA_OP_BLOCK_SIZE", dim)});
}

//: The fields to hand every operator before it is measured, as a comma
//: separated list -- `SFEM_EXTRA_OP_FIELDS=previous` for the viscoelastic one.
std::vector<std::string> named_fields() {
    const std::string spec = smesh::Env::read("SFEM_EXTRA_OP_FIELDS", std::string(""));
    std::vector<std::string> names;
    std::string              name;
    for (const char c : spec) {
        if (c == ',') {
            if (!name.empty()) names.push_back(name);
            name.clear();
            continue;
        }
        name.push_back(c);
    }
    if (!name.empty()) names.push_back(name);
    return names;
}

int main(int argc, char *argv[]) {
    sfem::Context context(argc, argv);
    {
        auto comm = context.communicator();

        if (comm->size() > 1) {
            SFEM_ERROR("Parallel execution not supported!\n");
        }

        int SFEM_BASE_RESOLUTION      = smesh::Env::read("SFEM_BASE_RESOLUTION", 50);
        int SFEM_ELEMENT_REFINE_LEVEL = smesh::Env::read("SFEM_ELEMENT_REFINE_LEVEL", 0);
        int SFEM_REPEAT               = smesh::Env::read("SFEM_REPEAT", 5);

        auto es = sfem::EXECUTION_SPACE_HOST;

        const char *SFEM_EXECUTION_SPACE{nullptr};
        SFEM_READ_ENV(SFEM_EXECUTION_SPACE, );
        if (SFEM_EXECUTION_SPACE) {
            es = smesh::execution_space_from_string(SFEM_EXECUTION_SPACE);
        }

        std::string                 path = smesh::Env::read_string("SFEM_MESH", "");
        std::shared_ptr<sfem::Mesh> m;

        if (!path.empty()) {
            m = sfem::Mesh::create_from_file(comm, smesh::Path(path.c_str()));
        } else {
            auto SFEM_ELEM_TYPE = smesh::type_from_string(smesh::Env::read_string("SFEM_ELEM_TYPE", "HEX8").c_str());

            m = sfem::Mesh::create_cube(comm,
                                        static_cast<smesh::ElemType>(SFEM_ELEM_TYPE),
                                        SFEM_BASE_RESOLUTION,
                                        SFEM_BASE_RESOLUTION,
                                        SFEM_BASE_RESOLUTION,
                                        0,
                                        0,
                                        0,
                                        1,
                                        1,
                                        1);
        }

        if (smesh::Env::read("SFEM_PROMOTE_TO_P2", false)) {
            m = smesh::promote_to(smesh::TET10, m);
        }

        if (smesh::Env::read("SFEM_USE_SFC", false)) {
            auto sfc = smesh::SFC::create_from_env();
            sfc->reorder(*m);
        }

        printf("element_type %s\n", type_to_string(m->element_type(0)));

        std::vector<OpDesc_t>                            ops;
        std::shared_ptr<sfem::Mesh>                      ssmesh;
        std::shared_ptr<sfem::FunctionSpace::PackedMesh> packed_mesh;

        ptrdiff_t nnodes = m->n_nodes();
        if (SFEM_ELEMENT_REFINE_LEVEL > 1) {
            ssmesh = smesh::to_semistructured(SFEM_ELEMENT_REFINE_LEVEL, m, true, false);
            nnodes = ssmesh->n_nodes();
        } else if (smesh::Env::read("SFEM_USE_PACKED", true)) {
            // On by default, because packed is the layout that decides.  The
            // switch exists so the standard layout can be measured beside it
            // in the same job: a number for one layout alone is not a result,
            // and there was no way to ask for the other one.
            packed_mesh = sfem::FunctionSpace::PackedMesh::create(m, {}, true);
        }

        int dim = m->spatial_dimension();
        add_matrix_free_scalar_ops(m->element_type(0), SFEM_ELEMENT_REFINE_LEVEL > 1, es, ops);
        add_matrix_free_vector_ops(dim, m->element_type(0), SFEM_ELEMENT_REFINE_LEVEL > 1, es, ops);

        if (nnodes <= smesh::Env::read("SFEM_MAX_NODES_MATRIX", 27270901)) {
            double start = smesh::time_seconds();
            m->node_to_node_graph();
            double stop = smesh::time_seconds();
            printf("CRS Graph creation %g [s]\n", (stop - start));
            add_matrix_based_scalar_ops(m->element_type(0), SFEM_ELEMENT_REFINE_LEVEL > 1, es, ops);
        } else {
            fprintf(stderr, "[Warning]Skipping CRS ops for large meshes #nodes %ld #dim %d\n", (long)nnodes, dim);
        }

        if (nnodes <= smesh::Env::read("SFEM_MAX_NODES_BLOCK_MATRIX", 1030301)) {
            add_matrix_based_vector_ops(dim, m->element_type(0), SFEM_ELEMENT_REFINE_LEVEL > 1, es, ops);
        } else {
            fprintf(stderr, "[Warning] Skipping BSR ops for large meshes #nodes %ld #dim %d\n", (long)nnodes, dim);
        }

        add_named_op(dim, ops);

        for (auto &op_desc : ops) {
            std::shared_ptr<sfem::FunctionSpace> fs;
            if (ssmesh) {
                fs = sfem::FunctionSpace::create(ssmesh, op_desc.block_size);
            } else if (packed_mesh) {
                fs = sfem::FunctionSpace::create(packed_mesh, op_desc.block_size);
            } else {
                fs = sfem::FunctionSpace::create(m, op_desc.block_size);
            }

            auto f = sfem::Function::create(fs);

            auto op = sfem::create_op(fs, op_desc.name.c_str(), es);
            if (!op) {
                SFEM_ERROR("Failed to create op %s for execution_space=%s block_size=%d\n",
                           op_desc.name.c_str(),
                           es == sfem::EXECUTION_SPACE_DEVICE ? "device" : "host",
                           op_desc.block_size);
                return SFEM_FAILURE;
            }

            int err = op->initialize();
            if (err != SFEM_SUCCESS) {
                SFEM_ERROR("Failed to initialize op %s\n", op_desc.name.c_str());
                return err;
            }

            // The fields an operator needs before it can be asked for anything.
            // A history-carrying operator -- the viscoelastic one -- refuses to
            // assemble without a previous state, and the names come from the
            // caller rather than from a test on the operator's own name, which
            // would be this benchmark deciding what an operator is.
            // `SFEM_EXTRA_OP_FIELD_ELEMENT_TENSOR=1`: each field is a 3x3 identity per element (an
            // active strain), not a nodal vector of zeros.
            std::vector<std::shared_ptr<sfem::Buffer<real_t>>> extra_fields;
            const bool element_tensor_fields = smesh::Env::read("SFEM_EXTRA_OP_FIELD_ELEMENT_TENSOR", false);
            for (const auto &field : named_fields()) {
                if (element_tensor_fields) {
                    const ptrdiff_t ne = fs->mesh()->n_elements();
                    auto            Fa = sfem::create_host_buffer<real_t>(9 * ne);
                    for (ptrdiff_t e = 0; e < ne; ++e) {
                        for (int k = 0; k < 9; ++k) Fa->data()[e * 9 + k] = (k % 4 == 0) ? real_t(1) : real_t(0);
                    }
                    extra_fields.push_back(Fa);
                } else {
                    extra_fields.push_back(sfem::create_buffer<real_t>(op->n_dofs_domain(), es));
                }
                op->set_field(field.c_str(), extra_fields.back(), 0);
            }

            f->add_operator(op);

            auto x      = sfem::create_buffer<real_t>(op->n_dofs_domain(), es);
            auto input  = sfem::create_buffer<real_t>(op->n_dofs_domain(), es);
            auto output = sfem::create_buffer<real_t>(op->n_dofs_image(), es);

            double start = smesh::time_seconds();
            f->update(x->data());
            //: The partially assembled tangent belongs to the linearization, so
            //: `create_linear_operator` does not build it -- a Newton step calls
            //: `inexact_update` once and applies the operator for every Krylov
            //: iteration.  A benchmark is that caller here, and without this the
            //: first apply aborts with "requires inexact_update first".  It is
            //: inside the timed region because it is what the Newton step pays.
            if (op_desc.type == sfem::op_type::INEXACT && f->inexact_supported()) {
                f->inexact_update(x->data());
            }
            auto   linear_op = sfem::create_linear_operator(op_desc.type, f, x, es);
            double stop      = smesh::time_seconds();
            op_desc.setup    = stop - start;
            if (!linear_op) {
                fprintf(stderr, "[Warning] Skipping %s in format %s\n", op_desc.name.c_str(), op_desc.type.c_str());
                continue;
            }

            op_desc.measure(linear_op, input->data(), output->data(), SFEM_REPEAT);
        }

        std::cout << "#elements " << m->n_elements() << "\n";
        std::cout << "#nodes " << m->n_nodes() << "\n";
        std::cout << OpDesc_t::header();
        for (auto &op_desc : ops) {
            if (op_desc.rows) op_desc.print(std::cout);
        }
    }

    return SFEM_SUCCESS;
}
