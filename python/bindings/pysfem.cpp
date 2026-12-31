#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <initializer_list>
#include <mutex>
#include <memory>
#include <stdexcept>
#include <type_traits>

#include "sfem_Function.hpp"
#include "sfem_base.hpp"

#ifdef SFEM_ENABLE_MPI
#include <mpi.h>
#endif

#include "sfem_Chebyshev3.hpp"
#include "sfem_Multigrid.hpp"
#include "sfem_bcgs.hpp"
#include "sfem_cg.hpp"
#include "sfem_mprgp.hpp"

#include "sfem_API.hpp"
#include "sfem_MultiDomainOp.hpp"
#include "sfem_Multigrid.hpp"
#include "sfem_SSMultigrid.hpp"
#include "sfem_ShiftedPenalty.hpp"
#include "sfem_ShiftedPenaltyMultigrid.hpp"

// Add missing includes
#include "openmp/sfem_BLAS_openmp.hpp"
#include "sfem_Input.hpp"
#include "sfem_ssmgc.hpp"
#include "sfem_tpl_blas.hpp"
#include "smesh_grid.hpp"
#include "smesh_path.hpp"
#include "smesh_semistructured.hpp"

namespace nb = nanobind;

void SFEM_init() {
#ifdef SFEM_ENABLE_MPI
    char   name[] = "SFEM_init";
    char **argv   = (char **)malloc(sizeof(char *));
    argv[0]       = name;
    int argc      = 1;

    MPI_Init(&argc, (char ***)&argv);

    free(argv);
#endif
}

void SFEM_finalize() {
#ifdef SFEM_ENABLE_MPI
    MPI_Finalize();
#endif
}

template <typename T>
static nb::ndarray<nb::numpy, T> numpy_view_owned(const std::shared_ptr<sfem::Buffer<T>> &buf) {
    auto       *holder = new std::shared_ptr<sfem::Buffer<T>>(buf);
    nb::capsule owner(holder, [](void *p) noexcept { delete static_cast<std::shared_ptr<sfem::Buffer<T>> *>(p); });
    return nb::ndarray<nb::numpy, T>(buf->data(), {(size_t)buf->size()}, owner);
}

template <typename T, typename Owner>
static nb::ndarray<nb::numpy, T> numpy_view_ptr(T *ptr, std::initializer_list<size_t> shape, const std::shared_ptr<Owner> &keep) {
    auto       *holder = new std::shared_ptr<Owner>(keep);
    nb::capsule owner(holder, [](void *p) noexcept { delete static_cast<std::shared_ptr<Owner> *>(p); });
    return nb::ndarray<nb::numpy, T>(ptr, shape, owner);
}

template <typename T, typename Owner>
static nb::ndarray<nb::numpy, T> numpy_view_ptr(T *ptr, size_t n, const std::shared_ptr<Owner> &keep) {
    return numpy_view_ptr(ptr, std::initializer_list<size_t>{n}, keep);
}

// numpy reads host memory only.
static void require_host(const sfem::BSRTangent &tangent) {
    if (tangent.execution_space() != sfem::EXECUTION_SPACE_HOST) {
        throw std::runtime_error("BSRTangent: its arrays are in device memory");
    }
}

// A Python function the library evaluates inside OpenMP loops (sideset selectors, SDFs): run() releases
// the GIL around the loop and each call() takes it; the first Python error is kept and raised after
// the loop, since an exception cannot leave an OpenMP region.
class PythonCallsInParallel {
public:
    template <typename R, typename F>
    R call(F &&f, const R on_error) {
        nb::gil_scoped_acquire gil;
        try {
            return f();
        } catch (nb::python_error &e) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!error_) error_ = std::make_unique<nb::python_error>(std::move(e));
            return on_error;
        }
    }

    template <typename F>
    auto run(F &&loop) {
        auto ret = [&] {
            nb::gil_scoped_release release;
            return loop();
        }();
        if (error_) throw std::move(*error_);
        return ret;
    }

private:
    std::mutex                        mutex_;
    std::unique_ptr<nb::python_error> error_;
};

template <typename T>
static std::shared_ptr<sfem::Buffer<T>> view_of_numpy(nb::ndarray<nb::numpy, T, nb::c_contig> array) {
    auto keep_alive = std::make_shared<nb::ndarray<nb::numpy, T, nb::c_contig>>(array);
    return sfem::Buffer<T>::own(array.size(), array.data(), [keep_alive](void *) {}, sfem::MEMORY_SPACE_HOST);
}

NB_MODULE(pysfem, m) {
    using namespace sfem;

    using Grid_t                    = smesh::Grid<geom_t>;
    using MatrixFreeLinearSolver_t  = sfem::MatrixFreeLinearSolver<real_t>;
    using Operator_t                = sfem::Operator<real_t>;
    using Multigrid_t               = sfem::Multigrid<real_t>;
    using ShiftedPenalty_t          = sfem::ShiftedPenalty<real_t>;
    using ShiftedPenaltyMultigrid_t = sfem::ShiftedPenaltyMultigrid<real_t>;
    using ConjugateGradient_t       = sfem::ConjugateGradient<real_t>;
    using BiCGStab_t                = sfem::BiCGStab<real_t>;
    using Chebyshev3_t              = sfem::Chebyshev3<real_t>;
    using MPRGP_t                   = sfem::MPRGP<real_t>;
    using IdxBuffer2D               = sfem::Buffer<idx_t *>;
    using SSMGC_t                   = sfem::SSMGC<real_t>;

    m.def("init", &SFEM_init);

    // Paths are passed as Python strings.
    nb::class_<smesh::Path>(m, "Path")
            .def(nb::init_implicit<std::string>())
            .def("__str__", [](const smesh::Path &path) { return path.to_string(); });
    m.def("finalize", &SFEM_finalize);

    nb::enum_<ExecutionSpace>(m, "ExecutionSpace")
            .value("EXECUTION_SPACE_HOST", EXECUTION_SPACE_HOST)
            .value("EXECUTION_SPACE_DEVICE", EXECUTION_SPACE_DEVICE)
            .value("EXECUTION_SPACE_INVALID", EXECUTION_SPACE_INVALID)
            .export_values();

    // Where the library takes an execution context, Python passes the execution space (default stream).
    nb::class_<ExecutionContext>(m, "ExecutionContext")
            .def(nb::init_implicit<smesh::ExecutionSpace>())
            .def("space", &ExecutionContext::space);

    nb::enum_<MemorySpace>(m, "MemorySpace")
            .value("MEMORY_SPACE_HOST", MEMORY_SPACE_HOST)
            .value("MEMORY_SPACE_DEVICE", MEMORY_SPACE_DEVICE)
            .value("MEMORY_SPACE_INVALID", MEMORY_SPACE_INVALID)
            .export_values();

    // Add Grid class bindings with wrapper functions
    nb::class_<Grid_t>(m, "Grid")
            .def_static("create_from_file",
                        [](const std::string &path) {
                            return Grid_t::create_from_file(sfem::Communicator::world(), path);
                        })
            .def_static("create",
                        [](const ptrdiff_t nx,
                           const ptrdiff_t ny,
                           const ptrdiff_t nz,
                           const geom_t    xmin,
                           const geom_t    ymin,
                           const geom_t    zmin,
                           const geom_t    xmax,
                           const geom_t    ymax,
                           const geom_t    zmax) {
                            return Grid_t::create(
                                    sfem::Communicator::world(), nx, ny, nz, xmin, ymin, zmin, xmax, ymax, zmax);
                 })
            .def("to_file", &Grid_t::to_file)
            .def("extent", &Grid_t::extent)
            .def("size", &Grid_t::size)
            .def("spatial_dimension", &Grid_t::spatial_dimension)
            .def("block_size", &Grid_t::block_size)
            .def("buffer", &Grid_t::buffer)
            .def("data", &Grid_t::data);

    // Add Sideset class bindings with wrapper functions
    nb::class_<Buffer<int16_t>>(m, "Int16Buffer")
            .def("size", &Buffer<int16_t>::size)
            .def("data", [](nb::object self) {
                auto &buf = nb::cast<Buffer<int16_t> &>(self);
                return nb::ndarray<nb::numpy, int16_t>(buf.data(), {(size_t)buf.size()}, self);
            });

    nb::class_<Sideset>(m, "Sideset")
            .def_static("create_from_file",
                        [](const std::string &path) {
                            return Sideset::create_from_file(sfem::Communicator::world(), smesh::Path(path));
                        })
            .def_static("create",
                        [](const std::shared_ptr<Buffer<element_idx_t>> &parent, const std::shared_ptr<Buffer<int16_t>> &lfi) {
                            return Sideset::create(sfem::Communicator::world(), parent, lfi);
                        })
            .def_static("create_from_selector",
                        [](const std::shared_ptr<Mesh> &mesh, nb::callable selector, const std::vector<std::string> &block_names) {
                            PythonCallsInParallel calls;
                            auto cpp_selector = [&](geom_t x, geom_t y, geom_t z) -> bool {
                                return calls.call(
                                        [&] {
                                            nb::object result = selector(x, y, z);
                                            const int  truth  = PyObject_IsTrue(result.ptr());
                                            if (truth < 0) throw nb::python_error();
                                            return truth != 0;
                                        },
                                        false);
                            };
                            return calls.run([&] { return Sideset::create_from_selector(mesh, cpp_selector, block_names); });
                        },
                        nb::arg("mesh"),
                        nb::arg("selector"),
                        nb::arg("block_names") = std::vector<std::string>{})
            .def("size", &Sideset::size)
            .def("node_indices",
                 [](const std::shared_ptr<Sideset> &sideset, const std::shared_ptr<FunctionSpace> &fs) {
                     return create_nodeset_from_sideset(fs->mesh(), sideset);
                 })
            .def("parent", &Sideset::parent)
            .def("lfi", &Sideset::lfi)
            .def("block_id", &Sideset::block_id);

    // Add Input class binding
    nb::class_<Input>(m, "Input");

    // get(key, default): the value of the key, read as the type of the default, or the default itself.
    auto yaml_get = [](YAMLNoIndent &yaml, const std::string &key, auto value) {
        yaml.get(key, value);
        return value;
    };
    nb::class_<YAMLNoIndent, Input>(m, "YAMLNoIndent")
            .def_static("create_from_file", &YAMLNoIndent::create_from_file)
            .def("parse", [](YAMLNoIndent &yaml, const std::string &input) { return yaml.parse(input); })
            .def("get", [=](YAMLNoIndent &yaml, const std::string &key, const bool value) { return yaml_get(yaml, key, value); })
            .def("get", [=](YAMLNoIndent &yaml, const std::string &key, const ptrdiff_t value) { return yaml_get(yaml, key, value); })
            .def("get", [=](YAMLNoIndent &yaml, const std::string &key, const double value) { return yaml_get(yaml, key, value); })
            .def("get", [=](YAMLNoIndent &yaml, const std::string &key, const std::string &value) { return yaml_get(yaml, key, value); })
            .def("key_exists", &YAMLNoIndent::key_exists);

    // Add create_ssmgc function bindings
    m.def("create_ssmgc",
          [](const std::shared_ptr<Function> &f, const std::shared_ptr<ContactConditions> &contact_conds)
                  -> std::shared_ptr<SSMGC_t> { return sfem::create_ssmgc(f, contact_conds, nullptr); });

    m.def("create_ssmgc",
          [](const std::shared_ptr<Function>          &f,
             const std::shared_ptr<ContactConditions> &contact_conds,
             const std::shared_ptr<Input> &in) -> std::shared_ptr<SSMGC_t> { return sfem::create_ssmgc(f, contact_conds, in); });

    // Add create_dirichlet_conditions function binding
    m.def("create_dirichlet_conditions",
          [](const std::shared_ptr<FunctionSpace> &space,
             nb::list                              conditions_list,
             const enum ExecutionSpace             es) -> std::shared_ptr<Constraint> {
              std::vector<DirichletConditions::Condition> conditions;
              for (size_t i = 0; i < conditions_list.size(); i++) {
                  conditions.push_back(nb::cast<DirichletConditions::Condition>(conditions_list[i]));
              }
              return sfem::create_dirichlet_conditions(space, conditions, es);
          });

    // Add create_shifted_penalty function bindings
    m.def("create_shifted_penalty",
          [](const std::shared_ptr<Function> &f, const std::shared_ptr<ContactConditions> &contact_conds)
                  -> std::shared_ptr<ShiftedPenalty_t> { return sfem::create_shifted_penalty(f, contact_conds, nullptr); });

    m.def("create_shifted_penalty",
          [](const std::shared_ptr<Function>          &f,
             const std::shared_ptr<ContactConditions> &contact_conds,
             const std::shared_ptr<Input>             &in) -> std::shared_ptr<ShiftedPenalty_t> {
              return sfem::create_shifted_penalty(f, contact_conds, in);
          });

    // Add BLAS class binding
    nb::class_<BLAS<real_t>>(m, "BLAS")
            .def("good", &BLAS<real_t>::good)
            .def("zeros",
                 [](BLAS<real_t> &blas, std::shared_ptr<sfem::Buffer<real_t>> x) { blas.zeros(x->size(), x->data()); })
            .def("values", [](BLAS<real_t> &blas, const real_t value, std::shared_ptr<sfem::Buffer<real_t>> x) {
                blas.values(x->size(), value, x->data());
            });

    // Add blas function binding
    m.def("blas", [](const enum ExecutionSpace es) -> std::shared_ptr<BLAS<real_t>> { return sfem::blas<real_t>(es); });

    auto mesh_read = [](const std::string &path) {
        auto mesh = std::make_shared<Mesh>(sfem::Communicator::world());
        mesh->read(smesh::Path(path));
        return mesh;
    };

    nb::class_<Mesh>(m, "Mesh")  //
            .def(nb::init<>())
            .def("read_into", [](Mesh &self, const std::string &path) { return self.read(smesh::Path(path)); })
            .def_static("read", mesh_read)
            .def_static("from_file", mesh_read)
            .def("write", [](const Mesh &self, const std::string &path) { return self.write(smesh::Path(path)); })
            .def("n_nodes", &Mesh::n_nodes)
            .def("n_elements", [](const Mesh &self) { return self.n_elements(); })
            .def("n_elements", [](const Mesh &self, int block) { return self.n_elements(block); })
            .def("n_blocks", &Mesh::n_blocks)
            .def("n_nodes_per_element",
                 [](const Mesh &self, int block) { return self.n_nodes_per_element(block); },
                 nb::arg("block") = 0)
            .def("element_type",
                 [](const Mesh &self, int block) { return static_cast<int>(self.element_type(block)); },
                 nb::arg("block") = 0)
            .def("convert_to_macro_element_mesh", &Mesh::convert_to_macro_element_mesh)
            .def("spatial_dimension", &Mesh::spatial_dimension);

    m.def("mesh_connectivity_from_file", [](const char *folder) -> std::shared_ptr<IdxBuffer2D> {
        return sfem::mesh_connectivity_from_file(sfem::Communicator::world(), folder);
    });

    nb::class_<IdxBuffer2D>(m, "IdxBuffer2D");
    nb::class_<sfem::Buffer<int>>(m, "Buffer<int>")
            .def(nb::init<>())
            .def("data", [](const std::shared_ptr<sfem::Buffer<int>> &b) { return numpy_view_owned(b); })
            .def("size", &sfem::Buffer<int>::size);
    nb::class_<sfem::Buffer<long>>(m, "Buffer<long>")
            .def(nb::init<>())
            .def("data", [](const std::shared_ptr<sfem::Buffer<long>> &b) { return numpy_view_owned(b); })
            .def("size", &sfem::Buffer<long>::size);
    nb::class_<sfem::Buffer<float>>(m, "Buffer<float>")
            .def(nb::init<>())
            .def("data", [](const std::shared_ptr<sfem::Buffer<float>> &b) { return numpy_view_owned(b); })
            .def("size", &sfem::Buffer<float>::size);
    nb::class_<sfem::Buffer<double>>(m, "Buffer<double>")
            .def(nb::init<>())
            .def("data", [](const std::shared_ptr<sfem::Buffer<double>> &b) { return numpy_view_owned(b); })
            .def("size", &sfem::Buffer<double>::size);

    m.def("len", [](const std::shared_ptr<sfem::Buffer<int>> &b) -> size_t { return b->size(); });

    m.def("len", [](const std::shared_ptr<sfem::Buffer<double>> &b) -> size_t { return b->size(); });

    m.def("create_real_buffer",
          [](const ptrdiff_t n) -> std::shared_ptr<sfem::Buffer<real_t>> { return sfem::create_host_buffer<real_t>(n); });
    m.def("create_idx_buffer",
          [](const ptrdiff_t n) -> std::shared_ptr<sfem::Buffer<idx_t>> { return sfem::create_host_buffer<idx_t>(n); });

    m.def("numpy_view", [](const std::shared_ptr<sfem::Buffer<int16_t>> &b) { return numpy_view_owned(b); });
    m.def("numpy_view", [](const std::shared_ptr<sfem::Buffer<int>> &b) { return numpy_view_owned(b); });
    m.def("numpy_view", [](const std::shared_ptr<sfem::Buffer<long>> &b) { return numpy_view_owned(b); });
    m.def("numpy_view", [](const std::shared_ptr<sfem::Buffer<double>> &b) { return numpy_view_owned(b); });
    m.def("numpy_view", [](const std::shared_ptr<sfem::Buffer<float>> &b) { return numpy_view_owned(b); });

    // A Buffer over a numpy array, in place: the library reads and writes the array itself, and the
    // Buffer keeps it alive (an operator may hold the Buffer, e.g. diag). The array must already be
    // contiguous and of the type: a converted copy would take the library's writes instead.
    m.def("view", &view_of_numpy<float>, nb::arg("array").noconvert());
    m.def("view", &view_of_numpy<double>, nb::arg("array").noconvert());
    m.def("view", &view_of_numpy<int>, nb::arg("array").noconvert());
    m.def("view", &view_of_numpy<long>, nb::arg("array").noconvert());

    // A mesh from numpy arrays: the elements as [nodes per element][elements] and the points as
    // [spatial dimension][nodes], the layout sfem.mesh's generators return.
    m.def("create_mesh",
          [](const char                                                     *elem_type_name,
             nb::ndarray<nb::numpy, const idx_t, nb::ndim<2>, nb::c_contig>  idx,
             nb::ndarray<nb::numpy, const geom_t, nb::ndim<2>, nb::c_contig> p) -> std::shared_ptr<Mesh> {
              const smesh::ElemType element_type = type_from_string(elem_type_name);
              const int             nnxe         = (int)idx.shape(0);
              const ptrdiff_t       nelements    = (ptrdiff_t)idx.shape(1);
              const int             spatial_dim  = (int)p.shape(0);
              const ptrdiff_t       nnodes       = (ptrdiff_t)p.shape(1);

              if (nnxe != smesh::elem_num_nodes(element_type)) {
                  throw nb::value_error("create_mesh: the element array's rows are not the nodes of the element type");
              }

              auto elements = sfem::create_host_buffer<idx_t>(nnxe, nelements);
              auto points   = sfem::create_host_buffer<geom_t>(spatial_dim, nnodes);

              for (int d = 0; d < nnxe; d++) {
                  std::memcpy(elements->data()[d], idx.data() + d * nelements, nelements * sizeof(idx_t));
              }

              for (int d = 0; d < spatial_dim; d++) {
                  std::memcpy(points->data()[d], p.data() + d * nnodes, nnodes * sizeof(geom_t));
              }

              return std::make_shared<Mesh>(sfem::Communicator::world(), element_type, elements, points);
          });

    m.def("points", [](std::shared_ptr<Mesh> &mesh, int coord) -> nb::ndarray<nb::numpy, geom_t> {
        return numpy_view_ptr(mesh->points()->data()[coord], (size_t)mesh->n_nodes(), mesh);
    });
    m.def("elements",
          [](std::shared_ptr<Mesh> &mesh, int local_node, int block = 0) -> nb::ndarray<nb::numpy, idx_t> {
              return numpy_view_ptr(
                      mesh->elements(block)->data()[local_node], (size_t)mesh->n_elements(block), mesh);
          },
          nb::arg("mesh"),
          nb::arg("local_node"),
          nb::arg("block") = 0);

    nb::class_<FunctionSpace>(m, "FunctionSpace")
            .def(nb::init<std::shared_ptr<Mesh>>())
            .def(nb::init<std::shared_ptr<Mesh>, const int>())
            .def("derefine", &FunctionSpace::derefine)
            .def("mesh", &FunctionSpace::mesh)
            .def("n_dofs", &FunctionSpace::n_dofs)
            .def("block_size", &FunctionSpace::block_size)
            .def("n_blocks", &FunctionSpace::n_blocks);

    m.def("create_derefined_crs_graph", [](const std::shared_ptr<FunctionSpace> &space) -> std::shared_ptr<CRSGraph> {
        return sfem::create_derefined_crs_graph(*space);
    });

    m.def("create_edge_idx", [](const std::shared_ptr<CRSGraph> &crs_graph) -> std::shared_ptr<Buffer<idx_t>> {
        return sfem::create_edge_idx(*crs_graph);
    });

    m.def("create_hierarchical_restriction", &sfem::create_hierarchical_restriction);
    m.def("create_hierarchical_prolongation", &sfem::create_hierarchical_prolongation);

    nb::class_<Constraint>(m, "Constraint");
    nb::class_<Op>(m, "Op")
            .def("initialize", [](Op &self) { return self.initialize(std::vector<std::string>{}); })
            .def("initialize", [](Op &self, const std::vector<std::string> &block_names) { return self.initialize(block_names); })
            .def("set_value_in_block",
                 [](Op &self, const std::string &block_name, const std::string &var_name, const real_t value) {
                     self.set_value_in_block(block_name, var_name, value);
                 })
            .def("set_option", [](Op &self, const std::string &name, const bool val) { self.set_option(name, val); })
            .def("name", [](const Op &self) { return std::string(self.name()); });
    m.def("assume_affine_where_exact", [](const std::shared_ptr<Op> &op, const std::shared_ptr<FunctionSpace> &space) {
        return sfem::assume_affine_where_exact(*op, *space);
    });
    m.def("create_op",
          [](const std::shared_ptr<FunctionSpace> &space, const char *name, nb::handle es_handle) {
              if (es_handle.is_none() || !es_handle.is_valid()) {
                  return OpFactory::create(space, name, EXECUTION_SPACE_HOST);
              }
              auto es = nb::cast<ExecutionSpace>(es_handle);
              return sfem::create_op(space, name, es);
          },
          nb::arg("space"),
          nb::arg("name"),
          nb::arg("es") = nb::none());
    m.def("create_boundary_op",
          [](const std::shared_ptr<FunctionSpace> &space, const std::shared_ptr<Buffer<idx_t *>> &boundary_elements, const char *name) {
              return OpFactory::create_boundary(space, boundary_elements, name, EXECUTION_SPACE_HOST);
          });

    nb::class_<Output>(m, "Output")
            .def("set_output_dir", &Output::set_output_dir)
            .def("enable_AoS_to_SoA", &Output::enable_AoS_to_SoA)
            .def("write",
                 [](std::shared_ptr<Output> &out, const char *name, std::shared_ptr<sfem::Buffer<real_t>> x) {
                     out->write(name, x->data());
                 })
            .def("write_time_step", &Output::write_time_step);

    m.def("write_time_step",
          [](std::shared_ptr<Output> &out, const char *name, const real_t t, std::shared_ptr<sfem::Buffer<real_t>> x) {
              out->write_time_step(name, t, x->data());
          });

    m.def("write", [](std::shared_ptr<Output> &out, const char *name, std::shared_ptr<sfem::Buffer<real_t>> x) {
        out->write(name, x->data());
    });

    m.def("set_field",
          [](std::shared_ptr<Op> &op, const char *name, const int component, const std::shared_ptr<Buffer<real_t>> &v) {
              op->set_field(name, v, component);
          });

    m.def("hessian_diag", [](std::shared_ptr<Op> &op, std::shared_ptr<Buffer<real_t>> x, std::shared_ptr<Buffer<real_t>> d) {
        op->hessian_diag(x->data(), d->data());
    });

    m.def("hessian_diag",
          [](std::shared_ptr<Function> &fun, std::shared_ptr<Buffer<real_t>> x, std::shared_ptr<Buffer<real_t>> h) {
              fun->hessian_diag(x->data(), h->data());
          });

    m.def("apply",
          [](std::shared_ptr<Function>            &fun,
             std::shared_ptr<sfem::Buffer<real_t>> x,
             std::shared_ptr<sfem::Buffer<real_t>> h,
             std::shared_ptr<sfem::Buffer<real_t>> y) { fun->apply(x->data(), h->data(), y->data()); });

    m.def("hessian_crs",
          [](std::shared_ptr<Function>              fun,
             std::shared_ptr<sfem::Buffer<real_t>>  x,
             std::shared_ptr<sfem::Buffer<count_t>> rowptr,
             std::shared_ptr<sfem::Buffer<idx_t>>   colidx,
             std::shared_ptr<sfem::Buffer<real_t>>  values) {
              fun->hessian_crs(x->data(), rowptr->data(), colidx->data(), values->data());
          });

    m.def("crs_spmv",
          [](std::shared_ptr<sfem::Buffer<count_t>> rowptr,
             std::shared_ptr<sfem::Buffer<idx_t>>   colidx,
             std::shared_ptr<sfem::Buffer<real_t>>  values) -> std::shared_ptr<Operator_t> {
              return sfem::h_crs_spmv(rowptr->size() - 1, rowptr->size() - 1, rowptr, colidx, values, real_t(0));
          });

    m.def("hessian_crs",
          [](std::shared_ptr<sfem::Buffer<count_t>> rowptr,
             std::shared_ptr<sfem::Buffer<idx_t>>   colidx,
             std::shared_ptr<sfem::Buffer<real_t>>  values) -> std::shared_ptr<Operator_t> {
              return sfem::h_crs_spmv(rowptr->size() - 1, rowptr->size() - 1, rowptr, colidx, values, real_t(0));
          });

    nb::class_<CRSGraph>(m, "CRSGraph")
            .def("n_nodes", &CRSGraph::n_nodes)
            .def("nnz", &CRSGraph::nnz)
            .def("rowptr", &CRSGraph::rowptr)
            .def("colidx", &CRSGraph::colidx);
    m.def("node_to_node_graph", [](const std::shared_ptr<FunctionSpace> &space) { return space->node_to_node_graph(); });

    nb::class_<Function>(m, "Function")
            .def(nb::init<std::shared_ptr<FunctionSpace>>())
            .def("add_operator", &Function::add_operator)
            .def("add_constraint", &Function::add_constraint)
            .def("space", &Function::space)
            .def("add_dirichlet_conditions", &Function::add_dirichlet_conditions)
            .def("set_output_dir", &Function::set_output_dir)
            .def("output", &Function::output)
            .def("crs_graph", &Function::crs_graph)
            .def("apply_constraints",
                 [](std::shared_ptr<Function> &fun, std::shared_ptr<sfem::Buffer<real_t>> x) {
                     fun->apply_constraints(x->data());
                 })
            .def("apply_zero_constraints",
                 [](std::shared_ptr<Function> &fun, std::shared_ptr<sfem::Buffer<real_t>> x) {
                     fun->apply_zero_constraints(x->data());
                 })
            .def("gradient",
                 [](std::shared_ptr<Function>            &fun,
                    std::shared_ptr<sfem::Buffer<real_t>> x,
                    std::shared_ptr<sfem::Buffer<real_t>> g) { fun->gradient(x->data(), g->data()); })
            .def("hessian_diag",
                 [](std::shared_ptr<Function>            &fun,
                    std::shared_ptr<sfem::Buffer<real_t>> x,
                    std::shared_ptr<sfem::Buffer<real_t>> h) { fun->hessian_diag(x->data(), h->data()); })
            .def("report_solution", [](std::shared_ptr<Function> &fun, std::shared_ptr<sfem::Buffer<real_t>> x) {
                fun->report_solution(x->data());
            });

    m.def("diag", [](std::shared_ptr<sfem::Buffer<real_t>> d) -> std::shared_ptr<Operator_t> {
        auto op = std::make_shared<LambdaOperator<real_t>>(
                d->size(),
                d->size(),
                [=](const real_t *const x, real_t *const y) {
                    ptrdiff_t     n  = d->size();
                    const real_t *d_ = d->data();

#pragma omp parallel for
                    for (ptrdiff_t i = 0; i < n; i++) {
                        y[i] += d_[i] * x[i];
                    }
                },
                EXECUTION_SPACE_HOST);

        return op;
    });

    m.def("value", [](std::shared_ptr<Function> &fun, std::shared_ptr<sfem::Buffer<real_t>> x) -> real_t {
        real_t value = 0;
        fun->energy_merit(x->data(), &value);
        return value;
    });

    m.def("gradient",
          [](std::shared_ptr<Function> &fun, std::shared_ptr<sfem::Buffer<real_t>> x, std::shared_ptr<sfem::Buffer<real_t>> y) {
              fun->gradient(x->data(), y->data());
          });

    m.def("apply_constraints",
          [](std::shared_ptr<Function> &fun, std::shared_ptr<sfem::Buffer<real_t>> x) { fun->apply_constraints(x->data()); });

    m.def("apply_zero_constraints", [](std::shared_ptr<Function> &fun, std::shared_ptr<sfem::Buffer<real_t>> x) {
        fun->apply_zero_constraints(x->data());
    });

    m.def("gradient",
          [](std::shared_ptr<Function> &fun, std::shared_ptr<sfem::Buffer<real_t>> x, std::shared_ptr<sfem::Buffer<real_t>> g) {
              fun->gradient(x->data(), g->data());
          });

    m.def("copy_constrained_dofs",
          [](std::shared_ptr<Function> &fun, std::shared_ptr<sfem::Buffer<real_t>> x, std::shared_ptr<sfem::Buffer<real_t>> g) {
              fun->copy_constrained_dofs(x->data(), g->data());
          });

    m.def("constraints_gradient",
          [](std::shared_ptr<Function> &fun, std::shared_ptr<sfem::Buffer<real_t>> x, std::shared_ptr<sfem::Buffer<real_t>> g) {
              fun->constraints_gradient(x->data(), g->data());
          });

    m.def("report_solution",
          [](std::shared_ptr<Function> &fun, std::shared_ptr<sfem::Buffer<real_t>> x) { fun->report_solution(x->data()); });

    nb::class_<DirichletConditions, Constraint>(m, "DirichletConditions")
            .def(nb::init<std::shared_ptr<FunctionSpace>>())
            .def("apply",
                 [](std::shared_ptr<DirichletConditions> &dc, std::shared_ptr<sfem::Buffer<real_t>> x) {
                     return dc->apply(x->data());
                 })
            // DirichletConditions owns and frees the indices it is given: they are copied here.
            .def("add_condition",
                 [](std::shared_ptr<DirichletConditions>                &dc,
                    nb::ndarray<idx_t, nb::c_contig, nb::device::cpu> idx,
                    const int                                          component,
                    const real_t                                       value) {
                     const ptrdiff_t n     = idx.size();
                     auto            c_idx = (idx_t *)malloc(n * sizeof(idx_t));
                     memcpy(c_idx, idx.data(), n * sizeof(idx_t));
                     dc->add_condition(n, n, c_idx, component, value);
                 });

    // Add DirichletConditions::Condition binding
    nb::class_<DirichletConditions::Condition>(m, "DirichletCondition")
            .def(nb::init<>())
            .def_rw("sidesets", &DirichletConditions::Condition::sidesets)
            .def_rw("nodeset", &DirichletConditions::Condition::nodeset)
            .def_rw("values", &DirichletConditions::Condition::values)
            .def_rw("value", &DirichletConditions::Condition::value)
            .def_rw("component", &DirichletConditions::Condition::component);

    nb::class_<AxisAlignedContactConditions, Constraint>(m, "AxisAlignedContactConditions");

    nb::class_<ContactConditions>(m, "ContactConditions")
            .def(nb::init<std::shared_ptr<FunctionSpace>>())
            .def("n_constrained_dofs", &ContactConditions::n_constrained_dofs)
            .def("linear_constraints_op", &ContactConditions::linear_constraints_op)
            .def("linear_constraints_op_transpose", &ContactConditions::linear_constraints_op_transpose)
            .def("init", &ContactConditions::init)
            .def("update",
                 [](std::shared_ptr<ContactConditions> &cc, std::shared_ptr<sfem::Buffer<real_t>> x) { cc->update(x->data()); })
            .def("signed_distance_for_mesh_viz",
                 [](const std::shared_ptr<ContactConditions> &cc,
                    std::shared_ptr<sfem::Buffer<real_t>>     x,
                    std::shared_ptr<sfem::Buffer<real_t>>     gap) { cc->signed_distance_for_mesh_viz(x->data(), gap->data()); })
            .def("full_apply_boundary_mass_inverse",
                 [](std::shared_ptr<ContactConditions>   &cc,
                    std::shared_ptr<sfem::Buffer<real_t>> x,
                    std::shared_ptr<sfem::Buffer<real_t>> y) { cc->full_apply_boundary_mass_inverse(x->data(), y->data()); })
            .def_static("create",
                        [](const std::shared_ptr<FunctionSpace>        &fs,
                           const std::shared_ptr<Grid_t>               &sdf,
                           const std::vector<std::shared_ptr<Sideset>> &sidesets,
                           const enum ExecutionSpace es) { return ContactConditions::create(fs, sdf, sidesets, es); })
            .def_static("create",
                        [](const std::shared_ptr<FunctionSpace> &fs,
                           const std::shared_ptr<Grid_t>        &sdf,
                           const std::shared_ptr<Sideset>       &sideset,
                           const enum ExecutionSpace             es) {
                            return ContactConditions::create(fs, sdf, {sideset}, es);
                        });

    m.def("signed_distance_for_mesh_viz",
          [](const std::shared_ptr<ContactConditions> &cc,
             std::shared_ptr<sfem::Buffer<real_t>>     x,
             std::shared_ptr<sfem::Buffer<real_t>>     gap) { cc->signed_distance_for_mesh_viz(x->data(), gap->data()); });

    m.def("signed_distance",
          [](const std::shared_ptr<ContactConditions> &cc,
             std::shared_ptr<sfem::Buffer<real_t>>     x,
             std::shared_ptr<sfem::Buffer<real_t>>     y) { cc->signed_distance(x->data(), y->data()); });

    m.def("contact_conditions_from_file",
          [](const std::shared_ptr<FunctionSpace> &space, const char *path) -> std::shared_ptr<ContactConditions> {
              return ContactConditions::create_from_file(space, path, sfem::EXECUTION_SPACE_HOST);
          });

    nb::class_<NeumannConditions, Op>(m, "NeumannConditions").def(nb::init<std::shared_ptr<FunctionSpace>>());

    // A traction on surface sidesets: value on component (a dead load unless follower_pressure).
    nb::class_<NeumannConditions::Condition>(m, "NeumannCondition")
            .def(nb::init<>())
            .def_rw("sidesets", &NeumannConditions::Condition::sidesets)
            .def_rw("value", &NeumannConditions::Condition::value)
            .def_rw("component", &NeumannConditions::Condition::component)
            .def_rw("follower_pressure", &NeumannConditions::Condition::follower_pressure);

    m.def("create_neumann_conditions",
          [](const std::shared_ptr<FunctionSpace> &space, nb::list conditions_list, const enum ExecutionSpace es)
                  -> std::shared_ptr<Op> {
              std::vector<NeumannConditions::Condition> conditions;
              for (size_t i = 0; i < conditions_list.size(); i++) {
                  conditions.push_back(nb::cast<NeumannConditions::Condition>(conditions_list[i]));
                  ptrdiff_t n_faces = 0;
                  for (const auto &ss : conditions.back().sidesets) n_faces += ss ? ss->size() : 0;
                  if (n_faces == 0) throw nb::value_error("create_neumann_conditions: a condition's sidesets select no faces");
              }
              return sfem::create_neumann_conditions(space, conditions, es);
          });

    m.def("apply_value", [](std::shared_ptr<DirichletConditions> &dc, real_t value, std::shared_ptr<sfem::Buffer<real_t>> y) {
        dc->apply_value(value, y->data());
    });

    nb::class_<Operator_t>(m, "Operator")
            .def("__add__",
                 [](const std::shared_ptr<Operator_t> &l, const std::shared_ptr<Operator_t> &r) {
                     if (l->rows() != r->rows() || l->cols() != r->cols()) throw nb::value_error("Operator +: different sizes");

                     // An operator may overwrite its output (an assembled matrix) or add to it (diag): the
                     // right term goes into a buffer of its own, for either order to give the sum.
                     auto blas = sfem::blas<real_t>(l->execution_space());
                     auto temp = sfem::create_buffer<real_t>(r->rows(), r->execution_space());
                     return sfem::make_op<real_t>(
                             l->rows(),
                             l->cols(),
                             [=](const real_t *const x, real_t *const y) {
                                 blas->zeros(temp->size(), temp->data());
                                 r->apply(x, temp->data());
                                 l->apply(x, y);
                                 blas->axpy(temp->size(), 1, temp->data(), y);
                             },
                             l->execution_space());
                 })
            .def("__mul__", [](const std::shared_ptr<Operator_t> &l, const std::shared_ptr<Operator_t> &r) {
                if (l->cols() != r->rows()) throw nb::value_error("Operator *: the inner sizes differ");

                auto blas = sfem::blas<real_t>(l->execution_space());
                auto temp = sfem::create_buffer<real_t>(r->rows(), r->execution_space());

                return sfem::make_op<real_t>(
                        l->rows(),
                        r->cols(),
                        [=](const real_t *const x, real_t *const y) {
                            blas->zeros(temp->size(), temp->data());
                            r->apply(x, temp->data());
                            l->apply(temp->data(), y);
                        },
                        l->execution_space());
            });

    // The assembled block tangent, values in real_t. Its arrays are views (no copies) in the layout of
    // scipy.sparse.bsr_matrix((values, colidx, rowptr)); assemble() rewrites the values in place.
    nb::class_<BSRTangent>(m, "BSRTangent")
            .def_static(
                    "create",
                    [](const std::shared_ptr<Function> &fun, const ExecutionSpace es) {
                        return BSRTangent::create(fun, es, (int)sizeof(real_t));
                    },
                    nb::arg("fun"),
                    nb::arg("es") = EXECUTION_SPACE_HOST)
            .def("assemble",
                 [](BSRTangent &self, const std::shared_ptr<Buffer<real_t>> &x) {
                     if (self.assemble(x->data()) != SFEM_SUCCESS) {
                         throw std::runtime_error("BSRTangent.assemble: an operator does not assemble a BSR Hessian");
                     }
                 })
            .def(
                    "op",
                    [](const BSRTangent &self, const real_t scale_output) { return self.op(scale_output); },
                    nb::arg("scale_output") = real_t(1))
            .def("block_rows", &BSRTangent::block_rows)
            .def("block_size", &BSRTangent::block_size)
            .def("rowptr",
                 [](const std::shared_ptr<BSRTangent> &self) {
                     require_host(*self);
                     return numpy_view_ptr(self->rowptr(), (size_t)self->block_rows() + 1, self);
                 })
            .def("colidx",
                 [](const std::shared_ptr<BSRTangent> &self) {
                     require_host(*self);
                     return numpy_view_ptr(self->colidx(), (size_t)self->rowptr()[self->block_rows()], self);
                 })
            .def("values", [](const std::shared_ptr<BSRTangent> &self) {
                require_host(*self);
                const size_t nnz = self->rowptr()[self->block_rows()];
                const size_t bs  = self->block_size();
                return numpy_view_ptr(static_cast<real_t *>(self->values()), {nnz, bs, bs}, self);
            });

    // Add SSMGC class bindings after Operator class
    nb::class_<SSMGC_t, Operator_t>(m, "SSMGC")
            .def("create", &SSMGC_t::create)
            .def("apply",
                 [](std::shared_ptr<SSMGC_t>             &solver,
                    std::shared_ptr<sfem::Buffer<real_t>> x,
                    std::shared_ptr<sfem::Buffer<real_t>> y) { solver->apply(x->data(), y->data()); });

    m.def("make_op",
          [](const std::shared_ptr<Function> &fun, std::shared_ptr<sfem::Buffer<real_t>> u) -> std::shared_ptr<Operator_t> {
              return sfem::make_op<real_t>(
                      u->size(),
                      u->size(),
                      [=](const real_t *const x, real_t *const y) {
                          memset(y, 0, u->size() * sizeof(real_t));
                          fun->apply(u->data(), x, y);
                      },
                      fun->execution_space());
          });

    m.def("apply",
          [](const std::shared_ptr<Operator_t>    &op,
             std::shared_ptr<sfem::Buffer<real_t>> x,
             std::shared_ptr<sfem::Buffer<real_t>> y) { op->apply(x->data(), y->data()); });

    nb::class_<MatrixFreeLinearSolver_t, Operator_t>(m, "MatrixFreeLinearSolver");

    nb::class_<ConjugateGradient_t, MatrixFreeLinearSolver_t>(m, "ConjugateGradient")
            .def(nb::init<>())
            .def("default_init", &ConjugateGradient_t::default_init)
            .def("set_op", &ConjugateGradient_t::set_op)
            .def("set_preconditioner_op", &ConjugateGradient_t::set_preconditioner_op)
            .def("set_max_it", &ConjugateGradient_t::set_max_it)
            .def("set_verbose", &ConjugateGradient_t::set_verbose)
            .def("set_rtol", &ConjugateGradient_t::set_rtol)
            .def("set_atol", &ConjugateGradient_t::set_atol);

    m.def("apply",
          [](std::shared_ptr<ConjugateGradient_t> &cg,
             std::shared_ptr<sfem::Buffer<real_t>> x,
             std::shared_ptr<sfem::Buffer<real_t>> y) { cg->apply(x->data(), y->data()); });

    nb::class_<BiCGStab_t>(m, "BiCGStab")
            .def(nb::init<>())
            .def("default_init", &BiCGStab_t::default_init)
            .def("set_op", &BiCGStab_t::set_op)
            .def("set_preconditioner_op", &BiCGStab_t::set_preconditioner_op)
            .def("set_max_it", &BiCGStab_t::set_max_it);
    // .def("set_verbose", &BiCGStab_t::set_verbose)
    // .def("set_rtol", &BiCGStab_t::set_rtol)
    // .def("set_atol", &BiCGStab_t::set_atol);

    nb::class_<Chebyshev3_t>(m, "Chebyshev3")
            .def(nb::init<>())
            .def("default_init", &Chebyshev3_t::default_init)
            .def("set_op", &Chebyshev3_t::set_op)
            // .def("set_preconditioner_op", &Chebyshev3_t::set_preconditioner_op)
            .def("set_max_it", &Chebyshev3_t::set_max_it)
            .def("set_verbose", &Chebyshev3_t::set_verbose)
            .def("init_with_ones", &Chebyshev3_t::init_with_ones)
            // .def("set_rtol", &Chebyshev3_t::set_rtol)
            .def("set_atol", &Chebyshev3_t::set_atol);

    m.def("apply",
          [](std::shared_ptr<Chebyshev3_t>        &op,
             std::shared_ptr<sfem::Buffer<real_t>> x,
             std::shared_ptr<sfem::Buffer<real_t>> y) { op->apply(x->data(), y->data()); });

    m.def("apply",
          [](std::shared_ptr<BiCGStab_t> &op, std::shared_ptr<sfem::Buffer<real_t>> x, std::shared_ptr<sfem::Buffer<real_t>> y) {
              op->apply(x->data(), y->data());
          });

    nb::class_<MPRGP_t>(m, "MPRGP")
            .def(nb::init<>())
            .def("default_init", &MPRGP_t::default_init)
            .def("set_op", &MPRGP_t::set_op)
            .def("set_max_it", &MPRGP_t::set_max_it)
            .def("set_verbose", &MPRGP_t::set_verbose)
            .def("set_rtol", &MPRGP_t::set_rtol)
            .def("set_atol", &MPRGP_t::set_atol);

    m.def("set_upper_bound", [](std::shared_ptr<MPRGP_t> &op, std::shared_ptr<sfem::Buffer<real_t>> &x) {
        op->set_upper_bound(x);
    });

    m.def("set_upper_bound", [](std::shared_ptr<ShiftedPenalty_t> &op, std::shared_ptr<sfem::Buffer<real_t>> &x) {
        op->set_upper_bound(x);
    });

    m.def("apply",
          [](std::shared_ptr<MPRGP_t> &op, std::shared_ptr<sfem::Buffer<real_t>> x, std::shared_ptr<sfem::Buffer<real_t>> y) {
              op->apply(x->data(), y->data());
          });

    nb::class_<Multigrid_t>(m, "Multigrid")
            .def(nb::init<>())
            .def("default_init", &Multigrid_t::default_init)
            .def("set_max_it", &Multigrid_t::set_max_it)
            .def("set_atol", &Multigrid_t::set_atol)
            .def("set_max_it", &Multigrid_t::set_max_it)
            .def("add_level", &Multigrid_t::add_level);

    m.def("apply",
          [](std::shared_ptr<Multigrid_t> &op, std::shared_ptr<sfem::Buffer<real_t>> x, std::shared_ptr<sfem::Buffer<real_t>> y) {
              op->apply(x->data(), y->data());
          });

    nb::class_<ShiftedPenalty_t>(m, "ShiftedPenalty")
            .def(nb::init<>())
            .def("default_init", &ShiftedPenalty_t::default_init)
            .def("set_max_it", &ShiftedPenalty_t::set_max_it)
            .def("set_atol", &ShiftedPenalty_t::set_atol)
            .def("set_max_it", &ShiftedPenalty_t::set_max_it)
            .def("set_penalty_param", &ShiftedPenalty_t::set_penalty_param)
            .def("set_linear_solver", &ShiftedPenalty_t::set_linear_solver)
            .def("set_upper_bound", &ShiftedPenalty_t::set_upper_bound)
            .def("set_lower_bound", &ShiftedPenalty_t::set_lower_bound)
            .def("set_constraints_op", &ShiftedPenalty_t::set_constraints_op)
            .def("set_max_inner_it", &ShiftedPenalty_t::set_max_inner_it)
            .def("enable_steepest_descent", &ShiftedPenalty_t::enable_steepest_descent)
            .def("set_damping", &ShiftedPenalty_t::set_damping)
            .def("set_op", &ShiftedPenalty_t::set_op);

    m.def("apply",
          [](std::shared_ptr<ShiftedPenalty_t>    &op,
             std::shared_ptr<sfem::Buffer<real_t>> x,
             std::shared_ptr<sfem::Buffer<real_t>> y) { op->apply(x->data(), y->data()); });

    nb::class_<ShiftedPenaltyMultigrid_t, Operator_t>(m, "ShiftedPenaltyMultigrid")
            .def(nb::init<>())
            .def("set_max_it", &ShiftedPenaltyMultigrid_t::set_max_it)
            .def("set_upper_bound", &ShiftedPenaltyMultigrid_t::set_upper_bound)
            .def("set_lower_bound", &ShiftedPenaltyMultigrid_t::set_lower_bound)
            .def("set_constraints_op", &ShiftedPenaltyMultigrid_t::set_constraints_op);

    m.def("create_spmg", [](const std::shared_ptr<Function> &f, const enum ExecutionSpace es) -> auto {
        auto spmg = sfem::create_ssmg<ShiftedPenaltyMultigrid_t>(f, es);
        return spmg;
    });

    m.def("to_semistructured",
          [](const int                    level,
             const std::shared_ptr<Mesh> &mesh,
             const bool                   hierarchical_ordering,
             const bool                   use_gll) {
              return smesh::to_semistructured(level, mesh, hierarchical_ordering, use_gll);
          },
          nb::arg("level"),
          nb::arg("mesh"),
          nb::arg("hierarchical_ordering") = true,
          nb::arg("use_gll")               = false);

    m.def("set_upper_bound", [](std::shared_ptr<ShiftedPenaltyMultigrid_t> &op, std::shared_ptr<sfem::Buffer<real_t>> &x) {
        op->set_upper_bound(x);
    });

    // Add create_hex8_cube function binding
    m.def("create_hex8_cube",
          [](const int    nx   = 1,
             const int    ny   = 1,
             const int    nz   = 1,
             const geom_t xmin = 0,
             const geom_t ymin = 0,
             const geom_t zmin = 0,
             const geom_t xmax = 1,
             const geom_t ymax = 1,
             const geom_t zmax = 1) {
              return Mesh::create_hex8_cube(sfem::Communicator::world(), nx, ny, nz, xmin, ymin, zmin, xmax, ymax, zmax);
          },
          nb::arg("nx")   = 1,
          nb::arg("ny")   = 1,
          nb::arg("nz")   = 1,
          nb::arg("xmin") = 0,
          nb::arg("ymin") = 0,
          nb::arg("zmin") = 0,
          nb::arg("xmax") = 1,
          nb::arg("ymax") = 1,
          nb::arg("zmax") = 1);
    m.def("create_quad4_square",
          [](const int    nx   = 1,
             const int    ny   = 1,
             const geom_t xmin = 0,
             const geom_t ymin = 0,
             const geom_t xmax = 1,
             const geom_t ymax = 1) {
              return Mesh::create_quad4_square(sfem::Communicator::world(), nx, ny, xmin, ymin, xmax, ymax);
          },
          nb::arg("nx")   = 1,
          nb::arg("ny")   = 1,
          nb::arg("xmin") = 0,
          nb::arg("ymin") = 0,
          nb::arg("xmax") = 1,
          nb::arg("ymax") = 1);
    m.def("create_tri3_square",
          [](const int    nx   = 1,
             const int    ny   = 1,
             const geom_t xmin = 0,
             const geom_t ymin = 0,
             const geom_t xmax = 1,
             const geom_t ymax = 1) {
              return Mesh::create_tri3_square(sfem::Communicator::world(), nx, ny, xmin, ymin, xmax, ymax);
          },
          nb::arg("nx")   = 1,
          nb::arg("ny")   = 1,
          nb::arg("xmin") = 0,
          nb::arg("ymin") = 0,
          nb::arg("xmax") = 1,
          nb::arg("ymax") = 1);
    m.def("join_meshes",
          [](const std::shared_ptr<Mesh> &mesh1,
             const std::shared_ptr<Mesh> &mesh2,
             const std::string           &name1,
             const std::string           &name2) -> std::shared_ptr<Mesh> {
              if (!mesh1 || !mesh2) {
                  return nullptr;
              }
              if (mesh1->spatial_dimension() != mesh2->spatial_dimension()) {
                  SFEM_ERROR("join_meshes: spatial dimensions must match (%d vs %d)\n",
                             mesh1->spatial_dimension(),
                             mesh2->spatial_dimension());
                  return nullptr;
              }
              if (mesh1->n_blocks() != 1 || mesh2->n_blocks() != 1) {
                  SFEM_ERROR("join_meshes: each input mesh must have exactly one block\n");
                  return nullptr;
              }

              const int       dim     = mesh1->spatial_dimension();
              const ptrdiff_t n_nodes1 = mesh1->n_nodes();
              const ptrdiff_t n_nodes2 = mesh2->n_nodes();
              auto            new_points = sfem::create_host_buffer<geom_t>(dim, n_nodes1 + n_nodes2);
              auto            p1         = mesh1->points()->data();
              auto            p2         = mesh2->points()->data();
              auto            p_new      = new_points->data();
              for (int d = 0; d < dim; d++) {
                  for (ptrdiff_t i = 0; i < n_nodes1; i++) {
                      p_new[d][i] = p1[d][i];
                  }
                  for (ptrdiff_t i = 0; i < n_nodes2; i++) {
                      p_new[d][n_nodes1 + i] = p2[d][i];
                  }
              }

              auto copy_block = [&](const std::shared_ptr<Mesh> &src, const std::string &name, const idx_t node_offset) {
                  auto            new_block = std::make_shared<Mesh::Block>();
                  const int       nxe       = src->n_nodes_per_element(0);
                  const ptrdiff_t ne        = src->n_elements(0);
                  auto            new_elems = sfem::create_host_buffer<idx_t>(nxe, ne);
                  auto            e_src     = src->elements(0)->data();
                  auto            e_new     = new_elems->data();
                  for (int v = 0; v < nxe; ++v) {
                      for (ptrdiff_t i = 0; i < ne; ++i) {
                          e_new[v][i] = node_offset + e_src[v][i];
                      }
                  }
                  new_block->set_name(name);
                  new_block->set_element_type(src->element_type(0));
                  new_block->set_elements(new_elems);
                  return new_block;
              };

              std::vector<std::shared_ptr<Mesh::Block>> new_blocks;
              new_blocks.push_back(copy_block(mesh1, name1, 0));
              new_blocks.push_back(copy_block(mesh2, name2, static_cast<idx_t>(n_nodes1)));
              return std::make_shared<Mesh>(mesh1->comm(), new_blocks, new_points);
          },
          nb::arg("mesh1"),
          nb::arg("mesh2"),
          nb::arg("name1") = "block",
          nb::arg("name2") = "obstacle");

    // The matrix by its unknowns, as SciPy takes it. Of a vector problem SFEM assembles the blocks of the nodes.
    m.def("assemble_csr", [](const std::shared_ptr<Function> &fun) -> nb::tuple {
        SharedBuffer<count_t> rowptr;
        SharedBuffer<idx_t>   colidx;
        SharedBuffer<real_t>  values;
        const auto            space = fun->space();
        const int             bs    = space->block_size();
        if (bs == 1) {
            auto crs = sfem::hessian_crs(fun, nullptr, sfem::EXECUTION_SPACE_HOST);
            if (!crs) {
                throw std::runtime_error("assemble_csr: hessian_crs failed");
            }
            rowptr = crs->row_ptr;
            colidx = crs->col_idx;
            values = crs->values;
        } else {
            auto graph  = space->node_to_node_graph();
            auto blocks = create_host_buffer<real_t>(graph->nnz() * bs * bs);
            if (fun->hessian_bsr(nullptr, graph->rowptr()->data(), graph->colidx()->data(), blocks->data()) != SFEM_SUCCESS) {
                throw std::runtime_error("assemble_csr: hessian_bsr failed");
            }
            rowptr = create_host_buffer<count_t>(graph->n_nodes() * bs + 1);
            colidx = create_host_buffer<idx_t>(graph->nnz() * bs * bs);
            values = create_host_buffer<real_t>(graph->nnz() * bs * bs);
            for (ptrdiff_t i = 0; i < graph->n_nodes(); ++i) {
                const count_t begin = graph->rowptr()->data()[i], end = graph->rowptr()->data()[i + 1];
                for (int di = 0; di < bs; ++di) {
                    count_t at = (begin * bs + di * (end - begin)) * bs;
                    for (count_t k = begin; k < end; ++k) {
                        for (int dj = 0; dj < bs; ++dj, ++at) {
                            colidx->data()[at] = graph->colidx()->data()[k] * bs + dj;
                            values->data()[at] = blocks->data()[(k * bs + di) * bs + dj];
                        }
                    }
                    rowptr->data()[i * bs + di + 1] = at;
                }
            }
        }

        auto copy_buf = [](const auto &buf) {
            using T          = std::remove_pointer_t<decltype(buf->data())>;
            const size_t n   = (size_t)buf->size();
            T           *out = new T[n];
            std::memcpy(out, buf->data(), n * sizeof(T));
            nb::capsule owner(out, [](void *p) noexcept { delete[] static_cast<T *>(p); });
            return nb::ndarray<nb::numpy, T>(out, {n}, owner);
        };

        return nb::make_tuple(copy_buf(rowptr), copy_buf(colidx), copy_buf(values));
    });

    // Add create_sdf function binding
    m.def("create_sdf",
          [](const int    nx,
             const int    ny,
             const int    nz,
             const geom_t xmin,
             const geom_t ymin,
             const geom_t zmin,
             const geom_t xmax,
             const geom_t ymax,
             const geom_t zmax,
             nb::callable sdf_func) {
              PythonCallsInParallel calls;
              auto cpp_sdf_func = [&](geom_t x, geom_t y, geom_t z) -> geom_t {
                  return calls.call([&] { return nb::cast<geom_t>(sdf_func(x, y, z)); }, geom_t(0));
              };
              return calls.run([&] {
                  return smesh::create_sdf(sfem::Communicator::world(), nx, ny, nz, xmin, ymin, zmin, xmax, ymax, zmax, cpp_sdf_func);
              });
          });

    m.def("semistructured_export_as_standard", [](const std::shared_ptr<Mesh> &mesh, const std::string &path) {
        return smesh::semistructured_export_as_standard(mesh, smesh::Path(path));
    });
    m.def("semi_structured_apply_hierarchical_renumbering",
          [](const std::shared_ptr<Mesh> &mesh) {
              return smesh::semistructured_hierarchical_renumbering(
                      mesh->element_type(0), smesh::semistructured_level(*mesh), mesh->n_nodes(), mesh->elements(0), mesh->points(), true);
          });
    m.def("semistructured_level", [](const std::shared_ptr<Mesh> &mesh) { return smesh::semistructured_level(*mesh); });

    // Expose the C++ types as Python dtypes
    try {
        nb::module_ numpy = nb::module_::import_("numpy");
        m.attr("real_t")  = numpy.attr(dtype_REAL_T);
        m.attr("idx_t")   = numpy.attr(dtype_IDX_T);
    } catch (const std::exception &) {
        // If numpy is not available, use native nanobind dtypes
        m.attr("real_t") = nb::dtype<real_t>();
        m.attr("idx_t")  = nb::dtype<idx_t>();
    }
}
