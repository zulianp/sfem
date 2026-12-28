#include "sfem_NeumannGeneral_cuda.hpp"
#include "sfem_NeumannGeneral_cuda_c_abi.hpp"

#include "sfem_aliases.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_ElasticModuli.hpp"
#include "sfem_MultiDomainOp.hpp"
#include "sfem_NeumannConditions.hpp"
#include "sfem_OpTracer.hpp"
#include "sfem_Parameters.hpp"
#include "smesh_mesh.hpp"
#include "smesh_sideset.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_BLAS_cuda.hpp"

#include <cstring>
#include <memory>
#include <vector>



namespace sfem {
  namespace {
    constexpr int MAX_PARAMETERS = 12;

    void seed_parameters(Parameters &parameters) {
      parameters.set_value("t0", 0);
      parameters.set_value("t0_001", 0);
      parameters.set_value("t0_010", 0);
      parameters.set_value("t0_100", 0);
      parameters.set_value("t1", 0);
      parameters.set_value("t1_001", 0);
      parameters.set_value("t1_010", 0);
      parameters.set_value("t1_100", 0);
      parameters.set_value("t2", 0);
      parameters.set_value("t2_001", 0);
      parameters.set_value("t2_010", 0);
      parameters.set_value("t2_100", 0);
    }

    void seed_material(MultiDomainOp &domains) {
      for (auto &entry : domains.domains()) {
        seed_parameters(*entry.second.parameters);
      }
    }

        struct AffineOption {
      const char *name;
      bool       *flag;
    };

    [[maybe_unused]] void material_defaults(real_t *const values) {
      values[0] = 0;
      values[1] = 0;
      values[2] = 0;
      values[3] = 0;
      values[4] = 0;
      values[5] = 0;
      values[6] = 0;
      values[7] = 0;
      values[8] = 0;
      values[9] = 0;
      values[10] = 0;
      values[11] = 0;
    }

    // derefine copies the parameters by name, with or without YAML.
    [[maybe_unused]] constexpr int N_DEFINED_MATERIAL_PARAMETERS = 12;
    [[maybe_unused]] constexpr int N_MATERIAL_PARAMETERS = 12;
    [[maybe_unused]] static const char *const MATERIAL_PARAMETER_NAMES[N_MATERIAL_PARAMETERS] = {"t0", "t0_001", "t0_010", "t0_100", "t1", "t1_001", "t1_010", "t1_100", "t2", "t2_001", "t2_010", "t2_100"};
    // Another name a parameter is given by, empty where it has none.
    [[maybe_unused]] static const char *const MATERIAL_PARAMETER_ALIASES[N_MATERIAL_PARAMETERS] = {"", "", "", "", "", "", "", "", "", "", "", ""};

    // The parameter's own name.  A name that is none of them would be kept and never read.
    [[maybe_unused]] const char *material_parameter(const std::string &name) {
      for (int i = 0; i < N_DEFINED_MATERIAL_PARAMETERS; ++i) {
        if (name == MATERIAL_PARAMETER_NAMES[i] || (*MATERIAL_PARAMETER_ALIASES[i] && name == MATERIAL_PARAMETER_ALIASES[i])) {
          return MATERIAL_PARAMETER_NAMES[i];
        }
      }
      SFEM_ERROR("NeumannGeneral has no parameter %s\n", name.c_str());
      return nullptr;
    }

#ifdef SFEM_ENABLE_RYAML

    bool yaml_read_real(const ryml::ConstNodeRef &node,
              const char *const key,
              real_t &value) {
      if (!node.has_child(key)) {
        return false;
      }
      node[key].load(&value);
      return true;
    }

    bool yaml_read_parameter(const ryml::ConstNodeRef &node,
                                 const char *const key,
                                 real_t &value) {
      if (yaml_read_real(node, key, value)) {
        return true;
      }
      if (node.has_child("parameters") &&
        yaml_read_real(node["parameters"], key, value)) {
        return true;
      }
      if (node.has_child("material") &&
        yaml_read_real(node["material"], key, value)) {
        return true;
      }
      return false;
    }

    std::string yaml_read_string(const ryml::ConstNodeRef &node) {
      const auto value = node.val();
      return std::string(value.str, value.len);
    }

    void copy_material_parameters(const real_t *const src,
                                      real_t *const dst) {
      for (int i = 0; i < N_MATERIAL_PARAMETERS; ++i) {
        dst[i] = src[i];
      }
    }

    bool material_from_yaml(const ryml::ConstNodeRef &node,
                const real_t *const base,
                real_t *const values) {
      copy_material_parameters(base, values);
      bool changed = false;
      [[maybe_unused]] bool read[N_MATERIAL_PARAMETERS] = {false};
      for (int i = 0; i < N_DEFINED_MATERIAL_PARAMETERS; ++i) {
        read[i] = yaml_read_parameter(node, MATERIAL_PARAMETER_NAMES[i], values[i]) ||
                  (*MATERIAL_PARAMETER_ALIASES[i] && yaml_read_parameter(node, MATERIAL_PARAMETER_ALIASES[i], values[i]));
        changed |= read[i];
      }
      return changed;
    }

#endif  // SFEM_ENABLE_RYAML

    //! Where this build's kernels read the connectivity from.
    //!
    //! One function rather than the same expression at every call site, because
    //! the host and the device differ only here: a device Op hands its kernels
    //! the block's device copy, which is what every `gpu:` Op in SFEM passes
    //! and what a `__global__` body can dereference.
    idx_t **element_connectivity(const OpDomain &domain) {
      return const_cast<idx_t **>(domain.block->device_elements_SoA()->data());
    }

    //! Where the kernels read the mesh geometry from.  The mesh's own array on
    //! the host; a device target reads smesh's device copy, because a
    //! `__global__` body cannot dereference a host pointer -- and on a Grace
    //! Hopper node it sometimes can, which is worse: the merit came out exact
    //! at one mesh size and nonsense at the next.
    const geom_t *const *element_points(const std::shared_ptr<smesh::Mesh> &mesh) {
      return const_cast<const geom_t *const *>(mesh->device_points_SoA()->data());
    }

    ptrdiff_t block_size_for_dim(const int dim) {
      switch (dim) {
        case 2: return 2;
        case 3: return 3;
        default:
          SFEM_ERROR("unsupported spatial dimension %d for generated block size\n", dim);
          return 0;
      }
    }

    smesh::block_idx_t block_id_for_domain(const smesh::Mesh &mesh,
                                               const smesh::Mesh::Block &block) {
      for (size_t i = 0; i < mesh.n_blocks(); ++i) {
        if (mesh.block(i).get() == &block) {
          return static_cast<smesh::block_idx_t>(i);
        }
      }
      SFEM_ERROR("GPUNeumannGeneral: mesh block pointer not found in mesh.blocks()\n");
      return 0;
    }

#ifdef SFEM_ENABLE_RYAML
    std::shared_ptr<smesh::Sideset> sideset_from_yaml(
        const std::shared_ptr<FunctionSpace> &space,
        const ryml::ConstNodeRef             &node) {
      const bool is_sideset = node["type"].readable() && node["type"].val() == "sideset";
      const bool is_file    = node["format"].readable() && node["format"].val() == "file";
      const bool is_expr    = node["format"].readable() && node["format"].val() == "expr";

      if (!is_sideset && node.has_child("type")) {
        SFEM_ERROR("GPUNeumannGeneral neumann condition requires type=sideset\n");
        return nullptr;
      }

      if (is_file || node.has_child("path")) {
        if (!node.has_child("path")) {
          SFEM_ERROR("GPUNeumannGeneral file sideset condition requires path\n");
          return nullptr;
        }
        const std::string path = yaml_read_string(node["path"]);
        return smesh::Sideset::create_from_file(
            space->mesh()->comm(), smesh::Path(path));
      }

      if (is_expr || (node.has_child("parent") && node.has_child("lfi"))) {
        if (!node["parent"].is_seq() || !node["lfi"].is_seq()) {
          SFEM_ERROR("GPUNeumannGeneral expr sideset condition requires parent/lfi sequences\n");
          return nullptr;
        }

        const ptrdiff_t size = node["parent"].num_children();
        if ((ptrdiff_t)node["lfi"].num_children() != size) {
          SFEM_ERROR("GPUNeumannGeneral expr sideset parent/lfi length mismatch\n");
          return nullptr;
        }

        auto parent = create_host_buffer<element_idx_t>(size);
        auto lfi    = create_host_buffer<int16_t>(size);

        ptrdiff_t parent_count = 0;
        for (auto p : node["parent"].children()) {
          p.load(&parent->data()[parent_count++]);
        }

        ptrdiff_t lfi_count = 0;
        for (auto p : node["lfi"].children()) {
          p.load(&lfi->data()[lfi_count++]);
        }

        return std::make_shared<smesh::Sideset>(
            space->mesh()->comm(), parent, lfi);
      }

      SFEM_ERROR("GPUNeumannGeneral neumann condition requires format=file or format=expr\n");
      return nullptr;
    }
#endif  // SFEM_ENABLE_RYAML

    // The graphs an assembly was last handed and found well formed: a few, as a stored
    // tangent assembles window by window into graphs of its own (one per window of rows).
    struct CheckedGraph {
      struct Entry {
        const count_t *rowptr{nullptr};
        const idx_t *colidx{nullptr};
        ptrdiff_t n_rows{-1};
      };
      Entry entries[16];
      int next{0};
    };

  }  // namespace

  class GPUNeumannGeneral::Impl {
  public:
    explicit Impl(const std::shared_ptr<FunctionSpace> &space) : space(space) {}

    std::shared_ptr<FunctionSpace> space;
    std::shared_ptr<MultiDomainOp> domains;
    std::vector<NeumannConditions::Condition> conditions;
  };

  std::unique_ptr<Op> GPUNeumannGeneral::create(const std::shared_ptr<FunctionSpace> &space) {
    const ptrdiff_t expected_block_size =
        block_size_for_dim(space->mesh()->spatial_dimension());
    if (space->block_size() != expected_block_size) {
      SFEM_ERROR("GPUNeumannGeneral requires block_size=%ld\n",
                       static_cast<long>(expected_block_size));
      return nullptr;
    }
    auto op = std::make_unique<GPUNeumannGeneral>(space);
    op->initialize();
    return op;
  }

  GPUNeumannGeneral::GPUNeumannGeneral(const std::shared_ptr<FunctionSpace> &space)
    : impl_(std::make_unique<Impl>(space)) {}
  GPUNeumannGeneral::~GPUNeumannGeneral() = default;

  ptrdiff_t GPUNeumannGeneral::n_dofs_domain() const { return impl_->space->n_dofs(); }
  ptrdiff_t GPUNeumannGeneral::n_dofs_image() const { return impl_->space->n_dofs(); }

    double GPUNeumannGeneral::flops_value() const {
    return 0;
  }

    size_t GPUNeumannGeneral::memory_traffic_bytes_value() const {
    return 0;
  }

    double GPUNeumannGeneral::flops_gradient() const {
    return 0;
  }

    size_t GPUNeumannGeneral::memory_traffic_bytes_gradient() const {
    return 0;
  }

    double GPUNeumannGeneral::flops_apply() const {
    return 0;
  }

    size_t GPUNeumannGeneral::memory_traffic_bytes_apply() const {
    return 0;
  }

  int GPUNeumannGeneral::initialize(const std::vector<std::string> &block_names) {
    SFEM_TRACE_SCOPE("GPUNeumannGeneral::initialize");
    impl_->domains = std::make_shared<MultiDomainOp>(impl_->space, block_names);
    // A micro-element space hands each semi-structured macro element over as its micro
    // elements, which these kernels assemble as HEX8 or TET4.
    impl_->domains->set_micro_elements(impl_->space->micro_elements(), EXECUTION_SPACE_DEVICE);
    seed_material(*impl_->domains);
    return SFEM_SUCCESS;
  }

  void GPUNeumannGeneral::add_sideset(const std::shared_ptr<smesh::Sideset> &sideset) {
    real_t values[MAX_PARAMETERS];
    material_defaults(values);
    add_sideset(sideset, values);
  }

  void GPUNeumannGeneral::add_sideset(const std::shared_ptr<smesh::Sideset> &sideset,
                             const real_t *const parameters) {
    SFEM_TRACE_SCOPE("GPUNeumannGeneral::add_sideset");
    NeumannConditions::Condition condition;
    condition.sidesets = {sideset};
    condition.values = create_host_buffer<real_t>(MAX_PARAMETERS);
    for (int i = 0; i < MAX_PARAMETERS; ++i) {
      condition.values->data()[i] = parameters[i];
    }
    condition.value = parameters[0];
    condition.component = 0;
    add_condition(condition);
  }

  void GPUNeumannGeneral::add_condition(const NeumannConditions::Condition &condition) {
    SFEM_TRACE_SCOPE("GPUNeumannGeneral::add_condition");
    impl_->conditions.push_back(condition);
  }

  int GPUNeumannGeneral::gradient(const real_t *const, real_t *const out) {
    SFEM_TRACE_SCOPE("GPUNeumannGeneral::gradient");
    if (impl_->conditions.empty()) {
      return SFEM_SUCCESS;
    }
    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    return impl_->domains->iterate([&](const OpDomain &domain) {
      const smesh::block_idx_t block_id = block_id_for_domain(*mesh, *domain.block);
      int status = SFEM_SUCCESS;
      for (const auto &condition : impl_->conditions) {
        const auto sideset = condition.sidesets.empty() ? nullptr : condition.sidesets[0];
        if (!sideset || !condition.values || sideset->block_id() != block_id) {
          continue;
        }
        switch (domain.element_type) {
                    case smesh::TRI3: {
            static constexpr ptrdiff_t FIELD_STRIDE = 2;
          real_t *const RSTR u_out[2] = {out + 0, out + 1};
            status |= cu_neumann_general_edgeshell2_boundary_residual_2d_ss_soa(domain.element_type, real_type, sideset->size(), mesh->n_nodes(), element_connectivity(domain), sideset->parent()->data(), sideset->lfi()->data(), points, condition.values->data()[0], condition.values->data()[2], condition.values->data()[3], condition.values->data()[4], condition.values->data()[6], condition.values->data()[7], FIELD_STRIDE, u_out[0], u_out[1], stream);
            break;
          }
                    case smesh::QUAD4: {
            static constexpr ptrdiff_t FIELD_STRIDE = 2;
          real_t *const RSTR u_out[2] = {out + 0, out + 1};
            status |= cu_neumann_general_edgeshell2_boundary_residual_2d_ss_soa(domain.element_type, real_type, sideset->size(), mesh->n_nodes(), element_connectivity(domain), sideset->parent()->data(), sideset->lfi()->data(), points, condition.values->data()[0], condition.values->data()[2], condition.values->data()[3], condition.values->data()[4], condition.values->data()[6], condition.values->data()[7], FIELD_STRIDE, u_out[0], u_out[1], stream);
            break;
          }
                    case smesh::TET4: {
            static constexpr ptrdiff_t FIELD_STRIDE = 3;
          real_t *const RSTR u_out[3] = {out + 0, out + 1, out + 2};
            status |= cu_neumann_general_trishell3_boundary_residual_3d_ss_soa(domain.element_type, real_type, sideset->size(), mesh->n_nodes(), element_connectivity(domain), sideset->parent()->data(), sideset->lfi()->data(), points, condition.values->data()[0], condition.values->data()[1], condition.values->data()[2], condition.values->data()[3], condition.values->data()[4], condition.values->data()[5], condition.values->data()[6], condition.values->data()[7], condition.values->data()[8], condition.values->data()[9], condition.values->data()[10], condition.values->data()[11], FIELD_STRIDE, u_out[0], u_out[1], u_out[2], stream);
            break;
          }
                    case smesh::TET10: {
            static constexpr ptrdiff_t FIELD_STRIDE = 3;
          real_t *const RSTR u_out[3] = {out + 0, out + 1, out + 2};
            status |= cu_neumann_general_trishell6_boundary_residual_3d_ss_soa(domain.element_type, real_type, sideset->size(), mesh->n_nodes(), element_connectivity(domain), sideset->parent()->data(), sideset->lfi()->data(), points, condition.values->data()[0], condition.values->data()[1], condition.values->data()[2], condition.values->data()[3], condition.values->data()[4], condition.values->data()[5], condition.values->data()[6], condition.values->data()[7], condition.values->data()[8], condition.values->data()[9], condition.values->data()[10], condition.values->data()[11], FIELD_STRIDE, u_out[0], u_out[1], u_out[2], stream);
            break;
          }
                    case smesh::HEX8: {
            static constexpr ptrdiff_t FIELD_STRIDE = 3;
          real_t *const RSTR u_out[3] = {out + 0, out + 1, out + 2};
            status |= cu_neumann_general_quadshell4_boundary_residual_3d_ss_soa(domain.element_type, real_type, sideset->size(), mesh->n_nodes(), element_connectivity(domain), sideset->parent()->data(), sideset->lfi()->data(), points, condition.values->data()[0], condition.values->data()[1], condition.values->data()[2], condition.values->data()[3], condition.values->data()[4], condition.values->data()[5], condition.values->data()[6], condition.values->data()[7], condition.values->data()[8], condition.values->data()[9], condition.values->data()[10], condition.values->data()[11], FIELD_STRIDE, u_out[0], u_out[1], u_out[2], stream);
            break;
          }
                    case smesh::PROTEUS_QUAD4: {
            static constexpr ptrdiff_t FIELD_STRIDE = 2;
          real_t *const RSTR u_out[2] = {out + 0, out + 1};
            status |= cu_neumann_general_edgeshell2_boundary_residual_2d_ss_soa(domain.element_type, real_type, sideset->size(), mesh->n_nodes(), element_connectivity(domain), sideset->parent()->data(), sideset->lfi()->data(), points, condition.values->data()[0], condition.values->data()[2], condition.values->data()[3], condition.values->data()[4], condition.values->data()[6], condition.values->data()[7], FIELD_STRIDE, u_out[0], u_out[1], stream);
            break;
          }
                    case smesh::PROTEUS_HEX8: {
            static constexpr ptrdiff_t FIELD_STRIDE = 3;
          real_t *const RSTR u_out[3] = {out + 0, out + 1, out + 2};
            status |= cu_neumann_general_proteus_quadshell4_boundary_residual_3d_ss_soa(domain.element_type, real_type, sideset->size(), mesh->n_nodes(), element_connectivity(domain), sideset->parent()->data(), sideset->lfi()->data(), points, condition.values->data()[0], condition.values->data()[1], condition.values->data()[2], condition.values->data()[3], condition.values->data()[4], condition.values->data()[5], condition.values->data()[6], condition.values->data()[7], condition.values->data()[8], condition.values->data()[9], condition.values->data()[10], condition.values->data()[11], FIELD_STRIDE, u_out[0], u_out[1], u_out[2], stream);
            break;
          }
          default:
            SFEM_ERROR("GPUNeumannGeneral does not support element type %d\n",
                                   domain.element_type);
            return SFEM_FAILURE;
        }
      }
      return status;
    });
  }

  int GPUNeumannGeneral::apply(const real_t *const,
                      const real_t *const,
                      real_t *const) {
    SFEM_TRACE_SCOPE("GPUNeumannGeneral::apply");
    return SFEM_SUCCESS;
  }


  int GPUNeumannGeneral::value(const real_t *x, real_t *const out) {
    SFEM_TRACE_SCOPE("GPUNeumannGeneral::value");
    // `-t . u`, from the `g = -t` this operator's own gradient assembles.
    const ptrdiff_t ndofs = impl_->space->n_dofs();
    auto blas = sfem::blas<real_t>(EXECUTION_SPACE_DEVICE);
    auto work = create_buffer<real_t>(ndofs, EXECUTION_SPACE_DEVICE);
    blas->zeros(ndofs, work->data());
    if (gradient(x, work->data()) != SFEM_SUCCESS) {
      return SFEM_FAILURE;
    }
    const real_t acc = blas->dot(ndofs, work->data(), x);
    *out += acc;
    return SFEM_SUCCESS;
  }

  int GPUNeumannGeneral::value_steps(const real_t *x,
              const real_t *h,
              const int nsteps,
              const real_t *const steps,
              real_t *const out) {
    SFEM_TRACE_SCOPE("GPUNeumannGeneral::value_steps");
    if (nsteps <= 0) {
      return SFEM_SUCCESS;
    }
    // The work is linear in the state, so `g` is the same at every step and one
    // gradient serves all of them: `g . (x + alpha * h)` splits exactly.
    const ptrdiff_t ndofs = impl_->space->n_dofs();
    auto blas = sfem::blas<real_t>(EXECUTION_SPACE_DEVICE);
    auto work = create_buffer<real_t>(ndofs, EXECUTION_SPACE_DEVICE);
    blas->zeros(ndofs, work->data());
    if (gradient(x, work->data()) != SFEM_SUCCESS) {
      return SFEM_FAILURE;
    }
    const real_t gx = blas->dot(ndofs, work->data(), x);
    const real_t gh = blas->dot(ndofs, work->data(), h);
    for (int step = 0; step < nsteps; ++step) {
      out[step] += gx + steps[step] * gh;
    }
    return SFEM_SUCCESS;
  }


  int GPUNeumannGeneral::hessian_crs(const real_t *const,
              const count_t *const,
              const idx_t *const,
              real_t *const) {
    SFEM_TRACE_SCOPE("GPUNeumannGeneral::hessian_crs");
    return SFEM_SUCCESS;
  }

  void GPUNeumannGeneral::set_field(const char *,
                           const std::shared_ptr<Buffer<real_t>> &,
                           const int) {
    SFEM_TRACE_SCOPE("GPUNeumannGeneral::set_field");
  }

  void GPUNeumannGeneral::set_option(const std::string &, const bool) {
    SFEM_TRACE_SCOPE("GPUNeumannGeneral::set_option");
  }

  void GPUNeumannGeneral::set_value_in_block(const std::string &block_name,
                  const std::string &var_name,
                  const real_t value) {
    SFEM_TRACE_SCOPE("GPUNeumannGeneral::set_value_in_block");
    impl_->domains->set_value_in_block(block_name, material_parameter(var_name), value);
  }

#ifdef SFEM_ENABLE_RYAML
  std::shared_ptr<Op> GPUNeumannGeneral::create_from_yaml(const std::shared_ptr<FunctionSpace> &space,
                                                 const ryml::ConstNodeRef             &node) {
    SFEM_TRACE_SCOPE("GPUNeumannGeneral::create_from_yaml");
    auto ret = std::make_shared<GPUNeumannGeneral>(space);

    std::vector<std::string> block_names;
    if (node.has_child("blocks")) {
      for (auto block : node["blocks"].children()) {
        if (block.has_child("name")) {
          block_names.push_back(yaml_read_string(block["name"]));
        }
      }
    }

    if (ret->initialize(block_names) != SFEM_SUCCESS) {
      return nullptr;
    }

    real_t defaults[MAX_PARAMETERS];
    material_defaults(defaults);
    real_t top_values[MAX_PARAMETERS];
    copy_material_parameters(defaults, top_values);
    material_from_yaml(node, defaults, top_values);

    const auto neumann_node =
        node.has_child("neumann_conditions") ? node["neumann_conditions"] :
                 ryml::ConstNodeRef();
    if (neumann_node.readable() && neumann_node.is_seq()) {
      for (auto condition_node : neumann_node.children()) {
        auto sideset = sideset_from_yaml(space, condition_node);
        if (!sideset) {
          return nullptr;
        }
        real_t condition_values[MAX_PARAMETERS];
        material_from_yaml(condition_node, top_values, condition_values);
        ret->add_sideset(sideset, condition_values);
      }
    }

    return ret;
  }
#endif  // SFEM_ENABLE_RYAML
}  // namespace sfem
