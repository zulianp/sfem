#include "sfem_MooneyRivlinKelvinVoigt.hpp"
#include "sfem_MooneyRivlinKelvinVoigt_c_abi.hpp"


#include "sfem_FunctionSpace.hpp"
#include "sfem_ElasticModuli.hpp"
#include "sfem_MultiDomainOp.hpp"
#include "sfem_DerefinedTimeScheme.hpp"
#include "sfem_OpTracer.hpp"
#include "sfem_Parameters.hpp"
#include "smesh_kernel_data.hpp"
#include "smesh_mesh.hpp"
#include "sfem_InexactStore.hpp"
#include "sfem_NodeSharing.hpp"
#include "mooney_rivlin_kelvin_voigt_total_hex8_inexact.hpp"
#include "mooney_rivlin_kelvin_voigt_total_proteus_hex8_inexact.hpp"
#include "mooney_rivlin_kelvin_voigt_total_tet10_inexact.hpp"
#include "mooney_rivlin_kelvin_voigt_total_tet4_inexact.hpp"

#include <cstring>
#include <vector>



namespace sfem {
  namespace {

    std::shared_ptr<Op> time_scheme_term(const std::shared_ptr<TimeScheme> &scheme) {
      return scheme && !InertiaLeftOut::active() ? scheme->inertia_op() : nullptr;
    }
    constexpr int MAX_PARAMETERS = 5;

    void seed_parameters(Parameters &parameters) {
      parameters.set_value("lmbda", 1);
      parameters.set_value("mu", 1);
      parameters.set_value("eta_s", 0.10000000000000001);
      parameters.set_value("eta_b", 0);
      parameters.set_value("u_dt_shift", 1);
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

    inline bool set_affine_option(const std::string &name,
                                      const bool val,
                                      const AffineOption *const options,
                                      const int n_options) {
      if (name == "ASSUME_AFFINE" || name == "assume_affine") {
        for (int i = 0; i < n_options; ++i) {
          *options[i].flag = val;
        }
        return true;
      }
      bool matched = false;
      for (int i = 0; i < n_options; ++i) {
        if (name == options[i].name) {
          *options[i].flag = val;
          matched = true;
        }
      }
      return matched;
    }

    [[maybe_unused]] void material_defaults(real_t *const values) {
      values[0] = 1;
      values[1] = 1;
      values[2] = 0.10000000000000001;
      values[3] = 0;
      values[4] = 1;
    }

    // derefine copies the parameters by name, with or without YAML.
    [[maybe_unused]] constexpr int N_DEFINED_MATERIAL_PARAMETERS = 5;
    [[maybe_unused]] constexpr int N_MATERIAL_PARAMETERS = 5;
    [[maybe_unused]] static const char *const MATERIAL_PARAMETER_NAMES[N_MATERIAL_PARAMETERS] = {"lmbda", "mu", "eta_s", "eta_b", "u_dt_shift"};
    // Another name a parameter is given by, empty where it has none.
    [[maybe_unused]] static const char *const MATERIAL_PARAMETER_ALIASES[N_MATERIAL_PARAMETERS] = {"lambda", "", "", "", ""};

    // The parameter's own name.  A name that is none of them would be kept and never read.
    [[maybe_unused]] const char *material_parameter(const std::string &name) {
      for (int i = 0; i < N_DEFINED_MATERIAL_PARAMETERS; ++i) {
        if (name == MATERIAL_PARAMETER_NAMES[i] || (*MATERIAL_PARAMETER_ALIASES[i] && name == MATERIAL_PARAMETER_ALIASES[i])) {
          return MATERIAL_PARAMETER_NAMES[i];
        }
      }
      SFEM_ERROR("MooneyRivlinKelvinVoigt has no parameter %s\n", name.c_str());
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
      // Two elastic moduli in place of the Lame parameters.
      real_t lame_mu = 0;
      real_t lame_lambda = 0;
      if (lame_from_yaml(node, lame_mu, lame_lambda)) {
        if (read[1] || read[0]) {
          SFEM_ERROR("material: give two elastic moduli or mu and lmbda, not both\n");
        }
        values[1] = real_t(0.25) * lame_mu;
        values[0] = real_t(0.5) * lame_mu + lame_lambda;
        changed = true;
      }
      return changed;
    }

    void set_material(MultiDomainOp &domains,
                          const real_t *const values) {
      for (auto &entry : domains.domains()) {
        for (int i = 0; i < N_DEFINED_MATERIAL_PARAMETERS; ++i) {
          entry.second.parameters->set_value(MATERIAL_PARAMETER_NAMES[i],
                                                       values[i]);
        }
      }
    }

    void set_material_in_block(MultiDomainOp &domains,
                                   const std::string &block_name,
                                   const real_t *const values) {
      for (int i = 0; i < N_DEFINED_MATERIAL_PARAMETERS; ++i) {
        domains.set_value_in_block(block_name,
                                           MATERIAL_PARAMETER_NAMES[i],
                                           values[i]);
      }
    }

    bool yaml_read_bool(const ryml::ConstNodeRef &node,
              const char *const key,
              bool &value) {
      if (!node.has_child(key)) {
        return false;
      }
      int raw = value ? 1 : 0;
      node[key].load(&raw);
      value = raw != 0;
      return true;
    }

    inline void read_affine_options(const ryml::ConstNodeRef &node,
                    const AffineOption *const options,
                    const int n_options) {
      bool all = true;
      for (int i = 0; i < n_options; ++i) {
        all = all && *options[i].flag;
      }
      if (yaml_read_bool(node, "ASSUME_AFFINE", all) ||
        yaml_read_bool(node, "assume_affine", all)) {
        for (int i = 0; i < n_options; ++i) {
          *options[i].flag = all;
        }
      }
      for (int i = 0; i < n_options; ++i) {
        yaml_read_bool(node, options[i].name, *options[i].flag);
      }
    }
#endif  // SFEM_ENABLE_RYAML

    //! The packs of a domain, -1 if it has none.  A micro-element view carries the name of its
    //! semi-structured block, whose packs hold whole macro elements.
    int packed_block_id_for_domain(const FunctionSpace::PackedMesh &packed, const OpDomain &domain) {
      if (domain.micro_element >= 0 || domain.macro) return -1;
      for (ptrdiff_t i = 0; i < packed.n_blocks(); ++i) {
        if (packed.block_name(i) == domain.block->name()) {
          return static_cast<int>(i);
        }
      }
      return -1;
    }

    struct AffineGeometryCache {
      std::shared_ptr<smesh::JacobianAdjugateAndDeterminant> jacobian;
      std::shared_ptr<smesh::FFF> metric_soa;
      std::shared_ptr<smesh::FFF> metric_aos;
    };

    //! Whether this element leaves the operator no choice of geometry.
    //!
    //! A constant-P1 simplex publishes no isoparametric residual or action
    //! kernel, and assembly takes the affine kernel of every element that has
    //! one, so the operator reads a cached adjugate for these elements
    //! whatever the caller asked.  Every other element still caches only when
    //! asked.
    bool geometry_is_forced_affine(const smesh::ElemType element_type) {
      switch (element_type) {
        case smesh::TET4:
          return true;
        case smesh::TRI3:
          return true;
        default:
          return false;
      }
    }

    int cache_affine_geometry(const std::shared_ptr<FunctionSpace> &space,
                                  MultiDomainOp &domains,
                                  const bool requested_jacobian,
                                  const bool requested_metric_soa,
                                  const bool requested_metric_aos) {
      const auto needed = [&](const smesh::ElemType element_type) {
        return requested_jacobian || requested_metric_soa || requested_metric_aos || geometry_is_forced_affine(element_type);
      };
      return domains.cache_geometry(space->mesh(), needed, [&](OpDomain &domain,
                                                               const std::shared_ptr<smesh::Mesh> &mesh,
                                                               const smesh::block_idx_t block_id) {
        const bool forced = geometry_is_forced_affine(domain.element_type);
        const bool needs_jacobian = requested_jacobian || forced;
        const bool needs_metric_soa = requested_metric_soa || (forced && false);
        const bool needs_metric_aos = requested_metric_aos || (forced && false);
        auto cache = std::static_pointer_cast<AffineGeometryCache>(
            domain.user_data);
        if (!cache) {
          cache = std::make_shared<AffineGeometryCache>();
        }
        if (needs_jacobian && !cache->jacobian) {
          cache->jacobian = smesh::JacobianAdjugateAndDeterminant::create_SoA(
              mesh, smesh::MEMORY_SPACE_HOST, block_id);
          if (!cache->jacobian) {
            return SFEM_FAILURE;
          }
        }
        if (needs_metric_soa && !cache->metric_soa) {
          cache->metric_soa = smesh::FFF::create_SoA(
              mesh, smesh::MEMORY_SPACE_HOST, block_id);
          if (!cache->metric_soa) {
            return SFEM_FAILURE;
          }
        }
        if (needs_metric_aos && !cache->metric_aos) {
          cache->metric_aos = smesh::FFF::create_AoS(
              mesh, smesh::MEMORY_SPACE_HOST, block_id);
          if (!cache->metric_aos) {
            return SFEM_FAILURE;
          }
        }
        domain.user_data = std::static_pointer_cast<void>(cache);
        return SFEM_SUCCESS;
      });
    }

    void parameter_array(const Parameters &parameters,
                             const TimeScheme *const time_scheme,
                             const int dim,
                             real_t *const values) {
      int index = 0;
      switch (dim) {
        case 2:
          values[index++] = parameters.require_real_value("eta_b");
          values[index++] = parameters.require_real_value("eta_s");
          values[index++] = parameters.require_real_value("lmbda");
          values[index++] = parameters.require_real_value("mu");
          values[index++] = time_scheme ? time_scheme->shift()
                                        : parameters.require_real_value("u_dt_shift");
          break;
        case 3:
          values[index++] = parameters.require_real_value("eta_b");
          values[index++] = parameters.require_real_value("eta_s");
          values[index++] = parameters.require_real_value("lmbda");
          values[index++] = parameters.require_real_value("mu");
          values[index++] = time_scheme ? time_scheme->shift()
                                        : parameters.require_real_value("u_dt_shift");
          break;
        default:
          SFEM_ERROR("unsupported spatial dimension %d for generated residual parameters\n", dim);
          break;
      }
    }

    //! Where this build's kernels read the connectivity from.
    //!
    //! One function rather than the same expression at every call site, because
    //! the host and the device differ only here: a device Op hands its kernels
    //! the block's device copy, which is what every `gpu:` Op in SFEM passes
    //! and what a `__global__` body can dereference.
    idx_t **element_connectivity(const OpDomain &domain) {
      return domain.block->elements()->data();
    }

    //! Where the kernels read the mesh geometry from.  The mesh's own array on
    //! the host; a device target reads smesh's device copy, because a
    //! `__global__` body cannot dereference a host pointer -- and on a Grace
    //! Hopper node it sometimes can, which is worse: the merit came out exact
    //! at one mesh size and nonsense at the next.
    const geom_t *const *element_points(const std::shared_ptr<smesh::Mesh> &mesh) {
      return const_cast<const geom_t *const *>(mesh->points()->data());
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

    // Establish once per graph, at the first assembly into it, that the graph is well formed:
    // rows in order, every column in range, each row sorted and duplicate free.
    // The assembly kernels assume it -- they locate an entry and write to it
    // without re-checking that it is there -- so this is where the assumption
    // is earned.
    //
    // It used to be earned per element instead: every scatter walked its
    // NS x NS candidates, tested each with a three-condition branch
    // and reported through std::fprintf from inside the caller's parallel
    // region.  That paid O(elements x NS^2) on every assembly for a
    // property of the mesh and the graph together, which cannot change between
    // elements or between calls.  Here it is O(nnz), once.
    //
    // Not at setup: `initialize` built the space's scalar dof graph for this, which a
    // matrix-free solver never uses -- on a 76.6M-dof semi-structured mesh 6.2e9 entries,
    // past count_t -- while the block assembly writes into the node graph, which it never
    // checked.  `checked` remembers the last graphs that passed.
    //
    // Raw pointers rather than the graph type, so this does not depend on which
    // headers the generated wrapper happens to pull in.
    int check_graph(CheckedGraph &checked,
                    const count_t *const rowptr,
                    const idx_t *const colidx,
                    const ptrdiff_t n_rows) {
      for (const auto &entry : checked.entries) {
        if (rowptr == entry.rowptr && colidx == entry.colidx && n_rows == entry.n_rows) return SFEM_SUCCESS;
      }
      if (!rowptr || !colidx || n_rows < 0) {
        return SFEM_FAILURE;
      }
      const count_t *const h_rowptr = rowptr;
      const idx_t *const h_colidx = colidx;
      if (h_rowptr[0] != 0) {
        return SFEM_FAILURE;
      }
      const ptrdiff_t nnz = (ptrdiff_t)h_rowptr[n_rows];
      for (ptrdiff_t i = 0; i < n_rows; ++i) {
        const count_t begin = h_rowptr[i];
        const count_t end = h_rowptr[i + 1];
        if (end < begin || (ptrdiff_t)end > nnz) {
          return SFEM_FAILURE;
        }
        for (count_t k = begin; k < end; ++k) {
          if (h_colidx[k] < 0 || (ptrdiff_t)h_colidx[k] >= n_rows) {
            return SFEM_FAILURE;
          }
          if (k > begin && h_colidx[k] <= h_colidx[k - 1]) {
            return SFEM_FAILURE;
          }
        }
      }
      checked.entries[checked.next] = CheckedGraph::Entry{rowptr, colidx, n_rows};
      checked.next = (checked.next + 1) % 16;
      return SFEM_SUCCESS;
    }
  }  // namespace

  class MooneyRivlinKelvinVoigt::Impl {
  public:
    explicit Impl(const std::shared_ptr<FunctionSpace> &space) : space(space) {}

    std::shared_ptr<FunctionSpace> space;
    std::shared_ptr<MultiDomainOp> domains;
    std::shared_ptr<TimeScheme> time_scheme;
    std::shared_ptr<Buffer<real_t>> previous_buffer;
    const real_t *previous{nullptr};
    const real_t *current{nullptr};
    bool residual_uses_affine{false};
    bool jacobian_action_uses_affine{false};
    CheckedGraph crs_graph;
    CheckedGraph bsr_graph;
    inexact::OpState inexact;

    //! The history the form reads: the scheme's when one is attached, and the
    //! buffer a caller set otherwise.
    const real_t *previous_state() const {
      return time_scheme ? time_scheme->history() : previous;
    }
  };

  std::unique_ptr<Op> MooneyRivlinKelvinVoigt::create(const std::shared_ptr<FunctionSpace> &space) {
    const ptrdiff_t expected_block_size =
        block_size_for_dim(space->mesh()->spatial_dimension());
    if (space->block_size() != expected_block_size) {
      SFEM_ERROR("MooneyRivlinKelvinVoigt requires block_size=%ld\n",
                       static_cast<long>(expected_block_size));
      return nullptr;
    }
    auto op = std::make_unique<MooneyRivlinKelvinVoigt>(space);
    op->initialize();
    return op;
  }

  MooneyRivlinKelvinVoigt::MooneyRivlinKelvinVoigt(const std::shared_ptr<FunctionSpace> &space)
    : impl_(std::make_unique<Impl>(space)) {}
  MooneyRivlinKelvinVoigt::~MooneyRivlinKelvinVoigt() = default;

  ptrdiff_t MooneyRivlinKelvinVoigt::n_dofs_domain() const { return impl_->space->n_dofs(); }
  ptrdiff_t MooneyRivlinKelvinVoigt::n_dofs_image() const { return impl_->space->n_dofs(); }

    double MooneyRivlinKelvinVoigt::flops_value() const {
    return 0;
  }

    size_t MooneyRivlinKelvinVoigt::memory_traffic_bytes_value() const {
    return 0;
  }

    double MooneyRivlinKelvinVoigt::flops_gradient() const {
    double total = 0;
    if (!impl_->domains) {
      return total;
    }

    const int dim = impl_->space->mesh()->spatial_dimension();
    impl_->domains->iterate([&](const OpDomain &domain) {
      const ptrdiff_t nelements = domain.block->n_elements();
      if (dim == 2) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = mooney_rivlin_kelvin_voigt_total_residual_2d_esoa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->residual_uses_affine ? sfem::codegen::KernelDiagnostics_total_flops_affine_mesh(diagnostics, nelements) : sfem::codegen::KernelDiagnostics_total_flops_isoparametric_mesh(diagnostics, nelements);
          }
        }
      }
      if (dim == 3) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = mooney_rivlin_kelvin_voigt_total_residual_3d_esoa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->residual_uses_affine ? sfem::codegen::KernelDiagnostics_total_flops_affine_mesh(diagnostics, nelements) : sfem::codegen::KernelDiagnostics_total_flops_isoparametric_mesh(diagnostics, nelements);
          }
        }
      }
      return SFEM_SUCCESS;
    });

    return total;
  }

    size_t MooneyRivlinKelvinVoigt::memory_traffic_bytes_gradient() const {
    size_t total = 0;
    if (!impl_->domains) {
      return total;
    }

    const int dim = impl_->space->mesh()->spatial_dimension();
    impl_->domains->iterate([&](const OpDomain &domain) {
      const ptrdiff_t nelements = domain.block->n_elements();
      if (dim == 2) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = mooney_rivlin_kelvin_voigt_total_residual_2d_esoa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->residual_uses_affine ? sfem::codegen::KernelDiagnostics_total_bytes_affine_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t)) : sfem::codegen::KernelDiagnostics_total_bytes_isoparametric_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t));
          }
        }
      }
      if (dim == 3) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = mooney_rivlin_kelvin_voigt_total_residual_3d_esoa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->residual_uses_affine ? sfem::codegen::KernelDiagnostics_total_bytes_affine_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t)) : sfem::codegen::KernelDiagnostics_total_bytes_isoparametric_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t));
          }
        }
      }
      return SFEM_SUCCESS;
    });

    return total;
  }

    double MooneyRivlinKelvinVoigt::flops_apply() const {
    double total = 0;
    if (!impl_->domains) {
      return total;
    }

    const int dim = impl_->space->mesh()->spatial_dimension();
    impl_->domains->iterate([&](const OpDomain &domain) {
      const ptrdiff_t nelements = domain.block->n_elements();
      if (dim == 2) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = mooney_rivlin_kelvin_voigt_total_jacobian_action_2d_esoa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->jacobian_action_uses_affine ? sfem::codegen::KernelDiagnostics_total_flops_affine_mesh(diagnostics, nelements) : sfem::codegen::KernelDiagnostics_total_flops_isoparametric_mesh(diagnostics, nelements);
          }
        }
      }
      if (dim == 3) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = mooney_rivlin_kelvin_voigt_total_jacobian_action_3d_esoa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->jacobian_action_uses_affine ? sfem::codegen::KernelDiagnostics_total_flops_affine_mesh(diagnostics, nelements) : sfem::codegen::KernelDiagnostics_total_flops_isoparametric_mesh(diagnostics, nelements);
          }
        }
      }
      return SFEM_SUCCESS;
    });

    return total;
  }

    size_t MooneyRivlinKelvinVoigt::memory_traffic_bytes_apply() const {
    size_t total = 0;
    if (!impl_->domains) {
      return total;
    }

    const int dim = impl_->space->mesh()->spatial_dimension();
    impl_->domains->iterate([&](const OpDomain &domain) {
      const ptrdiff_t nelements = domain.block->n_elements();
      if (dim == 2) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = mooney_rivlin_kelvin_voigt_total_jacobian_action_2d_esoa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->jacobian_action_uses_affine ? sfem::codegen::KernelDiagnostics_total_bytes_affine_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t)) : sfem::codegen::KernelDiagnostics_total_bytes_isoparametric_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t));
          }
        }
      }
      if (dim == 3) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = mooney_rivlin_kelvin_voigt_total_jacobian_action_3d_esoa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->jacobian_action_uses_affine ? sfem::codegen::KernelDiagnostics_total_bytes_affine_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t)) : sfem::codegen::KernelDiagnostics_total_bytes_isoparametric_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t));
          }
        }
      }
      return SFEM_SUCCESS;
    });

    return total;
  }

  int MooneyRivlinKelvinVoigt::initialize(const std::vector<std::string> &block_names) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::initialize");
    impl_->domains = std::make_shared<MultiDomainOp>(impl_->space, block_names);
    // A micro-element space hands each semi-structured macro element over as its micro
    // elements, which these kernels assemble as HEX8 or TET4.
    impl_->domains->set_micro_elements(impl_->space->micro_elements(), EXECUTION_SPACE_HOST);
    seed_material(*impl_->domains);
    const bool needs_affine_jacobian =
        (impl_->residual_uses_affine && true) ||
        (impl_->jacobian_action_uses_affine && true);
    const bool needs_a_met_soa =
        (impl_->residual_uses_affine && false) ||
        (impl_->jacobian_action_uses_affine && false);
    const bool needs_affine_metric_aos =
        (impl_->residual_uses_affine && false) ||
        (impl_->jacobian_action_uses_affine && false);
    // Unconditionally, because the builder skips a domain that neither asked
    // for affine geometry nor is an element that forces it.  Gating the call
    // on the request alone left a constant-P1 simplex with no cached adjugate
    // and an affine kernel as its only route.
    {
      const int status = cache_affine_geometry(impl_->space,
                                                     *impl_->domains,
                                                     needs_affine_jacobian,
                                                     needs_a_met_soa,
                                                     needs_affine_metric_aos);
      if (status != SFEM_SUCCESS) return status;
    }

    return SFEM_SUCCESS;
  }

  int MooneyRivlinKelvinVoigt::update(const real_t *const x) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::update");
    impl_->current = x;
    return SFEM_SUCCESS;
  }

  int MooneyRivlinKelvinVoigt::update(const real_t *const previous,
                       const real_t *const current) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::update");
    impl_->previous_buffer.reset();
    impl_->previous = previous;
    impl_->current = current;
    return SFEM_SUCCESS;
  }

  int MooneyRivlinKelvinVoigt::gradient(const real_t *const state, real_t *const out) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::gradient");
    if (!impl_->previous_state()) {
      SFEM_ERROR("MooneyRivlinKelvinVoigt requires a previous state\n");
      return SFEM_FAILURE;
    }
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->gradient(state, out) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }

    impl_->current = state;
    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    return impl_->domains->iterate([&](const OpDomain &domain) {
      const geom_t *const *adjugate = nullptr;
      const geom_t *determinant = nullptr;
      if (impl_->residual_uses_affine || domain.element_type == smesh::TET4 || domain.element_type == smesh::TRI3) {
        auto cache = std::static_pointer_cast<AffineGeometryCache>(
            domain.user_data);
        if (!cache) {
          SFEM_ERROR("MooneyRivlinKelvinVoigt affine residual requires cached geometry\n");
          return SFEM_FAILURE;
        }
        if (true) {
          if (!cache->jacobian) {
            SFEM_ERROR("MooneyRivlinKelvinVoigt affine residual requires cached jacobian geometry\n");
            return SFEM_FAILURE;
          }
          adjugate = reinterpret_cast<const geom_t *const *>(
              cache->jacobian->adjugate_components());
          determinant = reinterpret_cast<const geom_t *>(
              cache->jacobian->jacobian_determinant()->data());
        }
      }
      real_t storage[MAX_PARAMETERS];
      parameter_array(*domain.parameters, impl_->time_scheme.get(),
              mesh->spatial_dimension(),
              storage);
      const real_t *const previous = impl_->previous_state();
      const int dim = mesh->spatial_dimension();
      if (dim == 2) {
        static constexpr ptrdiff_t FIELD_STRIDE = 2;
          const real_t *const RSTR u_data[2] = {state + 0, state + 1};
          const real_t *const RSTR u_old_data[2] = {previous + 0, previous + 1};
          real_t *const RSTR u_out[2] = {out + 0, out + 1};
        if (impl_->residual_uses_affine || domain.element_type == smesh::TRI3) {
          return mooney_rivlin_kelvin_voigt_total_residual_2d_a_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], determinant, storage[0], storage[1], storage[2], storage[3], storage[4], FIELD_STRIDE, u_data[0], u_data[1], FIELD_STRIDE, u_old_data[0], u_old_data[1], FIELD_STRIDE, u_out[0], u_out[1]);
        }
        return mooney_rivlin_kelvin_voigt_total_residual_2d_i_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, storage[0], storage[1], storage[2], storage[3], storage[4], FIELD_STRIDE, u_data[0], u_data[1], FIELD_STRIDE, u_old_data[0], u_old_data[1], FIELD_STRIDE, u_out[0], u_out[1]);
      }
      else if (dim == 3) {
        static constexpr ptrdiff_t FIELD_STRIDE = 3;
          const real_t *const RSTR u_data[3] = {state + 0, state + 1, state + 2};
          const real_t *const RSTR u_old_data[3] = {previous + 0, previous + 1, previous + 2};
          real_t *const RSTR u_out[3] = {out + 0, out + 1, out + 2};
        if (impl_->residual_uses_affine || domain.element_type == smesh::TET4) {
          return mooney_rivlin_kelvin_voigt_total_residual_3d_a_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], adjugate[4], adjugate[5], adjugate[6], adjugate[7], adjugate[8], determinant, storage[0], storage[1], storage[2], storage[3], storage[4], FIELD_STRIDE, u_data[0], u_data[1], u_data[2], FIELD_STRIDE, u_old_data[0], u_old_data[1], u_old_data[2], FIELD_STRIDE, u_out[0], u_out[1], u_out[2]);
        }
        return mooney_rivlin_kelvin_voigt_total_residual_3d_i_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, storage[0], storage[1], storage[2], storage[3], storage[4], FIELD_STRIDE, u_data[0], u_data[1], u_data[2], FIELD_STRIDE, u_old_data[0], u_old_data[1], u_old_data[2], FIELD_STRIDE, u_out[0], u_out[1], u_out[2]);
      }
      SFEM_ERROR("mooney_rivlin_kelvin_voigt_total residual does not support spatial dimension %d\n", dim);
      return SFEM_FAILURE;
    });
  }

  int MooneyRivlinKelvinVoigt::team_apply(const Team &team,
                      const real_t *const state,
                      const real_t *const direction,
                      real_t *const out,
                      const ElementScope scope) {

    const real_t *const current = state ? state : impl_->current;
    if (!current || !impl_->previous_state()) {
      SFEM_ERROR("MooneyRivlinKelvinVoigt requires current and previous states\n");
      return SFEM_FAILURE;
    }
    if (auto term = time_scheme_term(impl_->time_scheme); term && scope != ElementScope::SHARED_AND_AURA) {
      if (term->team_apply(team, state, direction, out, scope) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
      team.barrier();
    }

    const auto &mesh = impl_->space->mesh();
    auto points = element_points(mesh);

    return impl_->domains->iterate([&](const OpDomain &domain) {
      const ElementRange range = element_range(*mesh, *domain.block, scope);
      const geom_t *const *adjugate = nullptr;
      const geom_t *determinant = nullptr;
      if (impl_->jacobian_action_uses_affine || domain.element_type == smesh::TET4 || domain.element_type == smesh::TRI3) {
        auto *const cache = static_cast<AffineGeometryCache *>(domain.user_data.get());
        if (!cache) {
          SFEM_ERROR("MooneyRivlinKelvinVoigt affine jacobian action requires cached geometry\n");
          return SFEM_FAILURE;
        }
        if (true) {
          if (!cache->jacobian) {
            SFEM_ERROR("MooneyRivlinKelvinVoigt affine jacobian action requires cached jacobian geometry\n");
            return SFEM_FAILURE;
          }
          adjugate = reinterpret_cast<const geom_t *const *>(
              cache->jacobian->adjugate_components());
          determinant = reinterpret_cast<const geom_t *>(
              cache->jacobian->jacobian_determinant()->data());
        }
      }
      real_t storage[MAX_PARAMETERS];
      parameter_array(*domain.parameters, impl_->time_scheme.get(),
              mesh->spatial_dimension(),
              storage);
      const real_t *const previous = impl_->previous_state();
      const int dim = mesh->spatial_dimension();
      if (dim == 2) {
        static constexpr ptrdiff_t FIELD_STRIDE = 2;
          const real_t *const RSTR u_data[2] = {current + 0, current + 1};
          const real_t *const RSTR u_old_data[2] = {previous + 0, previous + 1};
          const real_t *const RSTR u_direction_data[2] = {direction + 0, direction + 1};
          real_t *const RSTR u_out[2] = {out + 0, out + 1};
        if (impl_->jacobian_action_uses_affine || domain.element_type == smesh::TRI3) {
          return mooney_rivlin_kelvin_voigt_total_jacobian_action_2d_a_msoa_team(domain.element_type, real_type, domain.block->n_elements(), range.begin, range.end, mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], determinant, storage[0], storage[1], storage[2], storage[3], storage[4], FIELD_STRIDE, u_data[0], u_data[1], FIELD_STRIDE, u_old_data[0], u_old_data[1], FIELD_STRIDE, u_direction_data[0], u_direction_data[1], FIELD_STRIDE, u_out[0], u_out[1]);
        }
        return mooney_rivlin_kelvin_voigt_total_jacobian_action_2d_i_msoa_team(domain.element_type, real_type, domain.block->n_elements(), range.begin, range.end, mesh->n_nodes(), element_connectivity(domain), points, storage[0], storage[1], storage[2], storage[3], storage[4], FIELD_STRIDE, u_data[0], u_data[1], FIELD_STRIDE, u_old_data[0], u_old_data[1], FIELD_STRIDE, u_direction_data[0], u_direction_data[1], FIELD_STRIDE, u_out[0], u_out[1]);
      }
      else if (dim == 3) {
        static constexpr ptrdiff_t FIELD_STRIDE = 3;
          const real_t *const RSTR u_data[3] = {current + 0, current + 1, current + 2};
          const real_t *const RSTR u_old_data[3] = {previous + 0, previous + 1, previous + 2};
          const real_t *const RSTR u_direction_data[3] = {direction + 0, direction + 1, direction + 2};
          real_t *const RSTR u_out[3] = {out + 0, out + 1, out + 2};
        if (impl_->jacobian_action_uses_affine || domain.element_type == smesh::TET4) {
          return mooney_rivlin_kelvin_voigt_total_jacobian_action_3d_a_msoa_team(domain.element_type, real_type, domain.block->n_elements(), range.begin, range.end, mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], adjugate[4], adjugate[5], adjugate[6], adjugate[7], adjugate[8], determinant, storage[0], storage[1], storage[2], storage[3], storage[4], FIELD_STRIDE, u_data[0], u_data[1], u_data[2], FIELD_STRIDE, u_old_data[0], u_old_data[1], u_old_data[2], FIELD_STRIDE, u_direction_data[0], u_direction_data[1], u_direction_data[2], FIELD_STRIDE, u_out[0], u_out[1], u_out[2]);
        }
        return mooney_rivlin_kelvin_voigt_total_jacobian_action_3d_i_msoa_team(domain.element_type, real_type, domain.block->n_elements(), range.begin, range.end, mesh->n_nodes(), element_connectivity(domain), points, storage[0], storage[1], storage[2], storage[3], storage[4], FIELD_STRIDE, u_data[0], u_data[1], u_data[2], FIELD_STRIDE, u_old_data[0], u_old_data[1], u_old_data[2], FIELD_STRIDE, u_direction_data[0], u_direction_data[1], u_direction_data[2], FIELD_STRIDE, u_out[0], u_out[1], u_out[2]);
      }
      SFEM_ERROR("mooney_rivlin_kelvin_voigt_total jacobian_action does not support spatial dimension %d\n", dim);
      return SFEM_FAILURE;
    });
  }

  int MooneyRivlinKelvinVoigt::apply(const real_t *const x,
                      const real_t *const h,
                      real_t *const out) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::apply");
    return op_team_region(*this, impl_->space->n_dofs(), [&](const Team &team) {
      return team_apply(team, x, h, out, ElementScope::ALL);
    });
  }

  bool MooneyRivlinKelvinVoigt::team_supported() const {
    auto term = time_scheme_term(impl_->time_scheme);
    return !term || term->team_supported();
  }

  int MooneyRivlinKelvinVoigt::team_prepare() {
    impl_->domains->prepare_views();
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->team_prepare() != SFEM_SUCCESS) return SFEM_FAILURE;
    }
    impl_->domains->prepare_sharing(*impl_->space->mesh());
    if (!impl_->inexact.assembled() && impl_->space->has_packed_mesh()) {
      auto mesh = impl_->space->packed_mesh();
      impl_->domains->iterate([&](const OpDomain &domain) {
        const int block = packed_block_id_for_domain(*mesh, domain);
        if (block >= 0) impl_->inexact.packed_view(*mesh, block, 3);
        return SFEM_SUCCESS;
      });
    }
    return SFEM_SUCCESS;
  }

  void MooneyRivlinKelvinVoigt::set_field(const char *name,
                           const std::shared_ptr<Buffer<real_t>> &values,
                           const int component) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::set_field");
    if (component != 0 || std::strcmp(name, "previous") != 0) {
      SFEM_ERROR("MooneyRivlinKelvinVoigt supports set_field(\"previous\", buffer, 0)\n");
      return;
    }
    impl_->previous_buffer = values;
    impl_->previous = values->data();
  }

  void MooneyRivlinKelvinVoigt::set_value_in_block(const std::string &block_name,
                  const std::string &var_name,
                  const real_t value) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::set_value_in_block");
    impl_->domains->set_value_in_block(block_name, material_parameter(var_name), value);
  }

  std::shared_ptr<Op> MooneyRivlinKelvinVoigt::derefine(const std::shared_ptr<FunctionSpace> &space) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::derefine");
    auto ret = std::make_shared<MooneyRivlinKelvinVoigt>(space);
    if (impl_->time_scheme) {
      auto coarse_scheme = derefine_time_scheme(impl_->time_scheme, space);
      if (!coarse_scheme) return nullptr;
      ret->set_time_scheme(coarse_scheme);
    }
    ret->impl_->residual_uses_affine = impl_->residual_uses_affine;
    ret->impl_->jacobian_action_uses_affine = impl_->jacobian_action_uses_affine;
    if (ret->initialize(impl_->domains->block_names()) != SFEM_SUCCESS) return nullptr;
    for (const auto &entry : impl_->domains->domains()) {
      for (int i = 0; i < N_DEFINED_MATERIAL_PARAMETERS; ++i) {
        ret->set_value_in_block(entry.first,
                                MATERIAL_PARAMETER_NAMES[i],
                                entry.second.parameters->require_real_value(MATERIAL_PARAMETER_NAMES[i]));
      }
    }
    return ret;
  }

  void MooneyRivlinKelvinVoigt::set_option(const std::string &name, const bool val) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::set_option");
    AffineOption options[] = {
      {"ASSUME_AFFINE_RESIDUAL", &impl_->residual_uses_affine},
      {"residual_assume_affine", &impl_->residual_uses_affine},
      {"ASSUME_AFFINE_GRADIENT", &impl_->residual_uses_affine},
      {"gradient_assume_affine", &impl_->residual_uses_affine},
      {"ASSUME_AFFINE_JACOBIAN_ACTION", &impl_->jacobian_action_uses_affine},
      {"jacobian_action_assume_affine", &impl_->jacobian_action_uses_affine},
      {"ASSUME_AFFINE_APPLY", &impl_->jacobian_action_uses_affine},
      {"apply_assume_affine", &impl_->jacobian_action_uses_affine},
    };
    const bool matched = set_affine_option(name, val, options, sizeof(options) / sizeof(options[0]));
    if (matched && val && impl_->domains) {
      const bool needs_affine_jacobian =
          (impl_->residual_uses_affine && true) ||
          (impl_->jacobian_action_uses_affine && true);
      const bool needs_a_met_soa =
          (impl_->residual_uses_affine && false) ||
          (impl_->jacobian_action_uses_affine && false);
      const bool needs_affine_metric_aos =
          (impl_->residual_uses_affine && false) ||
          (impl_->jacobian_action_uses_affine && false);
      if (cache_affine_geometry(impl_->space,
                                      *impl_->domains,
                                      needs_affine_jacobian,
                                      needs_a_met_soa,
                                      needs_affine_metric_aos) != SFEM_SUCCESS) {
        SFEM_ERROR("MooneyRivlinKelvinVoigt failed to cache affine geometry\n");
      }
    }
  }

  void MooneyRivlinKelvinVoigt::set_time_scheme(const std::shared_ptr<TimeScheme> &scheme) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::set_time_scheme");
    if (impl_->time_scheme) {
      impl_->time_scheme->release(this);
    }
    impl_->time_scheme = scheme;
    if (scheme) {
      scheme->claim(this);
    }
  }

#ifdef SFEM_ENABLE_RYAML
  std::shared_ptr<Op> MooneyRivlinKelvinVoigt::create_from_yaml(const std::shared_ptr<FunctionSpace> &space,
                                                 const ryml::ConstNodeRef             &node) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::create_from_yaml");
    auto ret = std::make_shared<MooneyRivlinKelvinVoigt>(space);

    std::vector<std::string> block_names;
    if (node.has_child("blocks")) {
      for (auto block : node["blocks"].children()) {
        if (block.has_child("name")) {
          block_names.push_back(yaml_read_string(block["name"]));
        }
      }
    }

    AffineOption options[] = {
      {"ASSUME_AFFINE_RESIDUAL", &ret->impl_->residual_uses_affine},
      {"residual_assume_affine", &ret->impl_->residual_uses_affine},
      {"ASSUME_AFFINE_GRADIENT", &ret->impl_->residual_uses_affine},
      {"gradient_assume_affine", &ret->impl_->residual_uses_affine},
      {"ASSUME_AFFINE_JACOBIAN_ACTION", &ret->impl_->jacobian_action_uses_affine},
      {"jacobian_action_assume_affine", &ret->impl_->jacobian_action_uses_affine},
      {"ASSUME_AFFINE_APPLY", &ret->impl_->jacobian_action_uses_affine},
      {"apply_assume_affine", &ret->impl_->jacobian_action_uses_affine},
    };
    read_affine_options(node, options, sizeof(options) / sizeof(options[0]));

    if (ret->initialize(block_names) != SFEM_SUCCESS) {
      return nullptr;
    }

    real_t defaults[N_MATERIAL_PARAMETERS];
    material_defaults(defaults);
    real_t top_values[N_MATERIAL_PARAMETERS];
    copy_material_parameters(defaults, top_values);
    if (material_from_yaml(node, defaults, top_values)) {
      set_material(*ret->impl_->domains, top_values);
    }

    if (node.has_child("blocks")) {
      for (auto block : node["blocks"].children()) {
        if (!block.has_child("name")) {
          continue;
        }

        real_t block_values[N_MATERIAL_PARAMETERS];
        copy_material_parameters(top_values, block_values);
        if (!material_from_yaml(block, top_values, block_values)) {
          continue;
        }

        const std::string block_name = yaml_read_string(block["name"]);
        set_material_in_block(*ret->impl_->domains, block_name, block_values);
      }
    }

    return ret;
  }
#endif  // SFEM_ENABLE_RYAML

  int MooneyRivlinKelvinVoigt::hessian_crs(const real_t *const /*state*/,
              const count_t *const /*rowptr*/,
              const idx_t *const /*colidx*/,
              real_t *const /*values*/) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::hessian_crs");
    return SFEM_FAILURE;
  }

  int MooneyRivlinKelvinVoigt::hessian_bsr(const real_t *const x,
              const count_t *const rowptr,
              const idx_t *const colidx,
              real_t *const values) {
    return hessian_bsr_typed(x, rowptr, colidx, smesh::SMESH_DEFAULT, values);
  }

  int MooneyRivlinKelvinVoigt::hessian_bsr_typed(const real_t *const state,
              const count_t *const rowptr,
              const idx_t *const colidx,
              const enum smesh::PrimitiveType values_type,
              void *const values) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::hessian_bsr");
    if (check_graph(impl_->bsr_graph, rowptr, colidx, impl_->space->n_dofs() / impl_->space->block_size()) != SFEM_SUCCESS) {
      SFEM_ERROR("MooneyRivlinKelvinVoigt::hessian_bsr: the graph is malformed; the assembly kernels assume it is not\n");
      return SFEM_FAILURE;
    }
    const real_t *const current = state ? state : impl_->current;
    if (!current || !impl_->previous_state()) {
      SFEM_ERROR("MooneyRivlinKelvinVoigt requires current and previous states\n");
      return SFEM_FAILURE;
    }
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->hessian_bsr_typed(current, rowptr, colidx, values_type, values) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    return impl_->domains->iterate([&](const OpDomain &domain) {
      real_t storage[MAX_PARAMETERS];
      parameter_array(*domain.parameters, impl_->time_scheme.get(),
              mesh->spatial_dimension(),
              storage);
      const real_t *const previous = impl_->previous_state();
      const geom_t *const *adjugate = nullptr;
      const geom_t *determinant = nullptr;
      if (domain.element_type == smesh::TET4 || domain.element_type == smesh::TRI3) {
        auto cache = std::static_pointer_cast<AffineGeometryCache>(
            domain.user_data);
        if (!cache || !cache->jacobian) {
          SFEM_ERROR("mooney_rivlin_kelvin_voigt_total affine hessian_bsr requires cached geometry\n");
          return SFEM_FAILURE;
        }
        adjugate = reinterpret_cast<const geom_t *const *>(
            cache->jacobian->adjugate_components());
        determinant = reinterpret_cast<const geom_t *>(
            cache->jacobian->jacobian_determinant()->data());
      }
      const int dim = mesh->spatial_dimension();
      if (dim == 2) {
        static constexpr ptrdiff_t FIELD_STRIDE = 2;
          const real_t *const RSTR u_data[2] = {current + 0, current + 1};
          const real_t *const RSTR u_old_data[2] = {previous + 0, previous + 1};
        if (domain.element_type == smesh::TRI3) {
          return mooney_rivlin_kelvin_voigt_total_hessian_bsr_2d_a_msoa(domain.element_type, real_type, values_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], determinant, storage[0], storage[1], storage[2], storage[3], storage[4], FIELD_STRIDE, u_data[0], u_data[1], FIELD_STRIDE, u_old_data[0], u_old_data[1], rowptr, colidx, values);
        }
        return mooney_rivlin_kelvin_voigt_total_hessian_bsr_2d_i_msoa(domain.element_type, real_type, values_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, storage[0], storage[1], storage[2], storage[3], storage[4], FIELD_STRIDE, u_data[0], u_data[1], FIELD_STRIDE, u_old_data[0], u_old_data[1], rowptr, colidx, values);
      }
      else if (dim == 3) {
        static constexpr ptrdiff_t FIELD_STRIDE = 3;
          const real_t *const RSTR u_data[3] = {current + 0, current + 1, current + 2};
          const real_t *const RSTR u_old_data[3] = {previous + 0, previous + 1, previous + 2};
        if (domain.element_type == smesh::TET4) {
          return mooney_rivlin_kelvin_voigt_total_hessian_bsr_3d_a_msoa(domain.element_type, real_type, values_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], adjugate[4], adjugate[5], adjugate[6], adjugate[7], adjugate[8], determinant, storage[0], storage[1], storage[2], storage[3], storage[4], FIELD_STRIDE, u_data[0], u_data[1], u_data[2], FIELD_STRIDE, u_old_data[0], u_old_data[1], u_old_data[2], rowptr, colidx, values);
        }
        return mooney_rivlin_kelvin_voigt_total_hessian_bsr_3d_i_msoa(domain.element_type, real_type, values_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, storage[0], storage[1], storage[2], storage[3], storage[4], FIELD_STRIDE, u_data[0], u_data[1], u_data[2], FIELD_STRIDE, u_old_data[0], u_old_data[1], u_old_data[2], rowptr, colidx, values);
      }
      SFEM_ERROR("mooney_rivlin_kelvin_voigt_total hessian_bsr does not support spatial dimension %d\n", dim);
      return SFEM_FAILURE;
    });
  }


  int MooneyRivlinKelvinVoigt::value(const real_t *, real_t *const) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::value");
    // `Op::value` is pure virtual, so this has to exist -- but there is no
    // scalar this operator can correctly return.  Its 0-form is a norm, and a
    // norm of *its* residual is not the system's: whatever else contributes to
    // the residual, forcing included, is missing from it.  `Function::value`
    // sees the NODE_WISE declaration above and reduces over the residual it
    // assembles instead, so it never reaches here.  A direct caller gets told
    // rather than handed a number that is wrong by however much the rest of
    // the system contributes.
    return SFEM_FAILURE;
  }

  namespace {
    //! The store for a domain's element: the generated unit of that element, the
    //! library's container for the options' encoding.
    std::unique_ptr<InexactStore> create_inexact_store(const smesh::ElemType element_type,
                                                       const ptrdiff_t nelements,
                                                       const int level,
                                                       const InexactOptions &options) {
      switch (element_type) {
        case smesh::HEX8:
          return inexact::create_store<codegen::mooney_rivlin_kelvin_voigt_total_hex8_inexact>(nelements, level, options);
        case smesh::PROTEUS_HEX8:
          return inexact::create_store<codegen::mooney_rivlin_kelvin_voigt_total_proteus_hex8_inexact>(nelements, level, options);
        case smesh::TET10:
          return inexact::create_store<codegen::mooney_rivlin_kelvin_voigt_total_tet10_inexact>(nelements, level, options);
        case smesh::TET4:
          return inexact::create_store<codegen::mooney_rivlin_kelvin_voigt_total_tet4_inexact>(nelements, level, options);
        default:
          return nullptr;
      }
    }

    bool inexact_element(const smesh::ElemType element_type) {
      switch (element_type) {
        case smesh::HEX8:
        case smesh::PROTEUS_HEX8:
        case smesh::TET10:
        case smesh::TET4:
          return true;
        default:
          return false;
      }
    }
  }  // namespace

  bool MooneyRivlinKelvinVoigt::inexact_supported() const {
    if (impl_->space->mesh()->spatial_dimension() != 3) return false;
    for (const auto &entry : impl_->domains->domains()) {
      if (!inexact_element(impl_->domains->iterated_type(entry.second))) return false;
    }
    return true;
  }

  bool MooneyRivlinKelvinVoigt::tangent_is_symmetric() const { return false; }

  void MooneyRivlinKelvinVoigt::set_inexact_options(const InexactOptions &options) {
    options.validate();
    impl_->inexact.options = options;
    impl_->inexact.stores.clear();
    impl_->inexact.bsr.reset();
  }

  std::size_t MooneyRivlinKelvinVoigt::inexact_bytes() const { return impl_->inexact.bytes(); }

  int MooneyRivlinKelvinVoigt::inexact_diag(real_t *const diag) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::inexact_diag");
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->hessian_diag(impl_->inexact.state, diag) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
    if (impl_->inexact.assembled()) return impl_->inexact.diagonal_bsr(diag);
    return impl_->domains->iterate([&](const OpDomain &domain) {
      auto store = impl_->inexact.stores.find(domain.block.get());
      if (store == impl_->inexact.stores.end() || !store->second) {
        SFEM_ERROR("MooneyRivlinKelvinVoigt::inexact_diag requires inexact_update first\n");
        return SFEM_FAILURE;
      }
      store->second->diagonal(domain.block->n_elements(), element_connectivity(domain), 3, diag);
      return SFEM_SUCCESS;
    },
    [&](const OpDomain &domain) { return domain.macro->affine || !(impl_->jacobian_action_uses_affine || domain.element_type == smesh::TET4); });
  }

  bool MooneyRivlinKelvinVoigt::set_inexact_extra(const inexact::DiagonalExtra *extra, const bool overwrite) {
    return impl_->inexact.set_extra(extra, overwrite);
  }

  bool MooneyRivlinKelvinVoigt::inexact_bsr(const count_t *const rowptr,
                const idx_t *const colidx,
                const enum smesh::PrimitiveType values_type,
                void *const values) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::inexact_bsr");
    if (!impl_->inexact.add_blocks(rowptr, colidx, values_type, values)) return false;
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->hessian_bsr_typed(impl_->inexact.state, rowptr, colidx, values_type, values) != SFEM_SUCCESS) {
        SFEM_ERROR("MooneyRivlinKelvinVoigt::inexact_bsr: the time scheme's inertia failed\n");
      }
    }
    return true;
  }

  int MooneyRivlinKelvinVoigt::inexact_update(const real_t *const x) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::inexact_update");
    impl_->inexact.state = x;
    if (impl_->inexact.assembled()) {
      // The material's tangent alone: the inertia is applied beside the store (inexact_apply).
      impl_->inexact.assembles_window_rows = false;
      inexact::OpState::Inertia inertia;
      if (auto term = time_scheme_term(impl_->time_scheme)) {
        inertia.diagonal = term->hessian_is_diagonal();
        inertia.add_diagonal = [term, x](real_t *const d) { return term->hessian_diag(x, d); };
      }
      return impl_->inexact.update_bsr(
          impl_->space->element_node_graph(execution_space()),
          tangent_is_symmetric(),
          [&](const count_t *rowptr, const idx_t *colidx, smesh::PrimitiveType type, void *values) {
            const InertiaLeftOut material_only;
            return hessian_bsr_typed(x, rowptr, colidx, type, values);
          }, inertia);
    }
    return fill_stores(x, nullptr);
  }

  bool MooneyRivlinKelvinVoigt::element_tangents_supported() const {
    if (!inexact_supported() || !tangent_is_symmetric()) return false;
    for (const auto &entry : impl_->domains->domains()) {
      if (!inexact::sums_elements(entry.second.element_type)) return false;
    }
    if (auto term = time_scheme_term(impl_->time_scheme)) return term->hessian_is_diagonal();
    return true;
  }

  int MooneyRivlinKelvinVoigt::element_tangents(const real_t *const x, const inexact::ElementTangents &out) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::element_tangents");
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (!out.diagonal || term->hessian_diag(x, out.diagonal) != SFEM_SUCCESS) return SFEM_FAILURE;
    }
    return fill_stores(x, &out);
  }

  int MooneyRivlinKelvinVoigt::fill_stores(const real_t *const x, const inexact::ElementTangents *const sums) {
    auto mesh = impl_->space->mesh();
    const InexactOptions options = sums ? inexact::OpState::sum_options() : impl_->inexact.options;
    return impl_->domains->iterate([&](const OpDomain &domain) {
      auto &store = (sums ? impl_->inexact.sums : impl_->inexact.stores)[domain.block.get()];
      if (!store) {
        store = create_inexact_store(domain.element_type, domain.block->n_elements(), domain.macro ? domain.macro->level : 0, options);
        if (!store) {
          SFEM_ERROR("MooneyRivlinKelvinVoigt has no stored tangent for element %d\n", (int)domain.element_type);
          return SFEM_FAILURE;
        }
      }
      const real_t parameters[5] = {
          domain.parameters->require_real_value("eta_b"),
          domain.parameters->require_real_value("eta_s"),
          domain.parameters->require_real_value("lmbda"),
          domain.parameters->require_real_value("mu"),
          impl_->time_scheme ? impl_->time_scheme->shift() : domain.parameters->require_real_value("u_dt_shift")};
      inexact::SetupInput input;
      input.nelements = domain.block->n_elements();
      input.elements = element_connectivity(domain);
      auto cache = std::static_pointer_cast<AffineGeometryCache>(domain.user_data);
      if ((impl_->jacobian_action_uses_affine || domain.element_type == smesh::TET4) && cache && cache->jacobian) {
        input.adjugate = reinterpret_cast<const geom_t *const *>(cache->jacobian->adjugate_components());
        input.determinant = reinterpret_cast<const geom_t *>(cache->jacobian->jacobian_determinant()->data());
      } else {
        input.points = element_points(mesh);
      }
      input.parameters = parameters;
      input.u_stride = 3;
      input.u = x;
      input.z = impl_->previous_state();
      if (sums) input.sums = sums->of_block(domain.block.get());
      store->update(input);
      return SFEM_SUCCESS;
    },
    [&](const OpDomain &domain) { return domain.macro->affine || !(impl_->jacobian_action_uses_affine || domain.element_type == smesh::TET4); });
  }

  int MooneyRivlinKelvinVoigt::team_inexact_apply(const Team &team,
                      const real_t *const h,
                      real_t *const out,
                      const ElementScope scope) {
    // The assembled store holds the material's tangent, a diagonal inertia in its pass
    // (inertia_fused); any other inertia goes first, as in the stores' order. Its rows read every
    // column, so the halves of a distributed product take it with the interface, once the
    // halo is in.
    if (impl_->inexact.assembled()) {
      if (!impl_->inexact.inertia_fused) {
      if (auto term = time_scheme_term(impl_->time_scheme); term && scope != ElementScope::SHARED_AND_AURA) {
        if (term->team_apply(team, impl_->inexact.state, h, out, scope) != SFEM_SUCCESS) {
          return SFEM_FAILURE;
        }
        team.barrier();
      }
      }
      if (scope != ElementScope::OWNED_NOT_SHARED) impl_->inexact.team_apply_bsr(team, h, out);
      return SFEM_SUCCESS;
    }
    if (auto term = time_scheme_term(impl_->time_scheme); term && scope != ElementScope::SHARED_AND_AURA) {
      if (term->team_apply(team, impl_->inexact.state, h, out, scope) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
      team.barrier();
    }
    const auto &mesh = impl_->space->mesh();
    int domain_index = 0;
    return impl_->domains->iterate([&](const OpDomain &domain) {
      const ElementRange range = element_range(*mesh, *domain.block, scope);
      auto store = impl_->inexact.stores.find(domain.block.get());
      if (store == impl_->inexact.stores.end() || !store->second) {
        SFEM_ERROR("MooneyRivlinKelvinVoigt::inexact_apply requires inexact_update first\n");
        return SFEM_FAILURE;
      }
      if (domain_index++ > 0) team.barrier();
      inexact::PackedView view;
      const inexact::PackedView *packed = nullptr;
      if (impl_->space->has_packed_mesh()) {
        const auto &mesh = impl_->space->packed_mesh();
        const int block = packed_block_id_for_domain(*mesh, domain);
        if (block >= 0) {
          view = impl_->inexact.packed_view(*mesh, block, 3);
          packed = &view;
        }
      }
      const auto marks = domain.sharing->of(range, mesh->n_nodes());
      const inexact::SharedNodes shared{marks.threads, marks.shared};
      store->second->team_apply(
          team, domain.block->n_elements(), range.begin, range.end, element_connectivity(domain), packed, shared, 3, h, out);
      return SFEM_SUCCESS;
    },
    [&](const OpDomain &domain) { return domain.macro->affine || !(impl_->jacobian_action_uses_affine || domain.element_type == smesh::TET4); });
  }

  int MooneyRivlinKelvinVoigt::inexact_apply(const real_t *const h, real_t *const out) {
    SFEM_TRACE_SCOPE("MooneyRivlinKelvinVoigt::inexact_apply");
    return op_team_region(*this, impl_->space->n_dofs(), [&](const Team &team) {
      return team_inexact_apply(team, h, out, ElementScope::ALL);
    });
  }
}  // namespace sfem
