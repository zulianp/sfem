#include "sfem_ContinuedMooneyRivlinProny.hpp"
#include "sfem_ContinuedMooneyRivlinProny_c_abi.hpp"
#include "packed_thread_scratch.hpp"
#include "smesh_env.hpp"

#include "element_share.hpp"
#include "sfem_fixed_chunks.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_ElasticModuli.hpp"
#include "sfem_MultiDomainOp.hpp"
#include "sfem_DerefinedTimeScheme.hpp"
#include "sfem_OpTracer.hpp"
#include "sfem_NodeSharing.hpp"
#include "sfem_NodeToElementMaps.hpp"
#include "sfem_Parameters.hpp"
#include "smesh_kernel_data.hpp"
#include "smesh_mesh.hpp"
#include "sfem_InexactStore.hpp"
#include "sfem_NodeSharing.hpp"
#include "continued_mooney_rivlin_prony_hex27_inexact.hpp"
#include "continued_mooney_rivlin_prony_hex8_inexact.hpp"
#include "continued_mooney_rivlin_prony_proteus_hex27_inexact.hpp"
#include "continued_mooney_rivlin_prony_proteus_hex8_inexact.hpp"
#include "continued_mooney_rivlin_prony_tet10_inexact.hpp"
#include "continued_mooney_rivlin_prony_tet4_inexact.hpp"
#include "sfem_RelaxationGroups.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>



namespace sfem {
  namespace {
    void seed_parameters(Parameters &parameters) {
      parameters.set_value("C01", 0);
      parameters.set_value("C10", 1);
      parameters.set_value("K", 1);
      parameters.set_value("Jc", 0.20000000000000001);
      parameters.set_value("Jmin", -1);
    }

    //! The relaxation groups the material declares, per spatial dimension.
    std::vector<RelaxationGroupDeclaration> relaxation_declarations(const int dim) {
      switch (dim) {
        case 2:
          return {{"iso", "iso_history", "iso_stress", 3}};
        case 3:
          return {{"iso", "iso_history", "iso_stress", 6}};
        default:
          break;
      }
      SFEM_ERROR("ContinuedMooneyRivlinProny declares no relaxation groups in dimension %d\n", dim);
      return {};
    }

    //! The points of the rule an element's kernels integrate with, which is
    //! where its history lives.  Every kernel of an element reads one rule, so
    //! the history the energy kernels read is the one the output kernel wrote.
    int quadrature_points(const smesh::ElemType element_type) {
      switch (element_type) {
        case smesh::TRI3:
          return 1;
        case smesh::QUAD4:
          return 4;
        case smesh::TET4:
          return 1;
        case smesh::TET10:
          return 11;
        case smesh::HEX8:
          return 8;
        case smesh::HEX27:
          return 64;
        case smesh::PROTEUS_QUAD4:
          return 4;
        case smesh::PROTEUS_HEX8:
          return 8;
        case smesh::PROTEUS_HEX27:
          return 64;
        default:
          break;
      }
      SFEM_ERROR("ContinuedMooneyRivlinProny has no integration-point history for this element type\n");
      return 0;
    }

    //! The part of the time discretisation that is not in this material's form:
    //! the inertia.  It is a *potential* here, because this operator's 0-form
    //! is one, so it reaches `value_steps` as well as `gradient` -- the energy
    //! merit and the residual have to describe the same problem, or a line
    //! search minimises something the Newton step is not solving.
    std::shared_ptr<Op> time_scheme_term(const std::shared_ptr<TimeScheme> &scheme) {
      return scheme && !InertiaLeftOut::active() ? scheme->inertia_op() : nullptr;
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
      values[0] = 0;
      values[1] = 1;
      values[2] = 1;
      values[3] = 0.20000000000000001;
      values[4] = -1;
    }

    // derefine copies the parameters by name, with or without YAML.
    [[maybe_unused]] constexpr int N_DEFINED_MATERIAL_PARAMETERS = 5;
    [[maybe_unused]] constexpr int N_MATERIAL_PARAMETERS = 5;
    [[maybe_unused]] static const char *const MATERIAL_PARAMETER_NAMES[N_MATERIAL_PARAMETERS] = {"C01", "C10", "K", "Jc", "Jmin"};
    // Another name a parameter is given by, empty where it has none.
    [[maybe_unused]] static const char *const MATERIAL_PARAMETER_ALIASES[N_MATERIAL_PARAMETERS] = {"", "", "", "", ""};

    // The parameter's own name.  A name that is none of them would be kept and never read.
    [[maybe_unused]] const char *material_parameter(const std::string &name) {
      for (int i = 0; i < N_DEFINED_MATERIAL_PARAMETERS; ++i) {
        if (name == MATERIAL_PARAMETER_NAMES[i] || (*MATERIAL_PARAMETER_ALIASES[i] && name == MATERIAL_PARAMETER_ALIASES[i])) {
          return MATERIAL_PARAMETER_NAMES[i];
        }
      }
      SFEM_ERROR("ContinuedMooneyRivlinProny has no parameter %s\n", name.c_str());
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
      std::shared_ptr<smesh::JacobianAdjugateAndDeterminant> jacobian_soa;

      //! The bytes of the layouts it built.
      std::size_t bytes() const {
        std::size_t total = 0;
        if (jacobian_soa) {
          total += jacobian_soa->jacobian_adjugate_SoA()->nbytes() + jacobian_soa->jacobian_determinant()->nbytes();
        }
        return total;
      }
        };

    //! Whether this element leaves the operator no choice of geometry.
    //!
    //! A constant-P1 simplex publishes no isoparametric kernel -- its affine
    //! kernel computes the same numbers on a constant Jacobian -- so the
    //! operator takes the affine route for it whatever the caller asked, and
    //! has to have cached the adjugate it reads.  Every other element still
    //! caches only when asked, which is what keeps an isoparametric run from
    //! paying for geometry it never reads.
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
                                  const bool requested) {
      auto mesh = space->mesh();
      const auto needed = [&](const smesh::ElemType element_type) {
        return requested || geometry_is_forced_affine(element_type);
      };
      return domains.cache_geometry(mesh, needed, [&](OpDomain &domain,
                                                      const std::shared_ptr<smesh::Mesh> &mesh,
                                                      const smesh::block_idx_t block_id) {
        auto cache = std::make_shared<AffineGeometryCache>();
        cache->jacobian_soa = smesh::JacobianAdjugateAndDeterminant::create_SoA(
            mesh, smesh::MEMORY_SPACE_HOST, block_id);
        if (!cache->jacobian_soa) {
          return SFEM_FAILURE;
        }
        domain.user_data = std::static_pointer_cast<void>(cache);
        return SFEM_SUCCESS;
      });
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

  class ContinuedMooneyRivlinProny::Impl {
  public:
    explicit Impl(const std::shared_ptr<FunctionSpace> &space) : space(space) {}

    std::shared_ptr<FunctionSpace> space;
    std::shared_ptr<MultiDomainOp> domains;
    std::shared_ptr<TimeScheme> time_scheme;
    std::shared_ptr<RelaxationGroups> relaxation;
    std::unique_ptr<real_t[]> element_values;
    ptrdiff_t element_capacity{0};
    bool objective_uses_affine{false};
    bool gradient_uses_affine{false};
    bool apply_uses_affine{false};
    bool use_packed_two_pass{false};
    std::vector<SharedBuffer<real_t>> packed_ghost_buf;
    CheckedGraph crs_graph;
    CheckedGraph bsr_graph;
    NodeToElementMaps node_to_element;  // the host's owner-computes BSR assembly
    inexact::OpState inexact;
    bool project_tangent{false};
  };

  std::unique_ptr<Op> ContinuedMooneyRivlinProny::create(const std::shared_ptr<FunctionSpace> &space) {
    const ptrdiff_t expected_block_size =
        block_size_for_dim(space->mesh()->spatial_dimension());
    if (space->block_size() != expected_block_size) {
      SFEM_ERROR("ContinuedMooneyRivlinProny requires block_size=%ld\n",
                       static_cast<long>(expected_block_size));
      return nullptr;
    }
    auto op = std::make_unique<ContinuedMooneyRivlinProny>(space);
    op->initialize();
    return op;
  }

  ContinuedMooneyRivlinProny::ContinuedMooneyRivlinProny(const std::shared_ptr<FunctionSpace> &space)
    : impl_(std::make_unique<Impl>(space)) {}
  ContinuedMooneyRivlinProny::~ContinuedMooneyRivlinProny() = default;

  ptrdiff_t ContinuedMooneyRivlinProny::n_dofs_domain() const { return impl_->space->n_dofs(); }
  ptrdiff_t ContinuedMooneyRivlinProny::n_dofs_image() const { return impl_->space->n_dofs(); }

    double ContinuedMooneyRivlinProny::flops_value() const {
    double total = 0;
    if (!impl_->domains) {
      return total;
    }

    const int dim = impl_->space->mesh()->spatial_dimension();
    impl_->domains->iterate([&](const OpDomain &domain) {
      const ptrdiff_t nelements = domain.block->n_elements();
      if (dim == 2) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = continued_mooney_rivlin_prony_objective_2d_soa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->objective_uses_affine ? sfem::codegen::KernelDiagnostics_total_flops_affine_mesh(diagnostics, nelements) : sfem::codegen::KernelDiagnostics_total_flops_isoparametric_mesh(diagnostics, nelements);
          }
        }
      }
      if (dim == 3) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = continued_mooney_rivlin_prony_objective_3d_soa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->objective_uses_affine ? sfem::codegen::KernelDiagnostics_total_flops_affine_mesh(diagnostics, nelements) : sfem::codegen::KernelDiagnostics_total_flops_isoparametric_mesh(diagnostics, nelements);
          }
        }
      }
      return SFEM_SUCCESS;
    });

    return total;
  }

    size_t ContinuedMooneyRivlinProny::memory_traffic_bytes_value() const {
    size_t total = 0;
    if (!impl_->domains) {
      return total;
    }

    const int dim = impl_->space->mesh()->spatial_dimension();
    impl_->domains->iterate([&](const OpDomain &domain) {
      const ptrdiff_t nelements = domain.block->n_elements();
      if (dim == 2) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = continued_mooney_rivlin_prony_objective_2d_soa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->objective_uses_affine ? sfem::codegen::KernelDiagnostics_total_bytes_affine_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t)) : sfem::codegen::KernelDiagnostics_total_bytes_isoparametric_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t));
          }
        }
      }
      if (dim == 3) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = continued_mooney_rivlin_prony_objective_3d_soa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->objective_uses_affine ? sfem::codegen::KernelDiagnostics_total_bytes_affine_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t)) : sfem::codegen::KernelDiagnostics_total_bytes_isoparametric_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t));
          }
        }
      }
      return SFEM_SUCCESS;
    });

    return total;
  }

    double ContinuedMooneyRivlinProny::flops_gradient() const {
    double total = 0;
    if (!impl_->domains) {
      return total;
    }

    const int dim = impl_->space->mesh()->spatial_dimension();
    impl_->domains->iterate([&](const OpDomain &domain) {
      const ptrdiff_t nelements = domain.block->n_elements();
      if (dim == 2) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = continued_mooney_rivlin_prony_gradient_2d_soa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->gradient_uses_affine ? sfem::codegen::KernelDiagnostics_total_flops_affine_mesh(diagnostics, nelements) : sfem::codegen::KernelDiagnostics_total_flops_isoparametric_mesh(diagnostics, nelements);
          }
        }
      }
      if (dim == 3) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = continued_mooney_rivlin_prony_gradient_3d_soa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->gradient_uses_affine ? sfem::codegen::KernelDiagnostics_total_flops_affine_mesh(diagnostics, nelements) : sfem::codegen::KernelDiagnostics_total_flops_isoparametric_mesh(diagnostics, nelements);
          }
        }
      }
      return SFEM_SUCCESS;
    });

    return total;
  }

    size_t ContinuedMooneyRivlinProny::memory_traffic_bytes_gradient() const {
    size_t total = 0;
    if (!impl_->domains) {
      return total;
    }

    const int dim = impl_->space->mesh()->spatial_dimension();
    impl_->domains->iterate([&](const OpDomain &domain) {
      const ptrdiff_t nelements = domain.block->n_elements();
      if (dim == 2) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = continued_mooney_rivlin_prony_gradient_2d_soa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->gradient_uses_affine ? sfem::codegen::KernelDiagnostics_total_bytes_affine_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t)) : sfem::codegen::KernelDiagnostics_total_bytes_isoparametric_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t));
          }
        }
      }
      if (dim == 3) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = continued_mooney_rivlin_prony_gradient_3d_soa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->gradient_uses_affine ? sfem::codegen::KernelDiagnostics_total_bytes_affine_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t)) : sfem::codegen::KernelDiagnostics_total_bytes_isoparametric_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t));
          }
        }
      }
      return SFEM_SUCCESS;
    });

    return total;
  }

    double ContinuedMooneyRivlinProny::flops_apply() const {
    double total = 0;
    if (!impl_->domains) {
      return total;
    }

    const int dim = impl_->space->mesh()->spatial_dimension();
    impl_->domains->iterate([&](const OpDomain &domain) {
      const ptrdiff_t nelements = domain.block->n_elements();
      if (dim == 2) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = continued_mooney_rivlin_prony_apply_2d_soa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->apply_uses_affine ? sfem::codegen::KernelDiagnostics_total_flops_affine_mesh(diagnostics, nelements) : sfem::codegen::KernelDiagnostics_total_flops_isoparametric_mesh(diagnostics, nelements);
          }
        }
      }
      if (dim == 3) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = continued_mooney_rivlin_prony_apply_3d_soa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->apply_uses_affine ? sfem::codegen::KernelDiagnostics_total_flops_affine_mesh(diagnostics, nelements) : sfem::codegen::KernelDiagnostics_total_flops_isoparametric_mesh(diagnostics, nelements);
          }
        }
      }
      return SFEM_SUCCESS;
    });

    return total;
  }

    size_t ContinuedMooneyRivlinProny::memory_traffic_bytes_apply() const {
    size_t total = 0;
    if (!impl_->domains) {
      return total;
    }

    const int dim = impl_->space->mesh()->spatial_dimension();
    impl_->domains->iterate([&](const OpDomain &domain) {
      const ptrdiff_t nelements = domain.block->n_elements();
      if (dim == 2) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = continued_mooney_rivlin_prony_apply_2d_soa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->apply_uses_affine ? sfem::codegen::KernelDiagnostics_total_bytes_affine_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t)) : sfem::codegen::KernelDiagnostics_total_bytes_isoparametric_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t));
          }
        }
      }
      if (dim == 3) {
        {
          const sfem::codegen::KernelDiagnostics *const diagnostics = continued_mooney_rivlin_prony_apply_3d_soa_diagnostics(domain.element_type);
          if (diagnostics) {
            total += impl_->apply_uses_affine ? sfem::codegen::KernelDiagnostics_total_bytes_affine_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t)) : sfem::codegen::KernelDiagnostics_total_bytes_isoparametric_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t));
          }
        }
      }
      return SFEM_SUCCESS;
    });

    return total;
  }

  int ContinuedMooneyRivlinProny::initialize(const std::vector<std::string> &block_names) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::initialize");
    impl_->domains = std::make_shared<MultiDomainOp>(impl_->space, block_names);
    // A micro-element space hands each semi-structured macro element over as its micro
    // elements, which these kernels assemble as HEX8 or TET4.
    impl_->domains->set_micro_elements(impl_->space->micro_elements(), EXECUTION_SPACE_HOST);
    // Not only what the caller asked for.  An element whose geometry is
    // constant by construction has no isoparametric kernel, so the operator
    // takes the affine route for it either way and needs the cache either way.
    const bool needs_affine_geometry =
        impl_->objective_uses_affine ||
        impl_->gradient_uses_affine ||
        impl_->apply_uses_affine;
    for (auto &entry : impl_->domains->domains()) {
      seed_parameters(*entry.second.parameters);
      impl_->element_capacity =
          std::max(impl_->element_capacity, entry.second.block->n_elements());
    }
    // One cache builder, shared with set_option.  This used to be a second
    // copy of the loop inlined here, and the copies drifted: the inlined
    // one never built the metric, so an operator whose affine kernels read
    // it worked when the option was set after initialize and failed when it
    // was set before.
    // Unconditionally, because the loop skips a domain that neither asked for
    // affine geometry nor is an element that forces it.  Gating the call on
    // the request alone left an operator meshing a constant-P1 simplex with no
    // cached adjugate and an affine kernel as its only route to that element.
    if (cache_affine_geometry(impl_->space, *impl_->domains, needs_affine_geometry) != SFEM_SUCCESS) {
      return SFEM_FAILURE;
    }
    impl_->relaxation = std::make_shared<RelaxationGroups>(
        relaxation_declarations(impl_->space->mesh()->spatial_dimension()),
        impl_->space->n_dofs(),
        EXECUTION_SPACE_HOST);
    for (auto &entry : impl_->domains->domains()) {
      const int n_micro = impl_->domains->n_micro_elements(entry.second);
      impl_->relaxation->add_block(entry.second.block->name(),
                                   entry.second.block->n_elements(),
                                   quadrature_points(impl_->domains->iterated_type(entry.second)),
                                   n_micro);
    }
    impl_->relaxation->set_stress_evaluation(
        [this](const real_t *const state, const int slot) { return quadrature_output(state, slot); });
    impl_->element_values.reset(new real_t[impl_->element_capacity]);
    impl_->use_packed_two_pass = smesh::Env::read("SFEM_PACKED_TWO_PASS", impl_->use_packed_two_pass);
    if (impl_->space->has_packed_mesh()) {
      auto packed = impl_->space->packed_mesh();
      const ptrdiff_t max_nodes_per_pack = packed->max_nodes_per_pack();
      const int dim = impl_->space->mesh()->spatial_dimension();
      const size_t scratch_size = (size_t)dim * (size_t)max_nodes_per_pack;
      sfem::codegen::prealloc_thread_scratch<real_t>(0, scratch_size);
      sfem::codegen::prealloc_thread_scratch<real_t>(1, scratch_size);
      sfem::codegen::prealloc_thread_scratch<real_t>(2, scratch_size);
      sfem::codegen::prealloc_thread_scratch<real_t>(3, scratch_size);
      impl_->packed_ghost_buf.resize((size_t)packed->n_blocks());
      for (int b = 0; b < packed->n_blocks(); ++b) {
        const ptrdiff_t n_ghost = packed->n_ghost_entries(b);
        const ptrdiff_t n_slots = (n_ghost > 0 ? n_ghost : 1) * (ptrdiff_t)dim;
        impl_->packed_ghost_buf[b] = create_host_buffer<real_t>(n_slots);
      }
    }
    return SFEM_SUCCESS;
  }

  void ContinuedMooneyRivlinProny::set_time_scheme(const std::shared_ptr<TimeScheme> &scheme) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::set_time_scheme");
    if (impl_->time_scheme) {
      impl_->time_scheme->release(this);
    }
    impl_->time_scheme = scheme;
    if (scheme) {
      scheme->claim(this);
    }
  }

  // Null until `initialize`, which every factory route calls; an operator
  // driven without it gets a message instead of a crash.
  RelaxationGroups &ContinuedMooneyRivlinProny::relaxation_groups() {
    if (!impl_->relaxation) {
      SFEM_ERROR("ContinuedMooneyRivlinProny: call initialize() before using the relaxation\n");
    }
    return *impl_->relaxation;
  }

  // The relaxed stresses are evaluated by the relaxation, from the displacements
  // the caller holds, through `quadrature_output` (set at `initialize`): with no
  // spectrum anywhere not at all.
  void ContinuedMooneyRivlinProny::begin_step(const real_t t, const real_t dt, const real_t *const x_n) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::begin_step");
    relaxation_groups().begin_step(t, dt, x_n);
  }

  void ContinuedMooneyRivlinProny::advance(const real_t *const x_n, const real_t *const x) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::advance");
    relaxation_groups().advance(x_n, x);
  }

  void ContinuedMooneyRivlinProny::reset_history(const real_t *const x) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::reset_history");
    relaxation_groups().reset(x);
  }

  int ContinuedMooneyRivlinProny::quadrature_output(const real_t *const x, const int slot) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::quadrature_output");
    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    return impl_->domains->iterate([&](const OpDomain &domain) {
      const geom_t *const *adjugate = nullptr;
      const geom_t *determinant = nullptr;
      if (impl_->gradient_uses_affine || domain.element_type == smesh::TET4 || domain.element_type == smesh::TRI3) {
        auto cache = std::static_pointer_cast<AffineGeometryCache>(domain.user_data);
        if (!cache || !cache->jacobian_soa) {
          SFEM_ERROR("ContinuedMooneyRivlinProny affine quadrature output requires cached geometry\n");
          return SFEM_FAILURE;
        }
        adjugate = reinterpret_cast<const geom_t *const *>(
            cache->jacobian_soa->adjugate_components());
        determinant = reinterpret_cast<const geom_t *>(
            cache->jacobian_soa->jacobian_determinant()->data());
      }
      const int dim = mesh->spatial_dimension();
      if (dim == 2) {
        if (adjugate) {
          return continued_mooney_rivlin_prony_quadrature_output_2d_a_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), impl_->relaxation->stress_scratch(domain.block->name(), "iso_stress", slot, domain.micro_element), 2, x + 0, x + 1);
        }
        return continued_mooney_rivlin_prony_quadrature_output_2d_i_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), impl_->relaxation->stress_scratch(domain.block->name(), "iso_stress", slot, domain.micro_element), 2, x + 0, x + 1);
      }
      if (dim == 3) {
        if (adjugate) {
          return continued_mooney_rivlin_prony_quadrature_output_3d_a_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], adjugate[4], adjugate[5], adjugate[6], adjugate[7], adjugate[8], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), impl_->relaxation->stress_scratch(domain.block->name(), "iso_stress", slot, domain.micro_element), 3, x + 0, x + 1, x + 2);
        }
        return continued_mooney_rivlin_prony_quadrature_output_3d_i_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), impl_->relaxation->stress_scratch(domain.block->name(), "iso_stress", slot, domain.micro_element), 3, x + 0, x + 1, x + 2);
      }
      SFEM_ERROR("continued_mooney_rivlin_prony quadrature output does not support spatial dimension %d\n", dim);
      return SFEM_FAILURE;
    });
  }

  int ContinuedMooneyRivlinProny::gradient(const real_t *const x, real_t *const out) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::gradient");
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->gradient(x, out) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    return impl_->domains->iterate([&](const OpDomain &domain) {
      const geom_t *const *adjugate = nullptr;
      const geom_t *determinant = nullptr;
            if (impl_->gradient_uses_affine || domain.element_type == smesh::TET4 || domain.element_type == smesh::TRI3) {
        auto cache = std::static_pointer_cast<AffineGeometryCache>(
            domain.user_data);
        if (!cache || !cache->jacobian_soa) {
          SFEM_ERROR("ContinuedMooneyRivlinProny affine gradient requires cached geometry\n");
          return SFEM_FAILURE;
        }
        adjugate = reinterpret_cast<const geom_t *const *>(
            cache->jacobian_soa->adjugate_components());
        determinant = reinterpret_cast<const geom_t *>(
            cache->jacobian_soa->jacobian_determinant()->data());
            }
      const int dim = mesh->spatial_dimension();
      if (dim == 2) {
        if ((impl_->gradient_uses_affine || domain.element_type == smesh::TRI3) && (domain.element_type == smesh::TRI3)) {
          return continued_mooney_rivlin_prony_gradient_2d_a_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 2, x + 0, x + 1, 2, out + 0, out + 1, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).threads, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).shared);
        }
        return continued_mooney_rivlin_prony_gradient_2d_i_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 2, x + 0, x + 1, 2, out + 0, out + 1, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).threads, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).shared);
      }
      else if (dim == 3) {
        if (impl_->space->has_packed_mesh()) {
          auto packed = impl_->space->packed_mesh();
          const int packed_block = packed_block_id_for_domain(*packed, domain);
          if (packed_block >= 0) {
            auto packed_elements = packed->elements(packed_block);
            auto owned_nodes_ptr = packed->owned_nodes_ptr(packed_block);
            auto n_shared_nodes = packed->n_shared(packed_block);
            auto ghost_ptr = packed->ghost_ptr(packed_block);
            auto ghost_idx = packed->ghost_idx(packed_block);
            auto ghost_reduce_ptr = packed->ghost_reduce_ptr(packed_block);
            auto ghost_reduce_idx = packed->ghost_reduce_idx(packed_block);
            auto ghost_reduce_dest = packed->ghost_reduce_dest(packed_block);
            if ((impl_->gradient_uses_affine) && (domain.element_type == smesh::HEX27 || domain.element_type == smesh::HEX8 || domain.element_type == smesh::PROTEUS_HEX27 || domain.element_type == smesh::PROTEUS_HEX8 || domain.element_type == smesh::TET10)) {
              if (impl_->use_packed_two_pass) {
                return continued_mooney_rivlin_prony_gradient_packed_two_pass_3d_a_msoa(domain.element_type, real_type, packed->n_packs(packed_block), packed->n_elements_per_pack(packed_block), domain.block->n_elements(), mesh->n_nodes(), packed->max_nodes_per_pack(), packed_elements->data(), owned_nodes_ptr->data(), n_shared_nodes->data(), ghost_ptr->data(), ghost_idx->data(), packed->n_ghost_entries(packed_block), packed->n_ghost_reduce_rows(packed_block), ghost_reduce_ptr->data(), ghost_reduce_idx->data(), ghost_reduce_dest->data(), impl_->packed_ghost_buf[packed_block]->data(), adjugate[0], adjugate[1], adjugate[2], adjugate[3], adjugate[4], adjugate[5], adjugate[6], adjugate[7], adjugate[8], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, x + 0, x + 1, x + 2, 3, out + 0, out + 1, out + 2);
              }
              return continued_mooney_rivlin_prony_gradient_packed_3d_a_msoa(domain.element_type, real_type, packed->n_packs(packed_block), packed->n_elements_per_pack(packed_block), domain.block->n_elements(), mesh->n_nodes(), packed->max_nodes_per_pack(), packed_elements->data(), owned_nodes_ptr->data(), n_shared_nodes->data(), ghost_ptr->data(), ghost_idx->data(), adjugate[0], adjugate[1], adjugate[2], adjugate[3], adjugate[4], adjugate[5], adjugate[6], adjugate[7], adjugate[8], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, x + 0, x + 1, x + 2, 3, out + 0, out + 1, out + 2);
            }
            if (impl_->use_packed_two_pass) {
              return continued_mooney_rivlin_prony_gradient_packed_two_pass_3d_i_msoa(domain.element_type, real_type, packed->n_packs(packed_block), packed->n_elements_per_pack(packed_block), domain.block->n_elements(), mesh->n_nodes(), packed->max_nodes_per_pack(), packed_elements->data(), owned_nodes_ptr->data(), n_shared_nodes->data(), ghost_ptr->data(), ghost_idx->data(), packed->n_ghost_entries(packed_block), packed->n_ghost_reduce_rows(packed_block), ghost_reduce_ptr->data(), ghost_reduce_idx->data(), ghost_reduce_dest->data(), impl_->packed_ghost_buf[packed_block]->data(), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, x + 0, x + 1, x + 2, 3, out + 0, out + 1, out + 2);
            }
            return continued_mooney_rivlin_prony_gradient_packed_3d_i_msoa(domain.element_type, real_type, packed->n_packs(packed_block), packed->n_elements_per_pack(packed_block), domain.block->n_elements(), mesh->n_nodes(), packed->max_nodes_per_pack(), packed_elements->data(), owned_nodes_ptr->data(), n_shared_nodes->data(), ghost_ptr->data(), ghost_idx->data(), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, x + 0, x + 1, x + 2, 3, out + 0, out + 1, out + 2);
          }
        }
        if (impl_->gradient_uses_affine || domain.element_type == smesh::TET4) {
          return continued_mooney_rivlin_prony_gradient_3d_a_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], adjugate[4], adjugate[5], adjugate[6], adjugate[7], adjugate[8], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, x + 0, x + 1, x + 2, 3, out + 0, out + 1, out + 2, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).threads, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).shared);
        }
        return continued_mooney_rivlin_prony_gradient_3d_i_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, x + 0, x + 1, x + 2, 3, out + 0, out + 1, out + 2, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).threads, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).shared);
      }
      SFEM_ERROR("continued_mooney_rivlin_prony gradient does not support spatial dimension %d\n", dim);
      return SFEM_FAILURE;
    });
  }

  int ContinuedMooneyRivlinProny::team_apply(const Team &team,
                      const real_t *const x,
                      const real_t *const h,
                      real_t *const out,
                      const ElementScope scope) {
    if (auto term = time_scheme_term(impl_->time_scheme); term && scope != ElementScope::SHARED_AND_AURA) {
      if (term->team_apply(team, x, h, out, scope) != SFEM_SUCCESS) {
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
            if (impl_->apply_uses_affine || domain.element_type == smesh::TET4 || domain.element_type == smesh::TRI3) {
        auto *const cache = static_cast<AffineGeometryCache *>(domain.user_data.get());
        if (!cache || !cache->jacobian_soa) {
          SFEM_ERROR("ContinuedMooneyRivlinProny affine hessian action requires cached geometry\n");
          return SFEM_FAILURE;
        }
        adjugate = reinterpret_cast<const geom_t *const *>(
            cache->jacobian_soa->adjugate_components());
        determinant = reinterpret_cast<const geom_t *>(
            cache->jacobian_soa->jacobian_determinant()->data());
            }
      const int dim = mesh->spatial_dimension();
      if (dim == 2) {
        if ((impl_->apply_uses_affine || domain.element_type == smesh::TRI3) && (domain.element_type == smesh::TRI3)) {
          return continued_mooney_rivlin_prony_apply_2d_a_msoa_team(domain.element_type, real_type, domain.block->n_elements(), range.begin, range.end, mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 2, x + 0, x + 1, 2, h + 0, h + 1, 2, out + 0, out + 1, domain.sharing->of(range, mesh->n_nodes()).threads, domain.sharing->of(range, mesh->n_nodes()).shared);
        }
        return continued_mooney_rivlin_prony_apply_2d_i_msoa_team(domain.element_type, real_type, domain.block->n_elements(), range.begin, range.end, mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 2, x + 0, x + 1, 2, h + 0, h + 1, 2, out + 0, out + 1, domain.sharing->of(range, mesh->n_nodes()).threads, domain.sharing->of(range, mesh->n_nodes()).shared);
      }
      else if (dim == 3) {
        if (scope == ElementScope::ALL && impl_->space->has_packed_mesh()) {
          const auto &packed = impl_->space->packed_mesh();
          const int packed_block = packed_block_id_for_domain(*packed, domain);
          if (packed_block >= 0) {
            const auto &packed_elements = packed->elements(packed_block);
            const auto &owned_nodes_ptr = packed->owned_nodes_ptr(packed_block);
            const auto &n_shared_nodes = packed->n_shared(packed_block);
            const auto &ghost_ptr = packed->ghost_ptr(packed_block);
            const auto &ghost_idx = packed->ghost_idx(packed_block);
            const auto &ghost_reduce_ptr = packed->ghost_reduce_ptr(packed_block);
            const auto &ghost_reduce_idx = packed->ghost_reduce_idx(packed_block);
            const auto &ghost_reduce_dest = packed->ghost_reduce_dest(packed_block);
            if ((impl_->apply_uses_affine) && (domain.element_type == smesh::HEX27 || domain.element_type == smesh::HEX8 || domain.element_type == smesh::PROTEUS_HEX27 || domain.element_type == smesh::PROTEUS_HEX8 || domain.element_type == smesh::TET10)) {
              if (impl_->use_packed_two_pass) {
                return continued_mooney_rivlin_prony_apply_packed_two_pass_3d_a_msoa_team(domain.element_type, real_type, packed->n_packs(packed_block), packed->n_elements_per_pack(packed_block), domain.block->n_elements(), mesh->n_nodes(), packed->max_nodes_per_pack(), packed_elements->data(), owned_nodes_ptr->data(), n_shared_nodes->data(), ghost_ptr->data(), ghost_idx->data(), packed->n_ghost_entries(packed_block), packed->n_ghost_reduce_rows(packed_block), ghost_reduce_ptr->data(), ghost_reduce_idx->data(), ghost_reduce_dest->data(), impl_->packed_ghost_buf[packed_block]->data(), adjugate[0], adjugate[1], adjugate[2], adjugate[3], adjugate[4], adjugate[5], adjugate[6], adjugate[7], adjugate[8], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, x + 0, x + 1, x + 2, 3, h + 0, h + 1, h + 2, 3, out + 0, out + 1, out + 2);
              }
              return continued_mooney_rivlin_prony_apply_packed_3d_a_msoa_team(domain.element_type, real_type, packed->n_packs(packed_block), packed->n_elements_per_pack(packed_block), domain.block->n_elements(), mesh->n_nodes(), packed->max_nodes_per_pack(), packed_elements->data(), owned_nodes_ptr->data(), n_shared_nodes->data(), ghost_ptr->data(), ghost_idx->data(), adjugate[0], adjugate[1], adjugate[2], adjugate[3], adjugate[4], adjugate[5], adjugate[6], adjugate[7], adjugate[8], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, x + 0, x + 1, x + 2, 3, h + 0, h + 1, h + 2, 3, out + 0, out + 1, out + 2);
            }
            if (impl_->use_packed_two_pass) {
              return continued_mooney_rivlin_prony_apply_packed_two_pass_3d_i_msoa_team(domain.element_type, real_type, packed->n_packs(packed_block), packed->n_elements_per_pack(packed_block), domain.block->n_elements(), mesh->n_nodes(), packed->max_nodes_per_pack(), packed_elements->data(), owned_nodes_ptr->data(), n_shared_nodes->data(), ghost_ptr->data(), ghost_idx->data(), packed->n_ghost_entries(packed_block), packed->n_ghost_reduce_rows(packed_block), ghost_reduce_ptr->data(), ghost_reduce_idx->data(), ghost_reduce_dest->data(), impl_->packed_ghost_buf[packed_block]->data(), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, x + 0, x + 1, x + 2, 3, h + 0, h + 1, h + 2, 3, out + 0, out + 1, out + 2);
            }
            return continued_mooney_rivlin_prony_apply_packed_3d_i_msoa_team(domain.element_type, real_type, packed->n_packs(packed_block), packed->n_elements_per_pack(packed_block), domain.block->n_elements(), mesh->n_nodes(), packed->max_nodes_per_pack(), packed_elements->data(), owned_nodes_ptr->data(), n_shared_nodes->data(), ghost_ptr->data(), ghost_idx->data(), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, x + 0, x + 1, x + 2, 3, h + 0, h + 1, h + 2, 3, out + 0, out + 1, out + 2);
          }
        }
        if (impl_->apply_uses_affine || domain.element_type == smesh::TET4) {
          return continued_mooney_rivlin_prony_apply_3d_a_msoa_team(domain.element_type, real_type, domain.block->n_elements(), range.begin, range.end, mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], adjugate[4], adjugate[5], adjugate[6], adjugate[7], adjugate[8], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, x + 0, x + 1, x + 2, 3, h + 0, h + 1, h + 2, 3, out + 0, out + 1, out + 2, domain.sharing->of(range, mesh->n_nodes()).threads, domain.sharing->of(range, mesh->n_nodes()).shared);
        }
        return continued_mooney_rivlin_prony_apply_3d_i_msoa_team(domain.element_type, real_type, domain.block->n_elements(), range.begin, range.end, mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, x + 0, x + 1, x + 2, 3, h + 0, h + 1, h + 2, 3, out + 0, out + 1, out + 2, domain.sharing->of(range, mesh->n_nodes()).threads, domain.sharing->of(range, mesh->n_nodes()).shared);
      }
      SFEM_ERROR("continued_mooney_rivlin_prony apply does not support spatial dimension %d\n", dim);
      return SFEM_FAILURE;
    });
  }

  int ContinuedMooneyRivlinProny::apply(const real_t *const x,
                      const real_t *const h,
                      real_t *const out) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::apply");
    return op_team_region(*this, impl_->space->n_dofs(), [&](const Team &team) {
      return team_apply(team, x, h, out, ElementScope::ALL);
    });
  }

  bool ContinuedMooneyRivlinProny::team_supported() const {
    auto term = time_scheme_term(impl_->time_scheme);
    return !term || term->team_supported();
  }

  int ContinuedMooneyRivlinProny::team_prepare() {
    impl_->domains->prepare_views();
    impl_->domains->prepare_sharing(*impl_->space->mesh());
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->team_prepare() != SFEM_SUCCESS) return SFEM_FAILURE;
    }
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

  int ContinuedMooneyRivlinProny::value(const real_t *x, real_t *const out) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::value");
    // The objective is the 0-form at one step of length zero.  `value_steps`
    // evaluates at `x + alpha * h`, so alpha = 0 leaves the increment
    // unused and `x` itself can stand in for it -- `x + 0 * x` is `x`
    // exactly in IEEE arithmetic for any finite state, and the kernel then
    // calls the same block function the objective kernel called.
    //
    // Writing it this way is what keeps the two from disagreeing.  They
    // did: this method zeroed `*out` before accumulating while
    // `value_steps` only accumulated, so the same Op answered the same
    // question two ways depending on which entry point was used.  With one
    // implementation there is nothing left to diverge.
    //
    // The zeroing that used to sit here is gone too, which is the other half
    // of the same disagreement: `value_steps` accumulates, every hand-written
    // `Op` accumulates (`NeumannConditions::value` ends `*out += acc`), and
    // `Function::value` does not clear `out` before its loop -- so an `Op` that
    // zeroed discarded every contribution made before it.  With two generated
    // operators in one `Function`, the answer depended on their order.
    const real_t objective_step = 0;
    return value_steps(x, x, 1, &objective_step, out);
  }

  int ContinuedMooneyRivlinProny::value_steps(const real_t *x,
              const real_t *h,
              const int nsteps,
              const real_t *const steps,
              real_t *const out) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::value_steps");
    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    if (nsteps <= 0) {
      return SFEM_SUCCESS;
    }
    // The scheme's potential, at every trial step the line search asks about.
    // `value` is `value_steps` at one step of length zero, so adding it here
    // covers both and cannot let them disagree.
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->value_steps(x, h, nsteps, steps, out) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
    return impl_->domains->iterate([&](const OpDomain &domain) {
      const ptrdiff_t nelements = domain.block->n_elements();
      const ptrdiff_t nvalues = (ptrdiff_t)nsteps * nelements;
      ptrdiff_t n_energies = nelements;
      const geom_t *const *adjugate = nullptr;
      const geom_t *determinant = nullptr;
            if (impl_->objective_uses_affine || domain.element_type == smesh::TET4 || domain.element_type == smesh::TRI3) {
        auto cache = std::static_pointer_cast<AffineGeometryCache>(
            domain.user_data);
        if (!cache || !cache->jacobian_soa) {
          SFEM_ERROR("ContinuedMooneyRivlinProny affine objective_steps requires cached geometry\n");
          return SFEM_FAILURE;
        }
        adjugate = reinterpret_cast<const geom_t *const *>(
            cache->jacobian_soa->adjugate_components());
        determinant = reinterpret_cast<const geom_t *>(
            cache->jacobian_soa->jacobian_determinant()->data());
            }

      if (nvalues > impl_->element_capacity) {
        impl_->element_values.reset(new real_t[nvalues]);
        impl_->element_capacity = nvalues;
      }
      int status = SFEM_FAILURE;

      if (status == SFEM_FAILURE) {
        n_energies = sfem::codegen::ElementShare::n_grains(nelements);
        const int dim = mesh->spatial_dimension();
        if (dim == 2) {
          if ((impl_->objective_uses_affine || domain.element_type == smesh::TRI3) && (domain.element_type == smesh::TRI3)) {
            status = continued_mooney_rivlin_prony_objective_steps_2d_a_msoa(domain.element_type, real_type, nelements, mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 2, x + 0, x + 1, 2, h + 0, h + 1, nsteps, steps, impl_->element_values.get());
          } else {
            status = continued_mooney_rivlin_prony_objective_steps_2d_i_msoa(domain.element_type, real_type, nelements, mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 2, x + 0, x + 1, 2, h + 0, h + 1, nsteps, steps, impl_->element_values.get());
          }
        }
        else if (dim == 3) {
          if (impl_->objective_uses_affine || domain.element_type == smesh::TET4) {
            status = continued_mooney_rivlin_prony_objective_steps_3d_a_msoa(domain.element_type, real_type, nelements, mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], adjugate[4], adjugate[5], adjugate[6], adjugate[7], adjugate[8], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, x + 0, x + 1, x + 2, 3, h + 0, h + 1, h + 2, nsteps, steps, impl_->element_values.get());
          } else {
            status = continued_mooney_rivlin_prony_objective_steps_3d_i_msoa(domain.element_type, real_type, nelements, mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, x + 0, x + 1, x + 2, 3, h + 0, h + 1, h + 2, nsteps, steps, impl_->element_values.get());
          }
        }
        if (dim != 2 && dim != 3) {
          SFEM_ERROR("continued_mooney_rivlin_prony objective_steps does not support spatial dimension %d\n", dim);
          return SFEM_FAILURE;
        }
      }
      if (status != SFEM_SUCCESS) return status;
      add_chunked_sums<real_t>(nsteps, n_energies, impl_->element_values.get(), out);
      return SFEM_SUCCESS;
    });
  }

  int ContinuedMooneyRivlinProny::hessian_crs(const real_t *const x,
              const count_t *const rowptr,
              const idx_t *const colidx,
              real_t *const values) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::hessian_crs");
    if (check_graph(impl_->crs_graph, rowptr, colidx, impl_->space->n_dofs()) != SFEM_SUCCESS) {
      SFEM_ERROR("ContinuedMooneyRivlinProny::hessian_crs: the graph is malformed; the assembly kernels assume it is not\n");
      return SFEM_FAILURE;
    }
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->hessian_crs(x, rowptr, colidx, values) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
    const real_t *const current = x;
    if (!current) {
      SFEM_ERROR("ContinuedMooneyRivlinProny::hessian_crs requires a current state\n");
      return SFEM_FAILURE;
    }
    auto mesh = impl_->space->mesh();
    return impl_->domains->iterate([&](const OpDomain &/*domain*/) {
      const int dim = mesh->spatial_dimension();
      if (dim == 2) {
        SFEM_ERROR("continued_mooney_rivlin_prony hessian_crs 2d dispatch was not generated\n");
        return SFEM_FAILURE;
      }
      else if (dim == 3) {
        SFEM_ERROR("continued_mooney_rivlin_prony hessian_crs 3d dispatch was not generated\n");
        return SFEM_FAILURE;
      }
      SFEM_ERROR("continued_mooney_rivlin_prony hessian_crs does not support spatial dimension %d\n", dim);
      return SFEM_FAILURE;
    });
  }

  int ContinuedMooneyRivlinProny::hessian_bsr(const real_t *const x,
              const count_t *const rowptr,
              const idx_t *const colidx,
              real_t *const values) {
    return hessian_bsr_typed(x, rowptr, colidx, smesh::SMESH_DEFAULT, values);
  }

  int ContinuedMooneyRivlinProny::hessian_bsr_typed(const real_t *const x,
              const count_t *const rowptr,
              const idx_t *const colidx,
              const enum smesh::PrimitiveType values_type,
              void *const values) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::hessian_bsr");
    if (check_graph(impl_->bsr_graph, rowptr, colidx, impl_->space->n_dofs() / impl_->space->block_size()) != SFEM_SUCCESS) {
      SFEM_ERROR("ContinuedMooneyRivlinProny::hessian_bsr: the graph is malformed; the assembly kernels assume it is not\n");
      return SFEM_FAILURE;
    }
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->hessian_bsr_typed(x, rowptr, colidx, values_type, values) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
    const real_t *const current = x;
    if (!current) {
      SFEM_ERROR("ContinuedMooneyRivlinProny::hessian_bsr requires a current state\n");
      return SFEM_FAILURE;
    }
    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    return impl_->domains->iterate([&](const OpDomain &domain) {
      const geom_t *const *adjugate = nullptr;
      const geom_t *determinant = nullptr;
      if (domain.element_type == smesh::TET4 || domain.element_type == smesh::TRI3) {
        auto cache = std::static_pointer_cast<AffineGeometryCache>(
            domain.user_data);
        if (!cache || !cache->jacobian_soa) {
          SFEM_ERROR("continued_mooney_rivlin_prony affine hessian_bsr requires cached geometry\n");
          return SFEM_FAILURE;
        }
        adjugate = reinterpret_cast<const geom_t *const *>(
            cache->jacobian_soa->adjugate_components());
        determinant = reinterpret_cast<const geom_t *>(
            cache->jacobian_soa->jacobian_determinant()->data());
      }
      const int dim = mesh->spatial_dimension();
      if (dim == 2) {
        if (impl_->project_tangent) {
          if (domain.element_type == smesh::TRI3) {
            return continued_mooney_rivlin_prony_hessian_bsr_psd_2d_a_msoa(domain.element_type, real_type, values_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 2, current + 0, current + 1, rowptr, colidx, values, impl_->node_to_element.of(domain, element_connectivity(domain), mesh->n_nodes()).ptr, impl_->node_to_element.of(domain, element_connectivity(domain), mesh->n_nodes()).idx);
          }
          return continued_mooney_rivlin_prony_hessian_bsr_psd_2d_i_msoa(domain.element_type, real_type, values_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 2, current + 0, current + 1, rowptr, colidx, values, impl_->node_to_element.of(domain, element_connectivity(domain), mesh->n_nodes()).ptr, impl_->node_to_element.of(domain, element_connectivity(domain), mesh->n_nodes()).idx);
        }
        if (domain.element_type == smesh::TRI3) {
          return continued_mooney_rivlin_prony_hessian_bsr_2d_a_msoa(domain.element_type, real_type, values_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 2, current + 0, current + 1, rowptr, colidx, values, impl_->node_to_element.of(domain, element_connectivity(domain), mesh->n_nodes()).ptr, impl_->node_to_element.of(domain, element_connectivity(domain), mesh->n_nodes()).idx);
        }
        return continued_mooney_rivlin_prony_hessian_bsr_2d_i_msoa(domain.element_type, real_type, values_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 2, current + 0, current + 1, rowptr, colidx, values, impl_->node_to_element.of(domain, element_connectivity(domain), mesh->n_nodes()).ptr, impl_->node_to_element.of(domain, element_connectivity(domain), mesh->n_nodes()).idx);
      }
      else if (dim == 3) {
        if (impl_->project_tangent) {
          if (domain.element_type == smesh::TET4) {
            return continued_mooney_rivlin_prony_hessian_bsr_psd_3d_a_msoa(domain.element_type, real_type, values_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], adjugate[4], adjugate[5], adjugate[6], adjugate[7], adjugate[8], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, current + 0, current + 1, current + 2, rowptr, colidx, values, impl_->node_to_element.of(domain, element_connectivity(domain), mesh->n_nodes()).ptr, impl_->node_to_element.of(domain, element_connectivity(domain), mesh->n_nodes()).idx);
          }
          return continued_mooney_rivlin_prony_hessian_bsr_psd_3d_i_msoa(domain.element_type, real_type, values_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, current + 0, current + 1, current + 2, rowptr, colidx, values, impl_->node_to_element.of(domain, element_connectivity(domain), mesh->n_nodes()).ptr, impl_->node_to_element.of(domain, element_connectivity(domain), mesh->n_nodes()).idx);
        }
        if (domain.element_type == smesh::TET4) {
          return continued_mooney_rivlin_prony_hessian_bsr_3d_a_msoa(domain.element_type, real_type, values_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], adjugate[4], adjugate[5], adjugate[6], adjugate[7], adjugate[8], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, current + 0, current + 1, current + 2, rowptr, colidx, values, impl_->node_to_element.of(domain, element_connectivity(domain), mesh->n_nodes()).ptr, impl_->node_to_element.of(domain, element_connectivity(domain), mesh->n_nodes()).idx);
        }
        return continued_mooney_rivlin_prony_hessian_bsr_3d_i_msoa(domain.element_type, real_type, values_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, current + 0, current + 1, current + 2, rowptr, colidx, values, impl_->node_to_element.of(domain, element_connectivity(domain), mesh->n_nodes()).ptr, impl_->node_to_element.of(domain, element_connectivity(domain), mesh->n_nodes()).idx);
      }
      SFEM_ERROR("continued_mooney_rivlin_prony hessian_bsr does not support spatial dimension %d\n", dim);
      return SFEM_FAILURE;
    });
  }




  int ContinuedMooneyRivlinProny::hessian_block_diag_sym(const real_t *const x,
                                       real_t *const values) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::hessian_block_diag_sym");
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->hessian_block_diag_sym(x, values) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
    const real_t *const current = x;
    if (!current) {
      SFEM_ERROR("ContinuedMooneyRivlinProny::hessian_block_diag_sym requires a current state\n");
      return SFEM_FAILURE;
    }
    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    return impl_->domains->iterate([&](const OpDomain &domain) {
      const geom_t *const *adjugate = nullptr;
      const geom_t *determinant = nullptr;
      if (impl_->apply_uses_affine || domain.element_type == smesh::TET4 || domain.element_type == smesh::TRI3) {
        auto cache = std::static_pointer_cast<AffineGeometryCache>(
            domain.user_data);
        if (!cache || !cache->jacobian_soa) {
          SFEM_ERROR("continued_mooney_rivlin_prony affine hessian_block_diag_sym requires cached geometry\n");
          return SFEM_FAILURE;
        }
        adjugate = reinterpret_cast<const geom_t *const *>(
            cache->jacobian_soa->adjugate_components());
        determinant = reinterpret_cast<const geom_t *>(
            cache->jacobian_soa->jacobian_determinant()->data());
      }
      const int dim = mesh->spatial_dimension();
      if (dim == 2) {
        if (impl_->project_tangent) {
          if (domain.element_type == smesh::TRI3) {
            return continued_mooney_rivlin_prony_hessian_block_diag_sym_psd_2d_a_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 2, current + 0, current + 1, values);
          }
          return continued_mooney_rivlin_prony_hessian_block_diag_sym_psd_2d_i_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 2, current + 0, current + 1, values);
        }
        if (domain.element_type == smesh::TRI3) {
          return continued_mooney_rivlin_prony_hessian_block_diag_sym_2d_a_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 2, current + 0, current + 1, values, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).threads, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).shared);
        }
        return continued_mooney_rivlin_prony_hessian_block_diag_sym_2d_i_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 2, current + 0, current + 1, values, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).threads, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).shared);
      }
      else if (dim == 3) {
        if (impl_->project_tangent) {
          if (domain.element_type == smesh::TET4) {
            return continued_mooney_rivlin_prony_hessian_block_diag_sym_psd_3d_a_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], adjugate[4], adjugate[5], adjugate[6], adjugate[7], adjugate[8], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, current + 0, current + 1, current + 2, values);
          }
          return continued_mooney_rivlin_prony_hessian_block_diag_sym_psd_3d_i_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, current + 0, current + 1, current + 2, values);
        }
        if (impl_->apply_uses_affine || domain.element_type == smesh::TET4) {
          return continued_mooney_rivlin_prony_hessian_block_diag_sym_3d_a_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], adjugate[4], adjugate[5], adjugate[6], adjugate[7], adjugate[8], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, current + 0, current + 1, current + 2, values, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).threads, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).shared);
        }
        return continued_mooney_rivlin_prony_hessian_block_diag_sym_3d_i_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, current + 0, current + 1, current + 2, values, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).threads, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).shared);
      }
      SFEM_ERROR("continued_mooney_rivlin_prony hessian_block_diag_sym does not support spatial dimension %d\n", dim);
      return SFEM_FAILURE;
    });
  }

  int ContinuedMooneyRivlinProny::hessian_diag(const real_t *const x, real_t *const values) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::hessian_diag");
    if (impl_->project_tangent) {
      const int n = impl_->space->block_size();
      const int n_entries = n * (n + 1) / 2;
      const ptrdiff_t n_nodes = impl_->space->mesh()->n_nodes();
      auto blocks = create_host_buffer<real_t>(n_nodes * n_entries);
      if (hessian_block_diag_sym(x, blocks->data()) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
      const real_t *const b = blocks->data();
#pragma omp parallel for
      for (ptrdiff_t i = 0; i < n_nodes; ++i) {
        for (int c = 0, entry = 0; c < n; entry += n - c, ++c) values[i * n + c] += b[i * n_entries + entry];
      }
      return SFEM_SUCCESS;
    }
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->hessian_diag(x, values) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
    const real_t *const current = x;
    if (!current) {
      SFEM_ERROR("ContinuedMooneyRivlinProny::hessian_block_diag_sym requires a current state\n");
      return SFEM_FAILURE;
    }
    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    return impl_->domains->iterate([&](const OpDomain &domain) {
      const geom_t *const *adjugate = nullptr;
      const geom_t *determinant = nullptr;
      if (impl_->apply_uses_affine || domain.element_type == smesh::TET4 || domain.element_type == smesh::TRI3) {
        auto cache = std::static_pointer_cast<AffineGeometryCache>(
            domain.user_data);
        if (!cache || !cache->jacobian_soa) {
          SFEM_ERROR("continued_mooney_rivlin_prony affine hessian_diag requires cached geometry\n");
          return SFEM_FAILURE;
        }
        adjugate = reinterpret_cast<const geom_t *const *>(
            cache->jacobian_soa->adjugate_components());
        determinant = reinterpret_cast<const geom_t *>(
            cache->jacobian_soa->jacobian_determinant()->data());
      }
      const int dim = mesh->spatial_dimension();
      if (dim == 2) {
        if (domain.element_type == smesh::TRI3) {
          return continued_mooney_rivlin_prony_hessian_diag_2d_a_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 2, current + 0, current + 1, values, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).threads, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).shared);
        }
        return continued_mooney_rivlin_prony_hessian_diag_2d_i_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 2, current + 0, current + 1, values, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).threads, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).shared);
      }
      else if (dim == 3) {
        if (impl_->apply_uses_affine || domain.element_type == smesh::TET4) {
          return continued_mooney_rivlin_prony_hessian_diag_3d_a_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate[0], adjugate[1], adjugate[2], adjugate[3], adjugate[4], adjugate[5], adjugate[6], adjugate[7], adjugate[8], determinant, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, current + 0, current + 1, current + 2, values, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).threads, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).shared);
        }
        return continued_mooney_rivlin_prony_hessian_diag_3d_i_msoa(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points, domain.parameters->require_real_value("C01"), domain.parameters->require_real_value("C10"), domain.parameters->require_real_value("Jc"), domain.parameters->require_real_value("Jmin"), domain.parameters->require_real_value("K"), impl_->relaxation->gamma(domain.block->name(), "iso"), impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element), 3, current + 0, current + 1, current + 2, values, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).threads, domain.sharing->of({0, domain.block->n_elements()}, mesh->n_nodes()).shared);
      }
      SFEM_ERROR("continued_mooney_rivlin_prony hessian_diag does not support spatial dimension %d\n", dim);
      return SFEM_FAILURE;
    });
  }

  void ContinuedMooneyRivlinProny::set_option(const std::string &name, const bool val) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::set_option");
    if (name == "PACKED_TWO_PASS" || name == "two_pass") {
      impl_->use_packed_two_pass = val;
      return;
    }
    AffineOption options[] = {
      {"ASSUME_AFFINE_OBJECTIVE", &impl_->objective_uses_affine},
      {"objective_assume_affine", &impl_->objective_uses_affine},
      {"ASSUME_AFFINE_GRADIENT", &impl_->gradient_uses_affine},
      {"gradient_assume_affine", &impl_->gradient_uses_affine},
      {"ASSUME_AFFINE_HESSIAN_ACTION", &impl_->apply_uses_affine},
      {"hessian_action_assume_affine", &impl_->apply_uses_affine},
      {"ASSUME_AFFINE_APPLY", &impl_->apply_uses_affine},
      {"apply_assume_affine", &impl_->apply_uses_affine},
    };
    const bool matched = set_affine_option(name, val, options, sizeof(options) / sizeof(options[0]));
    if (matched && val && impl_->domains) {
      if (cache_affine_geometry(impl_->space, *impl_->domains, true) != SFEM_SUCCESS) {
        SFEM_ERROR("ContinuedMooneyRivlinProny failed to cache affine geometry\n");
      }
    }
  }

  void ContinuedMooneyRivlinProny::set_value_in_block(const std::string &block_name,
                  const std::string &var_name,
                  const real_t value) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::set_value_in_block");
    impl_->domains->set_value_in_block(block_name, material_parameter(var_name), value);
  }

  std::shared_ptr<Op> ContinuedMooneyRivlinProny::derefine(const std::shared_ptr<FunctionSpace> &space) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::derefine");
    auto ret = std::make_shared<ContinuedMooneyRivlinProny>(space);
    if (impl_->time_scheme) {
      auto coarse_scheme = derefine_time_scheme(impl_->time_scheme, space);
      if (!coarse_scheme) return nullptr;
      ret->set_time_scheme(coarse_scheme);
    }
    ret->impl_->objective_uses_affine = impl_->objective_uses_affine;
    ret->impl_->gradient_uses_affine = impl_->gradient_uses_affine;
    ret->impl_->apply_uses_affine = impl_->apply_uses_affine;
    if (ret->initialize(impl_->domains->block_names()) != SFEM_SUCCESS) return nullptr;
    for (const auto &entry : impl_->domains->domains()) {
      for (int i = 0; i < N_DEFINED_MATERIAL_PARAMETERS; ++i) {
        ret->set_value_in_block(entry.first,
                                MATERIAL_PARAMETER_NAMES[i],
                                entry.second.parameters->require_real_value(MATERIAL_PARAMETER_NAMES[i]));
      }
    }
    ret->impl_->relaxation->follow(impl_->relaxation);
    return ret;
  }

#ifdef SFEM_ENABLE_RYAML
  std::shared_ptr<Op> ContinuedMooneyRivlinProny::create_from_yaml(const std::shared_ptr<FunctionSpace> &space,
                                                 const ryml::ConstNodeRef             &node) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::create_from_yaml");
    auto ret = std::make_shared<ContinuedMooneyRivlinProny>(space);

    std::vector<std::string> block_names;
    if (node.has_child("blocks")) {
      for (auto block : node["blocks"].children()) {
        if (block.has_child("name")) {
          block_names.push_back(yaml_read_string(block["name"]));
        }
      }
    }

    AffineOption options[] = {
      {"ASSUME_AFFINE_OBJECTIVE", &ret->impl_->objective_uses_affine},
      {"objective_assume_affine", &ret->impl_->objective_uses_affine},
      {"ASSUME_AFFINE_GRADIENT", &ret->impl_->gradient_uses_affine},
      {"gradient_assume_affine", &ret->impl_->gradient_uses_affine},
      {"ASSUME_AFFINE_HESSIAN_ACTION", &ret->impl_->apply_uses_affine},
      {"hessian_action_assume_affine", &ret->impl_->apply_uses_affine},
      {"ASSUME_AFFINE_APPLY", &ret->impl_->apply_uses_affine},
      {"apply_assume_affine", &ret->impl_->apply_uses_affine},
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
    ret->impl_->relaxation->configure_from_yaml("", node);

    if (node.has_child("blocks")) {
      for (auto block : node["blocks"].children()) {
        if (!block.has_child("name")) {
          continue;
        }
        ret->impl_->relaxation->configure_from_yaml(yaml_read_string(block["name"]), block);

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

  namespace {
    //! The store for a domain's element: the generated unit of that element, the
    //! library's container for the options' encoding.
    std::unique_ptr<InexactStore> create_inexact_store(const smesh::ElemType element_type,
                                                       const ptrdiff_t nelements,
                                                       const int level,
                                                       const InexactOptions &options) {
      switch (element_type) {
        case smesh::HEX27:
          return inexact::create_store<codegen::continued_mooney_rivlin_prony_hex27_inexact>(nelements, level, options);
        case smesh::HEX8:
          return inexact::create_store<codegen::continued_mooney_rivlin_prony_hex8_inexact>(nelements, level, options);
        case smesh::PROTEUS_HEX27:
          return inexact::create_store<codegen::continued_mooney_rivlin_prony_proteus_hex27_inexact>(nelements, level, options);
        case smesh::PROTEUS_HEX8:
          return inexact::create_store<codegen::continued_mooney_rivlin_prony_proteus_hex8_inexact>(nelements, level, options);
        case smesh::TET10:
          return inexact::create_store<codegen::continued_mooney_rivlin_prony_tet10_inexact>(nelements, level, options);
        case smesh::TET4:
          return inexact::create_store<codegen::continued_mooney_rivlin_prony_tet4_inexact>(nelements, level, options);
        default:
          return nullptr;
      }
    }

    bool inexact_element(const smesh::ElemType element_type) {
      switch (element_type) {
        case smesh::HEX27:
        case smesh::HEX8:
        case smesh::PROTEUS_HEX27:
        case smesh::PROTEUS_HEX8:
        case smesh::TET10:
        case smesh::TET4:
          return true;
        default:
          return false;
      }
    }
  }  // namespace

  bool ContinuedMooneyRivlinProny::inexact_supported() const {
    if (impl_->space->mesh()->spatial_dimension() != 3) return false;
    for (const auto &entry : impl_->domains->domains()) {
      if (!inexact_element(impl_->domains->iterated_type(entry.second))) return false;
    }
    return true;
  }

  bool ContinuedMooneyRivlinProny::tangent_is_symmetric() const { return true; }

  void ContinuedMooneyRivlinProny::set_inexact_options(const InexactOptions &options) {
    options.validate();
    impl_->inexact.options = options;
    impl_->inexact.stores.clear();
    impl_->inexact.bsr.reset();
  }

  std::size_t ContinuedMooneyRivlinProny::inexact_bytes() const { return impl_->inexact.bytes(); }

  int ContinuedMooneyRivlinProny::inexact_diag(real_t *const diag) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::inexact_diag");
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->hessian_diag(impl_->inexact.state, diag) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
    if (impl_->inexact.assembled()) return impl_->inexact.diagonal_bsr(diag);
    return impl_->domains->iterate([&](const OpDomain &domain) {
      auto store = impl_->inexact.stores.find(domain.block.get());
      if (store == impl_->inexact.stores.end() || !store->second) {
        SFEM_ERROR("ContinuedMooneyRivlinProny::inexact_diag requires inexact_update first\n");
        return SFEM_FAILURE;
      }
      store->second->diagonal(domain.block->n_elements(), element_connectivity(domain), 3, diag);
      return SFEM_SUCCESS;
    });
  }

  bool ContinuedMooneyRivlinProny::set_inexact_extra(const inexact::DiagonalExtra *extra, const bool overwrite) {
    return impl_->inexact.set_extra(extra, overwrite);
  }

  bool ContinuedMooneyRivlinProny::inexact_bsr(const count_t *const rowptr,
                const idx_t *const colidx,
                const enum smesh::PrimitiveType values_type,
                void *const values) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::inexact_bsr");
    if (!impl_->inexact.add_blocks(rowptr, colidx, values_type, values)) return false;
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->hessian_bsr_typed(impl_->inexact.state, rowptr, colidx, values_type, values) != SFEM_SUCCESS) {
        SFEM_ERROR("ContinuedMooneyRivlinProny::inexact_bsr: the time scheme's inertia failed\n");
      }
    }
    return true;
  }

  int ContinuedMooneyRivlinProny::inexact_update(const real_t *const x) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::inexact_update");
    impl_->inexact.state = x;
    if (impl_->inexact.assembled()) {
      // The material's tangent alone: the inertia is applied beside the store (inexact_apply).
      impl_->inexact.assembles_window_rows = true;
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

  bool ContinuedMooneyRivlinProny::element_tangents_supported() const {
    if (!inexact_supported() || !tangent_is_symmetric()) return false;
    for (const auto &entry : impl_->domains->domains()) {
      if (!inexact::sums_elements(entry.second.element_type)) return false;
    }
    if (auto term = time_scheme_term(impl_->time_scheme)) return term->hessian_is_diagonal();
    return true;
  }

  int ContinuedMooneyRivlinProny::element_tangents(const real_t *const x, const inexact::ElementTangents &out) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::element_tangents");
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (!out.diagonal || term->hessian_diag(x, out.diagonal) != SFEM_SUCCESS) return SFEM_FAILURE;
    }
    return fill_stores(x, &out);
  }

  int ContinuedMooneyRivlinProny::fill_stores(const real_t *const x, const inexact::ElementTangents *const sums) {
    auto mesh = impl_->space->mesh();
    const InexactOptions options = sums ? inexact::OpState::sum_options() : impl_->inexact.options;
    return impl_->domains->iterate([&](const OpDomain &domain) {
      auto &store = (sums ? impl_->inexact.sums : impl_->inexact.stores)[domain.block.get()];
      if (!store) {
        store = create_inexact_store(domain.element_type, domain.block->n_elements(), domain.macro ? domain.macro->level : 0, options);
        if (!store) {
          SFEM_ERROR("ContinuedMooneyRivlinProny has no stored tangent for element %d\n", (int)domain.element_type);
          return SFEM_FAILURE;
        }
      }
      const real_t parameters[6] = {
          domain.parameters->require_real_value("C01"),
          domain.parameters->require_real_value("C10"),
          domain.parameters->require_real_value("Jc"),
          domain.parameters->require_real_value("Jmin"),
          domain.parameters->require_real_value("K"),
          impl_->relaxation->gamma(domain.block->name(), "iso")};
      inexact::SetupInput input;
      input.nelements = domain.block->n_elements();
      input.elements = element_connectivity(domain);
      auto cache = std::static_pointer_cast<AffineGeometryCache>(domain.user_data);
      if ((impl_->apply_uses_affine || geometry_is_forced_affine(domain.element_type)) && cache && cache->jacobian_soa) {
        input.adjugate = reinterpret_cast<const geom_t *const *>(cache->jacobian_soa->adjugate_components());
        input.determinant = reinterpret_cast<const geom_t *>(cache->jacobian_soa->jacobian_determinant()->data());
      } else {
        input.points = element_points(mesh);
      }
      input.parameters = parameters;
      input.u_stride = 3;
      input.u = x;
      const real_t *const quadrature[1] = {impl_->relaxation->history(domain.block->name(), "iso_history", domain.micro_element)};
      input.quadrature = quadrature;
      input.quadrature_stride = domain.block->n_elements();
      input.project = impl_->project_tangent;
      if (sums) input.sums = sums->of_block(domain.block.get());
      store->update(input);
      return SFEM_SUCCESS;
    });
  }

  int ContinuedMooneyRivlinProny::team_inexact_apply(const Team &team,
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
        SFEM_ERROR("ContinuedMooneyRivlinProny::inexact_apply requires inexact_update first\n");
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
    });
  }

  int ContinuedMooneyRivlinProny::inexact_apply(const real_t *const h, real_t *const out) {
    SFEM_TRACE_SCOPE("ContinuedMooneyRivlinProny::inexact_apply");
    return op_team_region(*this, impl_->space->n_dofs(), [&](const Team &team) {
      return team_inexact_apply(team, h, out, ElementScope::ALL);
    });
  }
  bool ContinuedMooneyRivlinProny::tangent_projection_supported() const {
    for (auto type : impl_->space->element_types()) {
      if (!(type == smesh::HEX27 || type == smesh::HEX8 || type == smesh::PROTEUS_HEX27 || type == smesh::PROTEUS_HEX8 || type == smesh::PROTEUS_QUAD4 || type == smesh::QUAD4 || type == smesh::TET10 || type == smesh::TET4 || type == smesh::TRI3)) return false;
    }
    return true;
  }

  void ContinuedMooneyRivlinProny::set_tangent_projection(const bool on) { impl_->project_tangent = on; }

  std::size_t ContinuedMooneyRivlinProny::geometry_bytes() const {
    std::size_t bytes = 0;
    impl_->domains->each_geometry([&](const std::shared_ptr<void> &cache) {
      bytes += std::static_pointer_cast<AffineGeometryCache>(cache)->bytes();
    });
    return bytes;
  }

}  // namespace sfem
