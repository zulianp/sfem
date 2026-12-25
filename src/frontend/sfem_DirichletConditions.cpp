#include "sfem_DirichletConditions.hpp"

#include "sfem_config.h"

#include <stddef.h>

#include "boundary_condition.hpp"
#include "operators/boundary_conditions/dirichlet.hpp"
#include "sfem_Function.hpp"
#include "smesh_prolongation.hpp"
#include "smesh_restriction.hpp"
#include "utils.h"

#include "sfem_ConditionItem.hpp"
#include "sfem_defs.hpp"
#include "sfem_logger.hpp"
#include "smesh_mesh.hpp"
#include "smesh_path.hpp"
#include "smesh_sideset.hpp"

#include <sys/stat.h>
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iostream>
#include <list>
#include <memory>
#include <sstream>
#include <unordered_map>
#include <vector>

// Mesh

#include "hex8_fff.hpp"
//
#include "sshex8.hpp"

// C++ includes
//
// #include "sfem_Communicator.hpp"
// #include "smesh_semistructured.hpp"

#include "smesh_glob.hpp"

#include "smesh_path.hpp"
#include "smesh_sideset.hpp"

#ifdef SFEM_ENABLE_MPI
#include <mpi.h>
#endif

#ifdef SFEM_ENABLE_RYAML

#if defined(RYML_SINGLE_HEADER)  // using the single header directly in the executable
#define RYML_SINGLE_HDR_DEFINE_NOW
#include <ryml_all.hpp>
#elif defined(RYML_SINGLE_HEADER_LIB)  // using the single header from a library
#include <ryml_all.hpp>
#else
#include <ryml.hpp>
// <ryml_std.hpp> is needed if interop with std containers is
// desired; ryml itself does not use any STL container.
// For this sample, we will be using std interop, so...
#include <c4/format.hpp>  // needed for the examples below
#include <ryml_std.hpp>   // optional header, provided for std:: interop
#endif

#include <sstream>
#endif

#ifdef SFEM_ENABLE_CUDA
#include "sfem_Function_incore_cuda.hpp"
#endif

namespace smesh {
    SharedBuffer<idx_t> create_nodeset_from_sidesets(const std::shared_ptr<Mesh>                 &mesh,
                                                     const std::vector<std::shared_ptr<Sideset>> &sidesets);
}

namespace sfem {

    static bool mesh_is_mpi_distributed(const std::shared_ptr<Mesh> &mesh) {
        return mesh && mesh->is_distributed() && mesh->comm() && mesh->comm()->size() > 1 && mesh->distributed() &&
               mesh->distributed()->node_mapping();
    }

    // The values at the fine nodes that are coarse ones too, if given, go into coarse_values, in the order of the
    // nodeset returned.
    static SharedBuffer<idx_t> coarse_nodeset_from_fine_nodeset(const std::shared_ptr<FunctionSpace> &fine_space,
                                                                const std::shared_ptr<FunctionSpace> &coarse_space,
                                                                const SharedBuffer<idx_t>            &fine_nodeset,
                                                                const idx_t                           max_coarse_idx,
                                                                const SharedBuffer<real_t>           &fine_values,
                                                                SharedBuffer<real_t>                 &coarse_values) {
        if (!fine_nodeset || fine_nodeset->size() == 0) {
            return create_host_buffer<idx_t>(0);
        }

        auto fm = fine_space ? fine_space->mesh() : nullptr;
        auto cm = coarse_space ? coarse_space->mesh() : nullptr;
        if (!mesh_is_mpi_distributed(fm) || !mesh_is_mpi_distributed(cm)) {
            ptrdiff_t n   = 0;
            idx_t    *idx = nullptr;
            smesh::hierarchical_create_coarse_indices<idx_t>(
                    max_coarse_idx, fine_nodeset->size(), fine_nodeset->data(), &n, &idx);
            if (fine_values) {
                coarse_values = create_host_buffer<real_t>(n);
                smesh::hierarchical_collect_coarse_values<idx_t>(
                        max_coarse_idx, fine_nodeset->size(), fine_nodeset->data(), fine_values->data(), coarse_values->data());
            }
            return manage_host_buffer<idx_t>(n, idx);
        }

        const ptrdiff_t n_fine_local   = fm->n_nodes();
        const ptrdiff_t n_coarse_local = cm->n_nodes();
        auto            fmap           = fm->distributed()->node_mapping()->data();
        auto            cmap           = cm->distributed()->node_mapping()->data();

        std::unordered_map<smesh::large_idx_t, idx_t> gid_to_coarse;
        gid_to_coarse.reserve(static_cast<size_t>(n_coarse_local));
        for (ptrdiff_t j = 0; j < n_coarse_local; ++j) {
            gid_to_coarse.emplace(cmap[j], static_cast<idx_t>(j));
        }

        // The coarse nodes, each with its place in the fine nodeset.
        std::vector<std::pair<idx_t, ptrdiff_t>> out;
        out.reserve(static_cast<size_t>(fine_nodeset->size()));
        auto fns = fine_nodeset->data();
        for (ptrdiff_t k = 0; k < static_cast<ptrdiff_t>(fine_nodeset->size()); ++k) {
            const idx_t fl = fns[k];
            if (fl < 0 || static_cast<ptrdiff_t>(fl) >= n_fine_local) {
                continue;
            }
            auto it = gid_to_coarse.find(fmap[fl]);
            if (it != gid_to_coarse.end()) {
                out.emplace_back(it->second, k);
            }
        }
        std::sort(out.begin(), out.end());
        const auto same_node = [](const auto &a, const auto &b) { return a.first == b.first; };
        out.erase(std::unique(out.begin(), out.end(), same_node), out.end());

        const ptrdiff_t n   = static_cast<ptrdiff_t>(out.size());
        auto            buf = create_host_buffer<idx_t>(n);
        for (ptrdiff_t i = 0; i < n; ++i) buf->data()[i] = out[i].first;
        if (fine_values) {
            coarse_values = create_host_buffer<real_t>(n);
            for (ptrdiff_t i = 0; i < n; ++i) coarse_values->data()[i] = fine_values->data()[out[i].second];
        }
        return buf;
    }

    class DirichletConditions::Impl {
    public:
        std::shared_ptr<FunctionSpace> space;
        std::vector<struct Condition>  conditions;
        //! The constrained dofs in order, for the team copy (team_prepare), and the conditions'
        //! nodesets they were taken from.
        std::vector<ptrdiff_t>    sorted_dofs;
        std::vector<const void *> sorted_from;
    };

    // Whether the conditions write inside a vector of the space. The components are every rank's alike;
    // the nodes and the values are the rank's own, and a mistake in them ends the job.
    static bool inside(const std::shared_ptr<FunctionSpace>                     &space,
                       const std::vector<struct DirichletConditions::Condition> &conditions) {
        const int       block_size = space->block_size();
        const ptrdiff_t n_nodes    = space->n_dofs() / block_size;
        for (const auto &c : conditions) {
            if (c.component < 0 || c.component >= block_size) {
                fprintf(stderr, "DirichletConditions: component %d of %d\n", c.component, block_size);
                return false;
            }
            const ptrdiff_t    n     = c.nodeset->size();
            const idx_t *const nodes = c.nodeset->data();
            ptrdiff_t          outside{0};
#pragma omp parallel for reduction(+ : outside)
            for (ptrdiff_t i = 0; i < n; ++i) outside += nodes[i] < 0 || nodes[i] >= n_nodes;
            if (outside) {
                SFEM_ERROR("DirichletConditions: %td nodes of a condition are none of the space's %td\n", outside, n_nodes);
                return false;
            }
            if (c.values && ptrdiff_t(c.values->size()) != n) {
                SFEM_ERROR("DirichletConditions: %td values for %td nodes\n", ptrdiff_t(c.values->size()), n);
                return false;
            }
        }
        return true;
    }

    std::shared_ptr<DirichletConditions> DirichletConditions::create(const std::shared_ptr<FunctionSpace> &space,
                                                                     const std::vector<struct Condition>  &conditions) {
        auto dc               = std::make_unique<DirichletConditions>(space);
        dc->impl_->conditions = conditions;

        for (auto &c : dc->impl_->conditions) {
            if (!c.nodeset) {
                // Per-sideset extract uses Sideset::block_id(); multi-block vectors are unioned.
                auto mesh_for_sidesets = space->mesh();
                c.nodeset              = smesh::create_nodeset_from_sidesets(mesh_for_sidesets, c.sidesets);
            }
        }

        if (!inside(space, dc->impl_->conditions)) return nullptr;
        return dc;
    }

    std::shared_ptr<FunctionSpace>                      DirichletConditions::space() { return impl_->space; }
    std::vector<struct DirichletConditions::Condition> &DirichletConditions::conditions() { return impl_->conditions; }

    int DirichletConditions::n_conditions() const { return impl_->conditions.size(); }

    int DirichletConditions::set_time(const real_t time, const real_t global_scale) {
        for (auto &c : impl_->conditions) {
            if (!c.profile_initialized) {
                c.base_value = c.value;
                if (c.values) {
                    c.base_values = create_host_buffer<real_t>(static_cast<ptrdiff_t>(c.values->size()));
                    if (!c.base_values) return SFEM_FAILURE;
                    std::memcpy(c.base_values->data(), c.values->data(), c.values->size() * sizeof(real_t));
                }
                c.profile_initialized = true;
            }

            const real_t scale = global_scale * c.profile.value(time);
            if (c.values) {
                const ptrdiff_t n      = static_cast<ptrdiff_t>(c.values->size());
                const real_t   *base   = c.base_values->data();
                real_t         *values = c.values->data();
#pragma omp parallel for
                for (ptrdiff_t i = 0; i < n; ++i) values[i] = scale * base[i];
            } else {
                c.value = scale * c.base_value;
            }
        }

        return SFEM_SUCCESS;
    }

    DirichletConditions::DirichletConditions(const std::shared_ptr<FunctionSpace> &space) : impl_(std::make_unique<Impl>()) {
        impl_->space = space;
    }

    std::shared_ptr<Constraint> DirichletConditions::derefine(const std::shared_ptr<FunctionSpace> &coarse_space,
                                                              const bool                            as_zero) const {
        SFEM_TRACE_SCOPE("DirichletConditions::derefine");

        auto coarse = std::make_shared<DirichletConditions>(coarse_space);
        auto &conds = impl_->conditions;

        // Hierarchical SS numbering puts coarse nodes at ids 0 .. n_coarse-1.
        // Do not scan the fine SoA with the coarse element type: those local slots are not the
        // coarse subset, so max_node_id can exceed the coarse vector length.
        const int       coarse_bs      = std::max(coarse_space->block_size(), 1);
        const ptrdiff_t n_coarse_nodes = coarse_space->n_dofs() / coarse_bs;
        const idx_t     max_coarse_idx = n_coarse_nodes > 0 ? static_cast<idx_t>(n_coarse_nodes - 1) : static_cast<idx_t>(0);

        for (size_t i = 0; i < conds.size(); i++) {
            if (conds[i].nodeset->size() == 0) {
                continue;
            }

            struct Condition cdc;
            cdc.sidesets  = conds[i].sidesets;
            cdc.component = conds[i].component;
            cdc.value     = as_zero ? 0 : conds[i].value;

            // Intermediate SS levels (e.g. PROTEUS_HEX125) are still semistructured. Recreating
            // the nodeset from sidesets calls LocalSideTable, which has no HEX-SS face tables.
            // Hierarchical / GID filtering of the fine nodeset is valid on serial and MPI.
            if (n_coarse_nodes <= 0) {
                cdc.nodeset = create_host_buffer<idx_t>(0);
            } else {
                cdc.nodeset = coarse_nodeset_from_fine_nodeset(impl_->space,
                                                               coarse_space,
                                                               conds[i].nodeset,
                                                               max_coarse_idx,
                                                               as_zero ? nullptr : conds[i].values,
                                                               cdc.values);
            }

            coarse->impl_->conditions.push_back(cdc);
        }

        return coarse;
    }

    std::shared_ptr<Constraint> DirichletConditions::lor() const {
        assert(false);
        return nullptr;
    }

    DirichletConditions::~DirichletConditions() = default;

    void DirichletConditions::add_condition(const ptrdiff_t local_size,
                                            const ptrdiff_t /*global_size*/,
                                            idx_t *const    idx,
                                            const int       component,
                                            const real_t    value) {
        struct Condition cdc;
        cdc.component = component;
        cdc.value     = value;
        cdc.nodeset   = manage_host_buffer<idx_t>(local_size, idx);
        impl_->conditions.push_back(cdc);
    }

    void DirichletConditions::add_condition(const ptrdiff_t local_size,
                                            const ptrdiff_t /*global_size*/,
                                            idx_t *const    idx,
                                            const int       component,
                                            real_t *const   values) {
        struct Condition cdc;
        cdc.component = component;
        cdc.value     = 0;
        cdc.nodeset   = manage_host_buffer<idx_t>(local_size, idx);
        cdc.values    = manage_host_buffer<real_t>(local_size, values);
        impl_->conditions.push_back(cdc);
    }

    static SharedBuffer<real_t> values_at(const SharedBuffer<real_t> &values, const SharedBuffer<ptrdiff_t> &entries) {
        const ptrdiff_t n   = entries->size();
        auto            ret = create_host_buffer<real_t>(n);
        for (ptrdiff_t i = 0; i < n; ++i) ret->data()[i] = values->data()[entries->data()[i]];
        return ret;
    }

    // FIXME check for duplicate sidesets read from disk!
    std::shared_ptr<DirichletConditions> DirichletConditions::create_from_env(const std::shared_ptr<FunctionSpace> &space) {
        SFEM_TRACE_SCOPE("DirichletConditions::create_from_env");

        auto  dc                       = std::make_unique<DirichletConditions>(space);
        char *SFEM_DIRICHLET_NODESET   = 0;
        char *SFEM_DIRICHLET_SIDESET   = 0;
        char *SFEM_DIRICHLET_VALUE     = 0;
        char *SFEM_DIRICHLET_COMPONENT = 0;

        SFEM_READ_ENV(SFEM_DIRICHLET_NODESET, );
        SFEM_READ_ENV(SFEM_DIRICHLET_VALUE, );
        SFEM_READ_ENV(SFEM_DIRICHLET_COMPONENT, );
        SFEM_READ_ENV(SFEM_DIRICHLET_SIDESET, );

        assert(!SFEM_DIRICHLET_NODESET || !SFEM_DIRICHLET_SIDESET);

        if (!SFEM_DIRICHLET_NODESET && !SFEM_DIRICHLET_SIDESET) return dc;

        auto comm = space->mesh()->comm();
        int  rank = comm->rank();

        auto &conds = dc->impl_->conditions;

        char       *sets     = SFEM_DIRICHLET_SIDESET ? SFEM_DIRICHLET_SIDESET : SFEM_DIRICHLET_NODESET;
        const char *splitter = ",";
        int         count    = 1;
        {
            int i = 0;
            while (sets[i]) {
                count += (sets[i++] == splitter[0]);
                assert((size_t)i <= strlen(sets));
            }
        }

        printf("conds = %d, splitter=%c\n", count, splitter[0]);

        // For the lists of nodes: their length, and the entry each node of this rank came from.
        std::vector<std::pair<ptrdiff_t, SharedBuffer<ptrdiff_t>>> listed;

        // NODESET/SIDESET
        {
            const char *pch = strtok(sets, splitter);
            int         i   = 0;
            while (pch != NULL) {
                printf("Reading file (%d/%d): %s\n", ++i, count, pch);
                struct Condition cdc;
                cdc.value     = 0;
                cdc.component = 0;

                if (SFEM_DIRICHLET_NODESET) {
                    cdc.nodeset = Buffer<idx_t>::from_file(smesh::Path(pch));
                    if (!cdc.nodeset) {
                        SFEM_ERROR("Failed to read file %s\n", pch);
                        break;
                    }
                    listed.emplace_back(cdc.nodeset->size(), nullptr);
                    cdc.nodeset = space->nodes_from_file_ids(cdc.nodeset, &listed.back().second);
                    if (!cdc.nodeset) return nullptr;
                } else {
                    cdc.sidesets.push_back(Sideset::create_from_file(comm, smesh::Path(pch)));
                    auto mesh_for_sidesets = space->mesh();
                    cdc.nodeset            = smesh::create_nodeset_from_sidesets(mesh_for_sidesets, cdc.sidesets);
                }

                conds.push_back(cdc);

                pch = strtok(NULL, splitter);
            }
        }

        if (SFEM_DIRICHLET_COMPONENT) {
            const char *pch = strtok(SFEM_DIRICHLET_COMPONENT, splitter);
            int         i   = 0;
            while (pch != NULL) {
                printf("Parsing comps (%d/%d): %s\n", i + 1, count, pch);
                if (i >= int(conds.size())) {
                    fprintf(stderr, "SFEM_DIRICHLET_COMPONENT: more components than sets (%d)\n", int(conds.size()));
                    return nullptr;
                }
                conds[i].component = atoi(pch);
                i++;

                pch = strtok(NULL, splitter);
            }
        }

        if (SFEM_DIRICHLET_VALUE) {
            static const char *path_key     = "path:";
            const int          path_key_len = strlen(path_key);

            const char *pch = strtok(SFEM_DIRICHLET_VALUE, splitter);
            int         i   = 0;
            while (pch != NULL) {
                printf("Parsing  values (%d/%d): %s\n", i + 1, count, pch);
                if (i >= int(conds.size())) {
                    fprintf(stderr, "SFEM_DIRICHLET_VALUE: more values than sets (%d)\n", int(conds.size()));
                    return nullptr;
                }

                if (strncmp(pch, path_key, path_key_len) == 0) {
                    conds[i].value = 0;

                    auto values = Buffer<real_t>::from_file(smesh::Path(pch + path_key_len));
                    if (!values) {
                        SFEM_ERROR("Failed to read file %s\n", pch + path_key_len);
                    }
                    const ptrdiff_t lsize = values ? (ptrdiff_t)values->size() : 0;

                    const ptrdiff_t n_expected = listed.empty() ? (ptrdiff_t)conds[i].nodeset->size() : listed[i].first;
                    if (n_expected != lsize) {
                        if (!rank) {
                            SFEM_ERROR(
                                    "read_boundary_conditions: len(idx) != len(values) (%ld != "
                                    "%ld)\nfile:%s\n",
                                    (long)n_expected,
                                    (long)lsize,
                                    pch + path_key_len);
                        }
                    }

                    conds[i].values = listed.empty() ? values : values_at(values, listed[i].second);

                } else {
                    conds[i].value = atof(pch);
                }
                i++;

                pch = strtok(NULL, splitter);
            }
        }

        if (!inside(space, conds)) return nullptr;
        return dc;
    }
#ifdef SFEM_ENABLE_RYAML
    std::shared_ptr<DirichletConditions> DirichletConditions::create_from_yaml(const std::shared_ptr<FunctionSpace> &space,
                                                                               const ryml::ConstNodeRef             &node,
                                                                               const SidesetLookup                  &lookup) {
        SFEM_TRACE_SCOPE("DirichletConditions::create_from_yaml");

        auto dc = std::make_unique<DirichletConditions>(space);

        for (auto c : node.children()) {
            std::vector<std::shared_ptr<Sideset>> sidesets;
            std::shared_ptr<Buffer<idx_t>>        nodeset;
            // For a list of nodes: its length, and the entry each node of this rank came from.
            ptrdiff_t               n_listed{0};
            SharedBuffer<ptrdiff_t> listed;

            const ConditionItem item("dirichlet_conditions", c);
            if (!item.only({"type", "format", "name", "path", "parent", "lfi", "nodes", "component", "value", "profile"}) ||
                (item.has("type") && !item.one_of("type", {"sideset", "nodeset"}))) {
                return nullptr;
            }

            const bool is_sideset = item.text("type") == "sideset";
            const bool is_file    = item.text("format") == "file";
            const bool is_expr    = item.text("format") == "expr";
            const bool is_name    = item.text("format") == "name";

            // A list of nodes written in the item needs no format.
            const bool valid = is_sideset
                                       ? item.one_of("format", {"name", "file", "expr"})
                                       : (item.has("format") ? item.one_of("format", {"file", "expr"}) : item.required("nodes"));
            if (!valid || (is_file && !item.required("path")) || (is_sideset && is_name && !item.required("name")) ||
                (is_sideset && is_expr && !(item.required("parent") && item.required("lfi"))) ||
                (!is_sideset && !is_file && !item.required("nodes")) || !item.numbers("component") || !item.required("value") ||
                (!c["value"].is_map() && !item.numbers("value"))) {
                return nullptr;
            }

            if (is_sideset) {
                if (is_name) {
                    std::string name;
                    c["name"].load(&name);
                    sidesets = lookup.find(name);
                    if (sidesets.empty()) {
                        fprintf(stderr, "DirichletConditions: no sideset named \"%s\"\n", name.c_str());
                        return nullptr;
                    }
                } else if (is_file) {
                    std::string path;
                    c["path"].load(&path);
                    sidesets = {read_sideset(space->mesh(), lookup.resolve(path))};
                    if (!sidesets[0]) return nullptr;
                } else if (is_expr) {
                    if (!c["parent"].is_seq() || !c["lfi"].is_seq() || c["parent"].num_children() != c["lfi"].num_children()) {
                        item.fail("parent and lfi must be lists of the same length");
                        return nullptr;
                    }

                    ptrdiff_t size   = c["parent"].num_children();
                    auto      parent = create_host_buffer<element_idx_t>(size);
                    auto      lfi    = create_host_buffer<int16_t>(size);

                    ptrdiff_t parent_count = 0;
                    for (auto p : c["parent"]) {
                        p.load(&parent->data()[parent_count++]);
                    }

                    ptrdiff_t lfi_count = 0;
                    for (auto p : c["lfi"]) {
                        p.load(&lfi->data()[lfi_count++]);
                    }

                    sidesets = {std::make_shared<Sideset>(space->mesh()->comm(), parent, lfi)};
                }

                nodeset = sidesets.size() == 1 ? smesh::create_nodeset_from_sideset(space->mesh(), sidesets[0])
                                               : smesh::create_nodeset_from_sidesets(space->mesh(), sidesets);
            } else {
                if (is_file) {
                    std::string path;
                    c["path"].load(&path);
                    path    = lookup.resolve(path);
                    nodeset = Buffer<idx_t>::from_file(smesh::Path(path));
                    if (!nodeset) {
                        SFEM_ERROR("Unable to read file %s!\n", path.c_str());
                    }
                } else {
                    ptrdiff_t size  = c["nodes"].num_children();
                    nodeset         = create_host_buffer<idx_t>(size);
                    ptrdiff_t count = 0;
                    for (auto p : c["nodes"]) {
                        p.load(&nodeset->data()[count++]);
                    }
                }

                n_listed = nodeset->size();
                nodeset  = space->nodes_from_file_ids(nodeset, &listed);
                if (!nodeset) return nullptr;
            }

            std::vector<int>     component;
            std::vector<real_t>  value;
            SharedBuffer<real_t> file_values;
            auto                 node_value     = c["value"];
            auto                 node_component = c["component"];

            if (node_value.is_map()) {
                if (!node_value.has_child("path")) {
                    item.fail("a value read from a file requires its path");
                    return nullptr;
                }

                std::string value_path;
                node_value["path"].load(&value_path);
                value_path  = lookup.resolve(value_path);
                file_values = Buffer<real_t>::from_file(smesh::Path(value_path));
                const ptrdiff_t n_expected = listed ? n_listed : static_cast<ptrdiff_t>(nodeset->size());
                if (!file_values || static_cast<ptrdiff_t>(file_values->size()) != n_expected) {
                    SFEM_ERROR("Dirichlet value file %s has %td entries; expected %td\n",
                               value_path.c_str(),
                               file_values ? static_cast<ptrdiff_t>(file_values->size()) : ptrdiff_t(0),
                               n_expected);
                    return nullptr;
                }
                if (listed) file_values = values_at(file_values, listed);
            } else if (node_value.is_seq()) {
                node_value.load(&value);
            } else {
                value.resize(1);
                node_value.load(&value[0]);
            }

            if (node_component.is_seq()) {
                node_component.load(&component);
            } else {
                component.resize(1);
                node_component.load(&component[0]);
            }

            if (file_values && component.size() != 1) {
                item.fail("a value read from a file requires exactly one component");
                return nullptr;
            }

            if (!file_values && component.size() != value.size()) {
                item.fail(std::to_string(component.size()) + " components and " + std::to_string(value.size()) + " values");
                return nullptr;
            }

            LoadProfile profile;
            if (c.has_child("profile") && LoadProfile::from_yaml(c["profile"], profile, lookup.base_dir) != SFEM_SUCCESS) return nullptr;

            for (size_t i = 0; i < component.size(); i++) {
                struct Condition cdc;
                cdc.component = component[i];
                cdc.value     = file_values ? 0 : value[i];
                cdc.values    = file_values;
                cdc.sidesets = sidesets;
                cdc.nodeset = nodeset;
                cdc.profile = profile;
                dc->impl_->conditions.push_back(cdc);
            }
        }

        if (!inside(space, dc->impl_->conditions)) return nullptr;
        return dc;
    }
#endif

    std::shared_ptr<DirichletConditions> DirichletConditions::create_from_yaml(const std::shared_ptr<FunctionSpace> &space,
                                                                               std::string                           yaml) {
        SFEM_TRACE_SCOPE("DirichletConditions::create_from_yaml");

#ifdef SFEM_ENABLE_RYAML

        ryml::Tree tree  = ryml::parse_in_place(ryml::to_substr(yaml));
        auto       conds = tree["dirichlet_conditions"];
        return create_from_yaml(space, conds);

#else
        SFEM_UNUSED(space);
        SFEM_UNUSED(yaml);
        SFEM_ERROR("This functionaly requires -DSFEM_ENABLE_RYAML=ON\n");
        return nullptr;
#endif
    }

    std::shared_ptr<DirichletConditions> DirichletConditions::create_from_file(const std::shared_ptr<FunctionSpace> &space,
                                                                               const std::string                    &path) {
        std::ifstream is(path);
        if (!is.good()) {
            SFEM_ERROR("Unable to read file %s\n", path.c_str());
        }

        std::ostringstream contents;
        contents << is.rdbuf();
        auto yaml = contents.str();
        is.close();

        return create_from_yaml(space, std::move(yaml));
    }

    int DirichletConditions::apply(real_t *const x) {
        SFEM_TRACE_SCOPE("DirichletConditions::apply");

        for (auto &c : impl_->conditions) {
            if (c.nodeset->size() == 0) continue;
            if (c.values) {
                constraint_nodes_to_values_vec(
                        c.nodeset->size(), c.nodeset->data(), impl_->space->block_size(), c.component, c.values->data(), x);
            } else {
                constraint_nodes_to_value_vec(
                        c.nodeset->size(), c.nodeset->data(), impl_->space->block_size(), c.component, c.value, x);
            }
        }

        return SFEM_SUCCESS;
    }

    int DirichletConditions::value(const real_t *const x, real_t *const out) {
        SFEM_TRACE_SCOPE("DirichletConditions::value");

        // This is pure algebraic energy (may need to scale with boundary mass matrix for proper energy)
        for (auto &c : impl_->conditions) {
            if (c.values) {
                constraint_objective_nodes_to_values_vec(
                        c.nodeset->size(), c.nodeset->data(), impl_->space->block_size(), c.component, c.values->data(), x, out);
            } else {
                constraint_objective_nodes_to_value_vec(
                        c.nodeset->size(), c.nodeset->data(), impl_->space->block_size(), c.component, c.value, x, out);
            }
        }

        return SFEM_SUCCESS;
    }

    int DirichletConditions::value_steps(const real_t       *x,
                                         const real_t       *h,
                                         const int           nsteps,
                                         const real_t *const steps,
                                         real_t *const       out) {
        SFEM_TRACE_SCOPE("DirichletConditions::value_steps");
        for (auto &c : impl_->conditions) {
            if (c.values) {
                constraint_objective_nodes_to_values_vec_steps(c.nodeset->size(),
                                                               c.nodeset->data(),
                                                               impl_->space->block_size(),
                                                               c.component,
                                                               c.values->data(),
                                                               x,
                                                               h,
                                                               nsteps,
                                                               steps,
                                                               out);
            } else {
                constraint_objective_nodes_to_value_vec_steps(c.nodeset->size(),
                                                              c.nodeset->data(),
                                                              impl_->space->block_size(),
                                                              c.component,
                                                              c.value,
                                                              x,
                                                              h,
                                                              nsteps,
                                                              steps,
                                                              out);
            }
        }
        return SFEM_SUCCESS;
    }

    int DirichletConditions::gradient(const real_t *const x, real_t *const g) {
        SFEM_TRACE_SCOPE("DirichletConditions::gradient");

        for (auto &c : impl_->conditions) {
            if (c.nodeset->size() == 0) continue;
            if (c.values) {
                constraint_gradient_nodes_to_values_vec(
                        c.nodeset->size(), c.nodeset->data(), impl_->space->block_size(), c.component, c.values->data(), x, g);

            } else {
                constraint_gradient_nodes_to_value_vec(
                        c.nodeset->size(), c.nodeset->data(), impl_->space->block_size(), c.component, c.value, x, g);
            }
        }

        return SFEM_SUCCESS;
    }

    int DirichletConditions::apply_value(const real_t value, real_t *const x) {
        SFEM_TRACE_SCOPE("DirichletConditions::apply_value");

        for (auto &c : impl_->conditions) {
            if (c.nodeset->size() == 0) continue;
            constraint_nodes_to_value_vec(
                    c.nodeset->size(), c.nodeset->data(), impl_->space->block_size(), c.component, value, x);
        }

        return SFEM_SUCCESS;
    }

    int DirichletConditions::copy_constrained_dofs(const real_t *const src, real_t *const dest) {
        SFEM_TRACE_SCOPE("DirichletConditions::copy_constrained_dofs");

        for (auto &c : impl_->conditions) {
            if (c.nodeset->size() == 0) continue;
            constraint_nodes_copy_vec(c.nodeset->size(), c.nodeset->data(), impl_->space->block_size(), c.component, src, dest);
        }

        return SFEM_SUCCESS;
    }

    int DirichletConditions::team_prepare() {
        std::vector<const void *> from;
        for (auto &c : impl_->conditions) from.push_back(c.nodeset ? (const void *)c.nodeset->data() : nullptr);
        if (from == impl_->sorted_from && !impl_->sorted_dofs.empty()) return SFEM_SUCCESS;
        const int bs = impl_->space->block_size();
        impl_->sorted_dofs.clear();
        for (auto &c : impl_->conditions) {
            const idx_t *const nodes = c.nodeset->data();
            for (ptrdiff_t k = 0; k < (ptrdiff_t)c.nodeset->size(); ++k) impl_->sorted_dofs.push_back((ptrdiff_t)nodes[k] * bs + c.component);
        }
        std::sort(impl_->sorted_dofs.begin(), impl_->sorted_dofs.end());
        impl_->sorted_dofs.erase(std::unique(impl_->sorted_dofs.begin(), impl_->sorted_dofs.end()), impl_->sorted_dofs.end());
        impl_->sorted_from = std::move(from);
        return SFEM_SUCCESS;
    }

    int DirichletConditions::team_copy_constrained_dofs(const Team &team, const real_t *const src, real_t *const dest) {
        const ptrdiff_t *const dofs = impl_->sorted_dofs.data();
        const ptrdiff_t        n    = (ptrdiff_t)impl_->sorted_dofs.size();
        const ptrdiff_t        b    = std::lower_bound(dofs, dofs + n, team.begin) - dofs;
        const ptrdiff_t        e    = std::lower_bound(dofs, dofs + n, team.end) - dofs;
        for (ptrdiff_t k = b; k < e; ++k) dest[dofs[k]] = src[dofs[k]];
        return SFEM_SUCCESS;
    }

    int DirichletConditions::team_apply_zero(const Team &team, real_t *const x) {
        const ptrdiff_t *const dofs = impl_->sorted_dofs.data();
        const ptrdiff_t        n    = (ptrdiff_t)impl_->sorted_dofs.size();
        const ptrdiff_t        b    = std::lower_bound(dofs, dofs + n, team.begin) - dofs;
        const ptrdiff_t        e    = std::lower_bound(dofs, dofs + n, team.end) - dofs;
        for (ptrdiff_t k = b; k < e; ++k) x[dofs[k]] = 0;
        return SFEM_SUCCESS;
    }

    int DirichletConditions::hessian_crs(const real_t *const  /*x*/,
                                         const count_t *const rowptr,
                                         const idx_t *const   colidx,
                                         real_t *const        values) {
        SFEM_TRACE_SCOPE("DirichletConditions::hessian_crs");

        for (auto &c : impl_->conditions) {
            if (c.nodeset->size() == 0) continue;
            crs_constraint_nodes_to_identity_vec(
                    c.nodeset->size(), c.nodeset->data(), impl_->space->block_size(), c.component, 1, rowptr, colidx, values);
        }

        return SFEM_SUCCESS;
    }

    int DirichletConditions::hessian_bsr(const real_t *const  x,
                                         const count_t *const rowptr,
                                         const idx_t *const   colidx,
                                         real_t *const        values) {
        return hessian_bsr_typed(x, rowptr, colidx, smesh::SMESH_DEFAULT, values);
    }

    int DirichletConditions::hessian_bsr_typed(const real_t *const /*x*/,
                                               const count_t *const         rowptr,
                                               const idx_t *const           colidx,
                                               const smesh::PrimitiveType values_type,
                                               void *const                  values) {
        SFEM_TRACE_SCOPE("DirichletConditions::hessian_bsr");

        return with_tangent_values(values_type, values, [&](auto *const v) {
            for (auto &c : impl_->conditions) {
                if (c.nodeset->size() == 0) continue;

                bsr_constraint_nodes_to_identity_vec(
                        c.nodeset->size(), c.nodeset->data(), impl_->space->block_size(), c.component, 1, rowptr, colidx, v);
            }
            return SFEM_SUCCESS;
        });
    }

    int DirichletConditions::mask(mask_t *mask) {
        SFEM_TRACE_SCOPE("DirichletConditions::mask");

        const int block_size = impl_->space->block_size();
        for (auto &c : impl_->conditions) {
            if (c.nodeset->size() == 0) continue;

            auto nodeset = c.nodeset->data();
            for (ptrdiff_t node = 0; node < (ptrdiff_t)c.nodeset->size(); node++) {
                const ptrdiff_t idx = nodeset[node] * block_size + c.component;
                mask_set(idx, mask);
            }
        }

        return SFEM_SUCCESS;
    }

#ifndef SFEM_ENABLE_CUDA
    std::shared_ptr<Constraint> to_device(const std::shared_ptr<DirichletConditions> &dc) {
        return dc;
    }

    int refresh_device(Constraint &) { return SFEM_SUCCESS; }
#endif

    std::shared_ptr<Constraint> DirichletConditions::create(const std::shared_ptr<FunctionSpace> &space,
                                                            const std::vector<struct Condition>  &conditions,
                                                            const ExecutionSpace                  es) {
        auto conds = DirichletConditions::create(space, conditions);
        if (!conds) return nullptr;
        if (es == EXECUTION_SPACE_DEVICE) {
            return to_device(conds);
        }
        return conds;
    }

    std::shared_ptr<Constraint> DirichletConditions::create_from_env(const std::shared_ptr<FunctionSpace> &space,
                                                                     const ExecutionSpace                  es) {
        auto conds = DirichletConditions::create_from_env(space);
        if (!conds) return nullptr;
        if (es == EXECUTION_SPACE_DEVICE) {
            return to_device(conds);
        }
        return conds;
    }

}  // namespace sfem
