#include "sfem_CaseFile.hpp"

#ifdef SFEM_ENABLE_RYAML

#include <climits>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <sstream>

#include "sfem_CaseRead.hpp"
#include "smesh_communicator.hpp"
#include "smesh_path.hpp"

namespace sfem {

    namespace {
        bool starts_with(const std::string &s, const std::string &prefix) { return s.compare(0, prefix.size(), prefix) == 0; }

        enum class Match { NONE, PREFIX, LEAF, SUBTREE };

        Match match(const CaseSchema &schema, const std::string &path) {
            Match best = Match::NONE;
            for (size_t k = 0; k < schema.n_keys; ++k) {
                const char *const entry = schema.keys[k];
                std::string       pattern(entry);
                const bool        subtree = pattern.size() > 2 && pattern.compare(pattern.size() - 2, 2, ".*") == 0;
                if (subtree) {
                    pattern.resize(pattern.size() - 2);
                    if (path == pattern || starts_with(path, pattern + ".") || starts_with(path, pattern + "[]")) {
                        return Match::SUBTREE;
                    }
                }
                if (path == pattern) {
                    best = Match::LEAF;
                } else if (best == Match::NONE && (starts_with(pattern, path + ".") || starts_with(pattern, path + "[]"))) {
                    best = Match::PREFIX;
                }
            }
            return best;
        }

        int validate(const CaseSchema &schema, const ryml::ConstNodeRef &node, const std::string &path) {
            if (!path.empty()) {
                const Match m = match(schema, path);
                if (m == Match::NONE) {
                    fprintf(stderr,
                            "%s: unknown key \"%s\"%s\n",
                            schema.name,
                            path.c_str(),
                            path == "mesh.refine" ? " (it is mesh.semistructured_level)" : "");
                    return SFEM_FAILURE;
                }
                if (m == Match::SUBTREE || m == Match::LEAF) return SFEM_SUCCESS;
            }

            if (node.is_map()) {
                for (auto child : node.children()) {
                    const auto        k   = child.key();
                    const std::string key = std::string(k.str, k.len);
                    if (validate(schema, child, path.empty() ? key : path + "." + key) != SFEM_SUCCESS) return SFEM_FAILURE;
                }
                return SFEM_SUCCESS;
            }

            if (node.is_seq()) {
                for (auto child : node.children()) {
                    if (validate(schema, child, path + "[]") != SFEM_SUCCESS) return SFEM_FAILURE;
                }
                return SFEM_SUCCESS;
            }

            fprintf(stderr, "%s: \"%s\" needs a value below it\n", schema.name, path.c_str());
            return SFEM_FAILURE;
        }

        std::vector<std::string> split(const std::string &s, const char sep) {
            std::vector<std::string> parts;
            std::stringstream        ss(s);
            std::string              part;
            while (std::getline(ss, part, sep)) parts.push_back(part);
            return parts;
        }

        bool is_index(const std::string &s) {
            if (s.empty()) return false;
            for (char c : s) {
                if (c < '0' || c > '9') return false;
            }
            return true;
        }

        /// "a.b.c=value", the value YAML: a scalar, or a flow list or map.
        /// `parsed` keeps the trees the values were parsed into: merge_with refers to their
        /// strings rather than copying them.
        int apply_override(const char *const      name,
                           ryml::Tree            &tree,
                           std::list<ryml::Tree> &parsed_values,
                           const std::string     &assignment) {
            const auto eq = assignment.find('=');
            if (eq == std::string::npos || eq == 0) {
                fprintf(stderr, "%s: override \"%s\" is not key=value\n", name, assignment.c_str());
                return SFEM_FAILURE;
            }

            const std::string path  = assignment.substr(0, eq);
            const std::string value = "v: " + assignment.substr(eq + 1);

            parsed_values.push_back(ryml::parse_in_arena(ryml::to_csubstr(value)));
            ryml::Tree &parsed = parsed_values.back();

            const auto    keys = split(path, '.');
            ryml::id_type node = tree.root_id();
            for (size_t k = 0; k < keys.size(); ++k) {
                const auto &key = keys[k];
                if (tree.is_seq(node)) {
                    if (!is_index(key) || std::stoul(key) >= (size_t)tree.num_children(node)) {
                        fprintf(stderr, "%s: override \"%s\": no item %s\n", name, path.c_str(), key.c_str());
                        return SFEM_FAILURE;
                    }
                    node = tree.child(node, (ryml::id_type)std::stoul(key));
                    continue;
                }

                // A key the path goes on through holds a mapping: a missing one is added as one, a
                // value is replaced by one (a node made a map in place would still be a value).
                const bool    leaf  = k + 1 == keys.size();
                ryml::id_type child = tree.find_child(node, ryml::to_csubstr(key));
                if (child != ryml::NONE && !leaf && !tree.is_container(child)) {
                    const ryml::id_type before = tree.prev_sibling(child);
                    tree.remove(child);
                    child = tree.insert_child(node, before);
                    tree.set_key(child, tree.to_arena(ryml::to_csubstr(key)));
                    tree.set_map(child);
                }
                if (child == ryml::NONE) {
                    child = tree.append_child(node);
                    tree.set_key(child, tree.to_arena(ryml::to_csubstr(key)));
                    if (leaf) {
                        tree.set_val(child, "");
                    } else {
                        tree.set_map(child);
                    }
                }
                node = child;
            }

            // merge_with copies the source's key along with its value; the node keeps its own.
            const bool          keyed = tree.has_key(node);
            const ryml::csubstr key   = keyed ? tree.key(node) : ryml::csubstr();
            if (tree.has_children(node)) tree.remove_children(node);
            tree.merge_with(&parsed, parsed["v"].id(), node);
            if (keyed) tree.set_key(node, key);
            return SFEM_SUCCESS;
        }

        // The directory relative paths in the case file are read against.
        std::string case_dir(const std::string &path) {
            const auto slash = path.find_last_of('/');
            return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
        }

        // The file's contents; false, with the reason on stderr, when it cannot be read.
        // A read that stops part way, or throws (an allocation), is a failure too: across ranks rank 0
        // must reach the size's broadcast whatever happened here.
        bool read_file(const char *const name, const std::string &path, std::string &contents) {
            try {
                std::ifstream is(path);
                if (!is.good()) {
                    fprintf(stderr, "%s: unable to read %s\n", name, path.c_str());
                    return false;
                }
                std::stringstream ss;
                // An empty file inserts nothing, which would mark the copy failed.
                if (is.peek() != std::ifstream::traits_type::eof()) ss << is.rdbuf();
                if (is.bad() || ss.fail()) {
                    fprintf(stderr, "%s: %s could not be read whole\n", name, path.c_str());
                    return false;
                }
                contents = ss.str();
                return true;
            } catch (const std::exception &e) {
                fprintf(stderr, "%s: reading %s failed: %s\n", name, path.c_str(), e.what());
                return false;
            }
        }
    }  // namespace

    int CaseFile::read(const std::shared_ptr<smesh::Communicator> &comm,
                       const std::string                          &path,
                       const std::vector<std::string>             &overrides,
                       const CaseSchema                           &schema) {
        std::string contents;
        if (!comm || comm->size() == 1) {
            return read_file(schema.name, path, contents) ? parse(contents, case_dir(path), overrides, schema) : SFEM_FAILURE;
        }

        // Its size first, -1 for a file rank 0 could not read; then the contents.
        int64_t size = -1;
        if (comm->rank() == 0 && read_file(schema.name, path, contents)) size = (int64_t)contents.size();
        comm->broadcast(&size, 1, 0);
        if (size < 0) return SFEM_FAILURE;
        // One message carries at most INT_MAX bytes; the same size, so the same answer, on every rank.
        if (size > (int64_t)INT_MAX) {
            if (comm->rank() == 0) {
                fprintf(stderr, "%s: %s is too large to send (%lld bytes)\n", schema.name, path.c_str(), (long long)size);
            }
            return SFEM_FAILURE;
        }
        contents.resize(size);
        if (size > 0) comm->broadcast(contents.data(), (int)size, 0);

        return parse(contents, case_dir(path), overrides, schema);
    }

    int CaseFile::parse(const std::string              &yaml,
                        const std::string              &base_dir,
                        const std::vector<std::string> &overrides,
                        const CaseSchema               &schema) {
        name_     = schema.name;
        tree_     = ryml::parse_in_arena(ryml::to_csubstr(yaml));
        base_dir_ = base_dir;

        if (!tree_.rootref().is_map()) {
            if (tree_.rootref().has_children()) {
                fprintf(stderr, "%s: the document must be a map\n", schema.name);
                return SFEM_FAILURE;
            }
            tree_.rootref().set_map();
        }

        for (const auto &o : overrides) {
            if (apply_override(schema.name, tree_, overrides_, o) != SFEM_SUCCESS) return SFEM_FAILURE;
        }

        return validate(schema, tree_.crootref(), "");
    }

    ryml::ConstNodeRef CaseFile::root() const { return tree_.crootref(); }
    const std::string &CaseFile::base_dir() const { return base_dir_; }

    std::string CaseFile::emit() const { return ryml::emitrs_yaml<std::string>(tree_); }

    std::string CaseFile::resolve(const std::string &path) const {
        if (path.empty() || path[0] == '/' || base_dir_.empty()) return path;
        return (smesh::Path(base_dir_) / path).to_string();
    }

    ryml::ConstNodeRef CaseFile::conditions(const ryml::ConstNodeRef &node, const char *const key) const {
        using namespace case_read;
        if (!node.is_map() || !node.has_child("file")) return node;

        const std::string path = resolve(read_string(node, "file", ""));
        std::ifstream     is(path);
        if (!is.good()) {
            fprintf(stderr, "%s: unable to read %s\n", name_, path.c_str());
            return ryml::ConstNodeRef();
        }
        std::stringstream contents;
        contents << is.rdbuf();
        documents_.push_back(ryml::parse_in_arena(ryml::to_csubstr(contents.str())));
        auto root = documents_.back().crootref();
        if (!root.is_map() || !root.has_child(ryml::to_csubstr(key))) {
            fprintf(stderr, "%s: %s has no %s\n", name_, path.c_str(), key);
            return ryml::ConstNodeRef();
        }
        return root[ryml::to_csubstr(key)];
    }

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
