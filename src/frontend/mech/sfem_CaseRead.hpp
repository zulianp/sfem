#ifndef SFEM_CASE_READ_HPP
#define SFEM_CASE_READ_HPP

// Readers of a case's YAML nodes, shared by the Playground and its contact backends. A missing
// key, or a node that is not readable (child() of a missing key), reads as the fallback.

#include "sfem_base.hpp"

#ifdef SFEM_ENABLE_RYAML

#include <ryml.hpp>
#include <ryml_std.hpp>

#include <string>
#include <vector>

namespace sfem {
    namespace case_read {

        inline std::string as_string(const ryml::ConstNodeRef &node) {
            const auto v = node.val();
            return std::string(v.str, v.len);
        }

        template <typename T>
        T read(const ryml::ConstNodeRef &parent, const char *key, const T fallback) {
            if (!parent.readable() || !parent.has_child(ryml::to_csubstr(key))) return fallback;
            T value = fallback;
            parent[ryml::to_csubstr(key)].load(&value);
            return value;
        }

        inline std::string read_string(const ryml::ConstNodeRef &parent, const char *key, const std::string &fallback) {
            if (!parent.readable() || !parent.has_child(ryml::to_csubstr(key))) return fallback;
            return as_string(parent[ryml::to_csubstr(key)]);
        }

        template <typename T>
        std::vector<T> read_list(const ryml::ConstNodeRef &parent, const char *key, const std::vector<T> &fallback) {
            if (!parent.readable() || !parent.has_child(ryml::to_csubstr(key))) return fallback;
            std::vector<T> values;
            for (auto item : parent[ryml::to_csubstr(key)].children()) {
                T v{};
                item.load(&v);
                values.push_back(v);
            }
            return values;
        }

        inline bool has(const ryml::ConstNodeRef &parent, const char *key) {
            return parent.readable() && parent.has_child(ryml::to_csubstr(key));
        }

        /// The child, or an empty node that every reader here treats as absent. Indexing a
        /// missing key and then indexing below it is undefined in ryml.
        inline ryml::ConstNodeRef child(const ryml::ConstNodeRef &parent, const char *key) {
            return has(parent, key) ? parent[ryml::to_csubstr(key)] : ryml::ConstNodeRef();
        }

        inline int axis_of(const std::string &name) {
            if (name == "x" || name == "0") return 0;
            if (name == "y" || name == "1") return 1;
            if (name == "z" || name == "2") return 2;
            return -1;
        }

    }  // namespace case_read
}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
#endif  // SFEM_CASE_READ_HPP
