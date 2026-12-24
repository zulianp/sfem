#ifndef SFEM_CONDITION_ITEM_HPP
#define SFEM_CONDITION_ITEM_HPP

#include "sfem_config.h"

#ifdef SFEM_ENABLE_RYAML

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>

#if defined(RYML_SINGLE_HEADER)
#include <ryml_all.hpp>
#else
#include <ryml.hpp>
#endif

namespace sfem {

    /// An item of a list of boundary conditions (dirichlet_conditions, neumann_conditions).
    class ConditionItem {
    public:
        ConditionItem(const char *const list, const ryml::ConstNodeRef &item) : list_(list), item_(item) {}

        bool has(const char *const key) const { return item_.has_child(ryml::to_csubstr(key)); }

        /// The key's text, empty where the item does not have it.
        std::string text(const char *const key) const {
            if (!has(key) || !item_[ryml::to_csubstr(key)].has_val()) return {};
            const auto val = item_[ryml::to_csubstr(key)].val();
            return std::string(val.str, val.len);
        }

        /// Whether every key is one of `keys`; a message names the first that is not.
        bool only(const std::initializer_list<const char *> &keys) const {
            if (!item_.is_map()) return fail("an item is not a mapping");
            for (const auto child : item_.children()) {
                const std::string key(child.key().str, child.key().len);
                if (std::find(keys.begin(), keys.end(), key) == keys.end()) return fail("unknown key \"" + key + "\"");
            }
            return true;
        }

        /// Whether the key's text is one of `values`; a message says what it is otherwise.
        bool one_of(const char *const key, const std::initializer_list<const char *> &values) const {
            const std::string value = text(key);
            if (std::find(values.begin(), values.end(), value) != values.end()) return true;
            std::string expected;
            for (const char *const v : values) expected += std::string(expected.empty() ? "" : ", ") + v;
            return fail(std::string(key) + " \"" + value + "\", expected one of: " + expected);
        }

        /// Whether the item has the key.
        bool required(const char *const key) const { return has(key) || fail(std::string("no ") + key); }

        /// Whether the key holds a number, or a list of numbers.
        bool numbers(const char *const key) const {
            if (!required(key)) return false;
            const auto node      = item_[ryml::to_csubstr(key)];
            const auto is_number = [](const ryml::ConstNodeRef &n) {
                if (!n.has_val() || !n.val().len) return false;
                const std::string val(n.val().str, n.val().len);
                char             *end{nullptr};
                std::strtod(val.c_str(), &end);
                return end == val.c_str() + val.size();
            };
            bool valid = node.is_seq() ? node.num_children() > 0 : is_number(node);
            if (node.is_seq()) {
                for (const auto child : node.children()) valid = valid && is_number(child);
            }
            return valid || fail(std::string(key) + " is not a number or a list of numbers");
        }

        bool fail(const std::string &what) const {
            fprintf(stderr, "%s: %s\n", list_, what.c_str());
            return false;
        }

    private:
        const char        *list_;
        ryml::ConstNodeRef item_;
    };

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML

#endif  // SFEM_CONDITION_ITEM_HPP
