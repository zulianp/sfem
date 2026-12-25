#include "sfem_Input.hpp"

#include "sfem_base.hpp"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <type_traits>
#include <vector>

#include <mpi.h>

static const char *ws = " \t\n\r\f\v";

// trim from end of string (right)
inline static std::string &rtrim(std::string &s, const char *t = ws) {
    s.erase(s.find_last_not_of(t) + 1);
    return s;
}

// trim from beginning of string (left)
inline static std::string &ltrim(std::string &s, const char *t = ws) {
    s.erase(0, s.find_first_not_of(t));
    return s;
}

// trim from both ends of string (right then left)
inline static std::string &trim(std::string &s, const char *t = ws) { return ltrim(rtrim(s, t), t); }

namespace sfem {
    class YAMLNoIndent::Impl {
    public:
        class Node {
        public:
            virtual ~Node()                      = default;
            virtual void print(std::ostream &os) = 0;
        };

        class StringNode : public Node {
        public:
            std::string value;
            void        print(std::ostream &os) override { os << value; }
        };

        class MapNode : public Node {
        public:
            std::map<std::string, std::string> values;

            void print(std::ostream &os) override {
                for (auto p : values) {
                    os << "- " << p.first << ": " << p.second << "\n";
                }
            }
        };

        // What is no value of the type is refused: the callers keep their default only where a key is missing.
        static int convert(const std::string &str, std::string &value) {
            value = str;
            return SFEM_SUCCESS;
        }

        template <typename V>
        static std::enable_if_t<std::is_integral_v<V>, int> convert(const std::string &str, V &value) {
            char *end         = nullptr;
            errno             = 0;
            const long long v = strtoll(str.c_str(), &end, 10);
            if (str.empty() || *end || errno || v < (long long)std::numeric_limits<V>::min() ||
                v > (long long)std::numeric_limits<V>::max()) {
                return SFEM_FAILURE;
            }
            value = V(v);
            return SFEM_SUCCESS;
        }

        template <typename V>
        static std::enable_if_t<std::is_floating_point_v<V>, int> convert(const std::string &str, V &value) {
            char        *end = nullptr;
            const double v   = strtod(str.c_str(), &end);
            if (str.empty() || *end) return SFEM_FAILURE;
            value = V(v);
            return SFEM_SUCCESS;
        }

        static int convert(const std::string &str, bool &value) {
            long long v = 0;
            if (str == "true" || str == "True" || str == "TRUE") {
                v = 1;
            } else if (str != "false" && str != "False" && str != "FALSE" && convert(str, v) != SFEM_SUCCESS) {
                return SFEM_FAILURE;
            }
            value = v != 0;
            return SFEM_SUCCESS;
        }

        static void error_not_found(const std::string &str) {
            SFEM_ERROR("[Error] YAMLNoIndent: Unable to find required key \"%s\"!\n", str.c_str());
        }

        static void error_invalid_format(const std::string &str) {
            SFEM_ERROR("[Error] YAMLNoIndent: Unable to convert key \"%s\"!\n", str.c_str());
        }

        template <typename V>
        static int read(const std::string &key, const std::shared_ptr<Node> &entry, V &value) {
            auto node = std::dynamic_pointer_cast<StringNode>(entry);
            if (!node) {
                error_invalid_format(key);
                return SFEM_FAILURE;
            }
            if (convert(node->value, value) != SFEM_SUCCESS) {
                SFEM_ERROR("[Error] YAMLNoIndent: %s: \"%s\" is no %s\n",
                           key.c_str(),
                           node->value.c_str(),
                           std::is_same_v<V, bool> ? "bool (true, false)"
                           : std::is_integral_v<V> ? "integer"
                                                   : "number");
                return SFEM_FAILURE;
            }
            return SFEM_SUCCESS;
        }

        template <typename V>
        int get(const std::string &key, V &value) {
            auto iter = kv.find(key);
            if (iter == kv.end()) return 0;

            return read(key, iter->second, value);
        }

        template <typename V>
        int require(const std::string &key, V &value) {
            auto iter = kv.find(key);
            if (iter == kv.end()) {
                error_not_found(key);
            }

            return read(key, iter->second, value);
        }

        template <typename V>
        int array_require_keys(const std::string &key, V & /*value*/) {
            auto iter = kv.find(key);
            if (iter == kv.end()) {
                error_not_found(key);
            }

            // return convert(iter->second, value);
            return SFEM_SUCCESS;
        }

        template <typename V>
        int array_require_values(const std::string &key, V & /*value*/) {
            auto iter = kv.find(key);
            if (iter == kv.end()) {
                error_not_found(key);
            }

            // return convert(iter->second, value);
            return SFEM_SUCCESS;
        }

        bool key_exists(const std::string &key) const { return kv.find(key) != kv.end(); }

        std::map<std::string, std::shared_ptr<Node>> kv;
        bool                                         debug{false};
    };

    int YAMLNoIndent::array_require_keys(const std::string &key, std::vector<std::string> &ret) {
        return impl_->array_require_keys(key, ret);
    }

    int YAMLNoIndent::array_require_values(const std::string &key, std::vector<std::string> &ret) {
        return impl_->array_require_values(key, ret);
    }

    std::unique_ptr<YAMLNoIndent> YAMLNoIndent::create_from_file(const std::string &path) {
        std::ifstream file(path.c_str());
        if (!file.good()) SFEM_ERROR("Unable to open file %s\n", path.c_str());

        auto ret = std::make_unique<YAMLNoIndent>();
        ret->parse(file);
        file.close();
        return ret;
    }

    int YAMLNoIndent::add_setting_aux(const std::string &key, const std::string &value) {
        auto node   = std::make_shared<Impl::StringNode>();
        node->value = value;

        impl_->kv[key] = node;
        return SFEM_SUCCESS;
    }

    void YAMLNoIndent::print(std::ostream &os) const {
        for (auto kv : impl_->kv) {
            os << kv.first << ": ";
            kv.second->print(os);
            os << "\n";
        }
    }

    YAMLNoIndent::YAMLNoIndent() : impl_(std::make_unique<Impl>()) {}
    YAMLNoIndent::~YAMLNoIndent() = default;

    int YAMLNoIndent::parse(const std::string &input) {
        std::stringstream ss(input);
        return parse(ss);
    }

    // Up to a comment: a # at the start or after a space, outside quotes.
    static std::string without_comment(const std::string &line) {
        char quote = 0;
        for (size_t i = 0; i < line.size(); ++i) {
            const char c = line[i];
            if (quote) {
                if (c == quote) quote = 0;
            } else if ((c == '"' || c == '\'') && (i == 0 || strchr(" \t:", line[i - 1]))) {
                quote = c;
            } else if (c == '#' && (i == 0 || line[i - 1] == ' ' || line[i - 1] == '\t')) {
                return line.substr(0, i);
            }
        }
        return line;
    }

    // The value is what follows the first colon, without its quotes; false without a colon.
    static bool parse_key_and_value(const std::string &line, std::string &key, std::string &value) {
        const size_t colon = line.find(':');
        key                = line.substr(0, colon);
        value              = colon == std::string::npos ? "" : line.substr(colon + 1);
        trim(key);
        trim(value);
        if (value.size() > 1 && (value[0] == '"' || value[0] == '\'') && value.back() == value[0]) {
            value = value.substr(1, value.size() - 2);
        }
        return colon != std::string::npos;
    }

    int YAMLNoIndent::parse(std::istream &input) {
        std::string                    line, key, value, last;
        std::shared_ptr<Impl::MapNode> list;  // of the key `last`

        while (std::getline(input, line, '\n')) {
            line = without_comment(line);
            trim(line);
            if (line.empty() || line == "---" || line == "...") continue;

            if (line[0] == '-') {
                if (!list) {
                    auto it   = impl_->kv.find(last);
                    auto node = it == impl_->kv.end() ? nullptr : std::dynamic_pointer_cast<Impl::StringNode>(it->second);
                    if (!node || !node->value.empty()) {
                        SFEM_ERROR("Malformed YAML file (a list without a key)\nline: %s\n", line.c_str());
                        return SFEM_FAILURE;
                    }
                    list       = std::make_shared<Impl::MapNode>();
                    it->second = list;
                }
                parse_key_and_value(line.substr(1), key, value);
                list->values[key] = value;
                continue;
            }

            if (!parse_key_and_value(line, key, value)) {
                SFEM_ERROR("Malformed YAML file (expected key: value)\nline: %s\n", line.c_str());
                return SFEM_FAILURE;
            }
            if (impl_->debug) printf("%s: %s\n", key.c_str(), value.c_str());
            auto node      = std::make_shared<Impl::StringNode>();
            node->value    = value;
            impl_->kv[key] = node;
            last           = key;
            list           = nullptr;
        }

        return SFEM_SUCCESS;
    }

    bool YAMLNoIndent::key_exists(const std::string &key) const { return impl_->key_exists(key); }

    int YAMLNoIndent::get(const std::string &key, ptrdiff_t &val) { return impl_->get(key, val); }
    int YAMLNoIndent::get(const std::string &key, int &val) { return impl_->get(key, val); }
    int YAMLNoIndent::get(const std::string &key, float &val) { return impl_->get(key, val); }
    int YAMLNoIndent::get(const std::string &key, double &val) { return impl_->get(key, val); }
    int YAMLNoIndent::get(const std::string &key, std::string &val) { return impl_->get(key, val); }
    int YAMLNoIndent::get(const std::string &key, bool &val) { return impl_->get(key, val); }

    int YAMLNoIndent::require(const std::string &key, ptrdiff_t &val) { return impl_->require(key, val); }
    int YAMLNoIndent::require(const std::string &key, int &val) { return impl_->require(key, val); }
    int YAMLNoIndent::require(const std::string &key, float &val) { return impl_->require(key, val); }
    int YAMLNoIndent::require(const std::string &key, double &val) { return impl_->require(key, val); }
    int YAMLNoIndent::require(const std::string &key, std::string &val) { return impl_->require(key, val); }

    int YAMLNoIndent::require(const std::string &key, bool &val) { return impl_->require(key, val); }

}  // namespace sfem
