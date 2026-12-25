#ifndef SFEM_CASE_FILE_HPP
#define SFEM_CASE_FILE_HPP

#include <cstddef>
#include <list>
#include <memory>
#include <string>
#include <vector>

#include "sfem_base.hpp"

#ifdef SFEM_ENABLE_RYAML
#include <ryml.hpp>
#include <ryml_std.hpp>

namespace smesh {
    class Communicator;
}

namespace sfem {

    /// Every key a kind of case may hold, as dotted paths; "[]" stands for the items of a list, and
    /// a trailing ".*" hands the whole subtree to the reader that owns it.
    struct CaseSchema {
        const char        *name;  ///< what the messages call the case
        const char *const *keys;
        size_t             n_keys;
    };

    /// A problem as one YAML document with its overrides applied ("solver.newton.max_it=50",
    /// "mesh.box.n=[4,4,4]") and its keys checked against a schema: a misspelt one is an error.
    /// Relative paths are read against the file's directory. The kinds of case: ElasticityCase,
    /// PoissonCase.
    class CaseFile {
    public:
        virtual ~CaseFile() = default;

        ryml::ConstNodeRef root() const;
        const std::string &base_dir() const;

        /// The case as resolved: the file with its overrides applied.
        std::string emit() const;

        /// `path` relative to the case's directory, or as given when absolute.
        std::string resolve(const std::string &path) const;

        /// A list of conditions, given in the case or as {file: path} to a YAML document whose `key`
        /// holds it; not readable, with the reason on stderr, where that document has none. The
        /// document is kept with the case: the conditions are read from its nodes.
        ryml::ConstNodeRef conditions(const ryml::ConstNodeRef &node, const char *const key) const;

    protected:
        CaseFile() = default;

        /// Over the ranks of `comm` (null: this process alone) the file is read on rank 0 and its
        /// contents sent to every rank: all fail together. The reason of a failure is on stderr.
        int read(const std::shared_ptr<smesh::Communicator> &comm,
                 const std::string                          &path,
                 const std::vector<std::string>             &overrides,
                 const CaseSchema                           &schema);

        /// The same for a document in memory, its relative paths read against `base_dir`.
        int parse(const std::string              &yaml,
                  const std::string              &base_dir,
                  const std::vector<std::string> &overrides,
                  const CaseSchema               &schema);

    private:
        const char                   *name_{""};
        ryml::Tree                    tree_;
        std::list<ryml::Tree>         overrides_;
        mutable std::list<ryml::Tree> documents_;
        std::string                   base_dir_;
    };

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
#endif  // SFEM_CASE_FILE_HPP
