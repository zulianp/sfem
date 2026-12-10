#ifndef SFEM_STATE_FILES_HPP
#define SFEM_STATE_FILES_HPP

#include <iosfwd>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"
#include "smesh_path.hpp"

namespace sfem {

    // The files of a run's saved state (Playground::write_state, a restart): what an object carries
    // from one step to the next, so that a new run can take the next step as this one would.

    /// `bytes` bytes at `data`, in host or device memory, into the file `path` as they are.
    int write_state_bytes(const smesh::Path &path, const void *const data, const size_t bytes, const MemorySpace space);

    /// The file `path` into `bytes` bytes at `data` (host or device memory); fails unless the file
    /// holds exactly that many bytes.
    int read_state_bytes(const smesh::Path &path, void *const data, const size_t bytes, const MemorySpace space);

    template <typename T>
    int write_state_buffer(const smesh::Path &path, const SharedBuffer<T> &b) {
        return write_state_bytes(path, b->data(), b->size() * sizeof(T), b->mem_space());
    }

    /// Into the buffer as it is: its size is the file's, its pointer stays.
    template <typename T>
    int read_state_buffer(const smesh::Path &path, const SharedBuffer<T> &b) {
        return read_state_bytes(path, b->data(), b->size() * sizeof(T), b->mem_space());
    }

    /// Named numbers, one "name value" per line, the values exact (hexadecimal floating point).
    int write_state_numbers(const smesh::Path &path, const std::vector<std::pair<std::string, double>> &numbers);

    /// The numbers of a file write_state_numbers wrote; fails if the file cannot be read.
    int read_state_numbers(const smesh::Path &path, std::map<std::string, double> &numbers);

    // The same state inside a stream of the caller's (a checkpoint that is one file): each piece
    // carries its length, so a reader checks it as the files above check their sizes.

    /// `bytes` bytes at `data` (host or device memory), after their count.
    int write_state_bytes(std::ostream &out, const void *const data, const size_t bytes, const MemorySpace space);

    /// Bytes write_state_bytes wrote into `bytes` bytes at `data`; fails unless it wrote exactly that many.
    int read_state_bytes(std::istream &in, void *const data, const size_t bytes, const MemorySpace space);

    template <typename T>
    int write_state_buffer(std::ostream &out, const SharedBuffer<T> &b) {
        return write_state_bytes(out, b->data(), b->size() * sizeof(T), b->mem_space());
    }

    template <typename T>
    int read_state_buffer(std::istream &in, const SharedBuffer<T> &b) {
        return read_state_bytes(in, b->data(), b->size() * sizeof(T), b->mem_space());
    }

    /// Named numbers, exact (the doubles' bytes), after their count.
    int write_state_numbers(std::ostream &out, const std::vector<std::pair<std::string, double>> &numbers);
    int read_state_numbers(std::istream &in, std::map<std::string, double> &numbers);

    /// numbers[name], or fails (with a message naming the file's key) when it is missing.
    int state_number(const std::map<std::string, double> &numbers, const char *const name, double *const value);

}  // namespace sfem

#endif  // SFEM_STATE_FILES_HPP
