// ALSelfContact::read_checkpoint of a version 3 ckpt.bin, as al_twist wrote it before sfem_Checkpoint:
// the run goes on with the state it saved, the BDF2 scheme's included.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "sfem_ALSelfContact.hpp"
#include "sfem_API.hpp"
#include "sfem_BDF2Scheme.hpp"
#include "sfem_Checkpoint.hpp"
#include "sfem_test.hpp"

using namespace sfem;

namespace {

    std::string temp_dir(const char *name) {
        const auto dir = (std::filesystem::temp_directory_path() /
                          (std::string(name) + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                                 .string();
        std::filesystem::create_directories(dir);
        return dir;
    }

    template <typename T>
    void put(FILE *f, const T &value) {
        fwrite(&value, sizeof(T), 1, f);
    }

    void put_array(FILE *f, const real_t *const a, const size_t n) { fwrite(a, sizeof(real_t), n, f); }

    // BDF2Scheme's stream writer before sfem_Checkpoint: named numbers, then four length-prefixed buffers
    void put_number(FILE *f, const std::string &name, const double value) {
        put<uint64_t>(f, name.size());
        fwrite(name.data(), 1, name.size(), f);
        put(f, value);
    }

    bool same_bytes(const void *a, const void *b, const size_t bytes) { return memcmp(a, b, bytes) == 0; }

}  // namespace

int test_reads_version_3() {
    auto mesh = Mesh::create_cube(Communicator::self(), smesh::TET4, 2, 2, 2, 0, 0, 0, 1, 1, 1);
    auto body = ALBody::create(mesh, 1000, 0.3, 0, 0, 1, 0);
    auto fixed = create_host_buffer<idx_t>(1);
    fixed->data()[0] = 0;
    auto solver = ALSelfContact::create(body, fixed, ALSelfContactParameters());
    SFEM_TEST_ASSERT(solver != nullptr);

    auto scheme = std::make_shared<BDF2Scheme>(FunctionSpace::create(mesh, 3));
    scheme->set_max_order(2);
    scheme->initialize();
    scheme->set_carried_state(body->reference_positions()->data(), nullptr, nullptr);
    solver->set_time_scheme(scheme);

    const int n = (int)(3 * body->n_nodes());
    std::vector<real_t> x(n), v(n), u_n(n), u_nm1(n), v_n(n), v_nm1(n);
    for (int i = 0; i < n; ++i) {
        x[i]     = real_t(0.5) + i;
        v[i]     = real_t(0.25) * i;
        u_n[i]   = real_t(1) + i;
        u_nm1[i] = real_t(2) + i;
        v_n[i]   = real_t(3) + i;
        v_nm1[i] = real_t(4) + i;
    }
    const int     step = 7, K = 1, kind = ALPairs::VERTEX_FACE;
    const real_t  t = 0.35, lambda = 0.5, lambda_t[3] = {0.1, 0.2, 0.3}, gamma = 0.75;
    const idx_t   first = 1, second = 2;
    const double  dt_n = 0.05;

    const std::string dir  = temp_dir("sfem_al_ckpt_v3_");
    const std::string file = dir + "/ckpt.bin";
    {
        FILE *f = fopen(file.c_str(), "wb");
        SFEM_TEST_ASSERT(f != nullptr);
        put(f, 3);
        put(f, step);
        put(f, t);
        put(f, n);
        put_array(f, x.data(), n);
        put_array(f, v.data(), n);
        put(f, K);
        put(f, kind);
        put(f, first);
        put(f, second);
        put(f, lambda);
        for (int d = 0; d < 3; ++d) put(f, lambda_t[d]);
        put(f, gamma);
        put(f, 1);
        put<uint64_t>(f, 3);
        put_number(f, "dt_n", dt_n);
        put_number(f, "started", 1);
        put_number(f, "real_bytes", (double)sizeof(real_t));
        for (auto *b : {&u_n, &u_nm1, &v_n, &v_nm1}) {
            put<uint64_t>(f, n * sizeof(real_t));
            put_array(f, b->data(), n);
        }
        fclose(f);
    }

    int                 step_read = 0, level = 3, streak = 2;
    real_t              t_read    = 0;
    std::vector<real_t> x_read(n), v_read(n);
    SFEM_TEST_ASSERT(solver->read_checkpoint(file.c_str(), &step_read, &t_read, x_read.data(), v_read.data(), &level, &streak) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(step_read == step && t_read == t);
    SFEM_TEST_ASSERT(level == 3 && streak == 2);  // such a file has no substepping
    SFEM_TEST_ASSERT(same_bytes(x.data(), x_read.data(), n * sizeof(real_t)) && same_bytes(v.data(), v_read.data(), n * sizeof(real_t)));
    auto P = solver->pairs();
    SFEM_TEST_ASSERT(P->size == 1 && P->kind->data()[0] == kind && P->first->data()[0] == first && P->second->data()[0] == second);
    SFEM_TEST_ASSERT(P->lambda->data()[0] == lambda && P->gamma->data()[0] == gamma && P->lambda_t->data()[2][0] == lambda_t[2]);
    SFEM_TEST_ASSERT(!std::filesystem::exists(file + ".bdf2"));

    // The scheme's state, as a checkpoint of the restored solver holds it
    const std::string out = dir + "/checkpoint";
    SFEM_TEST_ASSERT(solver->write_checkpoint(out.c_str(), step, t, x.data(), v.data(), 2, 5) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(solver->read_checkpoint(out.c_str(), &step_read, &t_read, x_read.data(), v_read.data(), &level, &streak) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(level == 2 && streak == 5);
    auto c = Checkpoint::open(Communicator::self(), smesh::Path(out));
    SFEM_TEST_ASSERT(c != nullptr);
    std::map<std::string, double> numbers;
    SFEM_TEST_ASSERT(c->get_numbers("bdf2", numbers) == SFEM_SUCCESS && real_t(numbers["dt_n"]) == real_t(dt_n) && numbers["started"] == 1);
    const char *const          names[4]  = {"bdf2.u_n", "bdf2.u_nm1", "bdf2.v_n", "bdf2.v_nm1"};
    const std::vector<real_t> *saved[4]  = {&u_n, &u_nm1, &v_n, &v_nm1};
    std::vector<real_t>        section(n);
    for (int i = 0; i < 4; ++i) {
        SFEM_TEST_ASSERT(c->get_bytes(names[i], section.data(), n * sizeof(real_t), MEMORY_SPACE_HOST) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(same_bytes(section.data(), saved[i]->data(), n * sizeof(real_t)));
    }

    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_reads_version_3);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
