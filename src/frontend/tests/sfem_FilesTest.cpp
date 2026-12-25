// What is written to files and read from them: the settings of YAMLNoIndent, the numbers of
// Output::write_time_step, the header of a checkpoint.

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_Checkpoint.hpp"
#include "sfem_Input.hpp"
#include "sfem_test.hpp"

namespace {
    namespace fs = std::filesystem;

    fs::path directory(const std::string &name) {
        const fs::path d = fs::temp_directory_path() / ("sfem_FilesTest_" + std::to_string(getpid())) / name;
        fs::create_directories(d);
        return d;
    }

    // `read` ends its process.
    template <class F>
    bool refused(const F &read) {
        fflush(stdout);
        const pid_t pid = fork();
        if (!pid) {
            alarm(10);
            if (!freopen("/dev/null", "w", stderr) || !freopen("/dev/null", "w", stdout)) _exit(0);
            read();
            _exit(0);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        return !(WIFEXITED(status) && WEXITSTATUS(status) == 0) && !(WIFSIGNALED(status) && WTERMSIG(status) == SIGALRM);
    }
}  // namespace

int test_settings() {
    sfem::YAMLNoIndent in;
    SFEM_TEST_ASSERT(in.parse("---\n"
                              "# settings\n"
                              "count: 3   # three\n"
                              "flag: true  # on\n"
                              "one: 1\n"
                              "off: False\n"
                              "path: /data/run:7/mesh\n"
                              "hash: a#b\n"
                              "quoted: \"x # y\"  # z\n"
                              "tol: 1e-3\n"
                              "count: 4\n"
                              "list:\n"
                              "- x: 1\n"
                              "- y: 2\n"
                              "after: 7\n"
                              "last:\n"
                              "- z: 3\n") == SFEM_SUCCESS);
    int         count = 0, after = 0, missing = 5;
    bool        flag = false, one = false, off = true;
    std::string path, hash, quoted;
    double      tol = 0;
    in.get("count", count);
    in.get("after", after);
    in.get("missing", missing);
    in.get("flag", flag);
    in.get("one", one);
    in.get("off", off);
    in.get("path", path);
    in.get("hash", hash);
    in.get("quoted", quoted);
    in.get("tol", tol);
    SFEM_TEST_ASSERT(count == 4 && after == 7 && missing == 5);
    SFEM_TEST_ASSERT(flag && one && !off);
    SFEM_TEST_ASSERT(path == "/data/run:7/mesh" && hash == "a#b" && quoted == "x # y");
    SFEM_TEST_ASSERT(tol == 1e-3);
    SFEM_TEST_ASSERT(in.key_exists("list") && in.key_exists("last") && !in.key_exists("- x") && !in.key_exists("x"));

    const auto value = [](const char *text, auto v) {
        return refused([&] {
            sfem::YAMLNoIndent y;
            y.parse(text);
            y.get("v", v);
        });
    };
    SFEM_TEST_ASSERT(!value("v: true", false) && !value("v: 12", 0) && !value("v: 1.5", 0.));
    SFEM_TEST_ASSERT(value("v: yes", false) && value("v: ture", false) && value("v:", false));
    SFEM_TEST_ASSERT(value("v: 1e3", 0) && value("v: 12x", 0) && value("v: 99999999999", 0));
    SFEM_TEST_ASSERT(value("v: 1,5", 0.) && value("v:", 0.));
    SFEM_TEST_ASSERT(value("v: 1\n- x: 1", 0) && value("v", 0));
    return SFEM_TEST_SUCCESS;
}

// disp and velocity of one time have one number, in every component.
int test_time_step_numbers() {
    const auto d = directory("steps");
    auto       space =
            sfem::FunctionSpace::create(sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 1, 1, 1, 0, 0, 0, 1, 1, 1), 3);
    auto out = sfem::Function::create(space)->output();
    out->set_output_dir(smesh::Path(d.string()));
    out->enable_AoS_to_SoA(true);
    auto x = sfem::create_host_buffer<real_t>(space->n_dofs());
    for (const real_t t : {0., 0.5}) {
        SFEM_TEST_ASSERT(out->write_time_step("disp", t, x->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(out->write_time_step("velocity", t, x->data()) == SFEM_SUCCESS);
    }
    // A field again at the same time has the next number, and does not overwrite.
    SFEM_TEST_ASSERT(out->write_time_step("disp", 0.5, x->data()) == SFEM_SUCCESS);

    std::vector<std::string> names, expected;
    for (const auto &e : fs::directory_iterator(d)) names.push_back(e.path().stem().string());
    for (const char *c : {"0", "1", "2"}) {
        for (const char *step : {"000000000", "000000001"}) {
            expected.push_back(std::string("disp.") + c + "." + step);
            expected.push_back(std::string("velocity.") + c + "." + step);
        }
        expected.push_back(std::string("disp.") + c + ".000000002");
    }
    std::sort(names.begin(), names.end());
    std::sort(expected.begin(), expected.end());
    SFEM_TEST_ASSERT(names == expected);
    return SFEM_TEST_SUCCESS;
}

// Every single bit of the header: a file with one changed is refused, or reads as it was written.
int test_checkpoint_header() {
    const auto d    = directory("checkpoint");
    auto       comm = sfem::Communicator::self();
    auto       a    = sfem::create_host_buffer<double>(37);
    for (size_t i = 0; i < a->size(); ++i) a->data()[i] = std::sin(double(i));

    sfem::CheckpointOptions o;
    o.path  = smesh::Path(d.string());
    o.async = false;
    auto c  = sfem::Checkpoint::create(comm, o, 7, 0.1);
    SFEM_TEST_ASSERT(c && c->put("a", a) == SFEM_SUCCESS && c->write() == SFEM_SUCCESS && c->finish() == SFEM_SUCCESS);
    const std::string file = sfem::Checkpoint::open(comm, o.path)->file().to_string();
    std::ifstream     is(file, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(is)), {});
    const std::string changed = (d / "changed.ckpt").string();

    const auto open = [&](const std::string &content) {
        std::ofstream(changed, std::ios::binary) << content;
        return sfem::Checkpoint::open(comm, smesh::Path(changed));
    };
    const auto same = [](const auto &r) { return r->step() == 7 && r->t() == real_t(0.1); };

    constexpr size_t header = 64, hash = 48;
    SFEM_TEST_ASSERT(bytes.size() > header);
    int n_refused = 0;
    for (size_t bit = 0; bit < 8 * header; ++bit) {
        std::string s = bytes;
        s[bit / 8]    = char(s[bit / 8] ^ (1 << (bit % 8)));
        auto r        = open(s);
        if (r) SFEM_TEST_ASSERT(same(r));
        n_refused += !r;
    }
    printf("  %d of %zu changed bits refused\n", n_refused, 8 * header);
    SFEM_TEST_ASSERT(n_refused == int(8 * header));

    // A file from before the hash.
    std::string old = bytes;
    std::fill_n(old.begin() + hash, 8, char(0));
    auto r = open(old);
    SFEM_TEST_ASSERT(r && same(r));
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_settings);
    SFEM_RUN_TEST(test_time_step_numbers);
    SFEM_RUN_TEST(test_checkpoint_header);
    fs::remove_all(fs::temp_directory_path() / ("sfem_FilesTest_" + std::to_string(getpid())));
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
