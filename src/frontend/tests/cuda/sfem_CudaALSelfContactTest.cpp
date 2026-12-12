// The augmented-Lagrangian self-contact on the GPU (contact.backend: al_self, execution_space: device):
// the playground's twisting sheets fold onto themselves without crossing, as on the host with the same
// linear solve (CG on the BSR tangent and the pairs' operator, block Jacobi), and the device's run is
// close to the host's: the same steps, pairs and active pairs within a few, no crossing, no inverted
// element. The HEX8 sheet is the host test's (twisted to 3.2 on each side).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_ElasticityCase.hpp"
#include "sfem_Playground.hpp"
#include "../sfem_playground_test_history.hpp"
#include "sfem_test.hpp"

namespace {

    const char *const TWIST = R"(
material: {type: GeneratedNeoHookeanKelvinVoigt, mu: 38461.53846153846, lmbda: 57692.30769230769, eta_s: 1, eta_b: 1.6666666666666667}
constraints:
  - {type: rotation, sideset: pos, axis: y, center: [0, 0, 0], angle: -2.2, hold_axial: true, profile: {type: linear_ramp, start_time: 0, end_time: 0.6}}
  - {type: rotation, sideset: neg, axis: y, center: [0, 0, 0], angle: 2.2, hold_axial: true, profile: {type: linear_ramp, start_time: 0, end_time: 0.6}}
regime: dynamic
dynamics: {scheme: bdf2, max_order: 1, density: 20}
time: {dt: 0.02, t_end: 0.72, grow_after: 8, max_cutbacks: 4, predictor: constraint_blend}
contact:
  backend: al_self
  al_self: {delta: 4e-3, tol: 1e-3, linear: {type: cg}}
output:
  probes: [{type: contact}, {type: memory}]
)";

    std::string temp_dir(const char *name) {
        const auto dir = (std::filesystem::temp_directory_path() /
                          (std::string(name) + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                                 .string();
        std::filesystem::create_directories(dir);
        return dir;
    }

    std::string write_sheet(const std::string &dir, const bool hex) {
        auto m = hex ? smesh::Mesh::create_hex8_cube(sfem::Communicator::self(), 1, 10, 10, -0.008, -0.5, -0.5, 0.008, 0.5, 0.5)
                     : smesh::Mesh::create_tet4_cube(sfem::Communicator::self(), 1, 10, 10, -0.008, -0.5, -0.5, 0.008, 0.5, 0.5);
        const std::string path = dir + (hex ? "/hex_sheet" : "/sheet");
        if (!m || m->write(smesh::Path(path)) != SFEM_SUCCESS) return "";
        return path;
    }

    std::unique_ptr<sfem::Playground> assemble_twist(const std::string &mesh, std::vector<std::string> overrides) {
        overrides.insert(overrides.begin(),
                         "mesh={path: " + mesh +
                                 ", sidesets: [{name: neg, plane: {axis: y, at: min}}, {name: pos, plane: {axis: y, at: max}}]}");
        auto config = sfem::ElasticityCase::parse(TWIST, "", overrides);
        if (!config) return nullptr;
        return sfem::Playground::create(sfem::Communicator::world(), *config);
    }

    struct Fold {
        int    steps{0};
        double max_pairs{0}, max_active{0}, crossings{0}, inverted{0}, dmin{1}, newton{0}, device_used{0};
    };

    /// The sheet's run on `space`: its history's totals
    int fold(const bool hex, const char *const space, const std::vector<std::string> &extra, Fold *const out) {
        const auto dir  = temp_dir("sfem_cuda_al_self_");
        const auto mesh = write_sheet(dir, hex);
        if (mesh.empty()) return SFEM_FAILURE;
        const std::string        csv = dir + "/history.csv";
        std::vector<std::string> o   = {"output.history_csv=" + csv, std::string("execution_space=") + space};
        o.insert(o.end(), extra.begin(), extra.end());
        auto pg = assemble_twist(mesh, o);
        if (!pg || pg->run() != SFEM_SUCCESS) return SFEM_FAILURE;

        for (auto &row : sfem::test::read_history(csv)) {
            if (row["step"] < 1) continue;
            if (row["status"] < 0) return SFEM_FAILURE;
            out->steps++;
            out->max_pairs  = std::max(out->max_pairs, row["al_pairs"]);
            out->max_active = std::max(out->max_active, row["al_active"]);
            out->crossings += row["al_crossings"];
            out->inverted += row["al_inverted"];
            out->newton += row["newton"];
            if (row["al_pairs"] > 0) out->dmin = std::min(out->dmin, row["al_min_distance"]);
            out->device_used = std::max(out->device_used, row["device_used_peak"]);
        }
        std::filesystem::remove_all(dir);
        printf("  %s %s: %d steps, up to %g pairs (%g active), smallest distance %g, %g Newton iterations\n", hex ? "HEX8" : "TET4", space, out->steps,
               out->max_pairs, out->max_active, out->dmin, out->newton);
        return SFEM_SUCCESS;
    }

}  // namespace

int test_device_sheet_folds_as_the_host() {
    Fold host, device;
    SFEM_TEST_ASSERT(fold(false, "host", {}, &host) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(fold(false, "device", {}, &device) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(device.steps >= 36 && device.max_active > 0);
    SFEM_TEST_ASSERT(device.crossings == 0 && device.inverted == 0 && device.dmin > 0);
    SFEM_TEST_ASSERT(device.steps == host.steps);
    SFEM_TEST_ASSERT(std::abs(device.max_pairs - host.max_pairs) <= 0.2 * host.max_pairs + 2);
    SFEM_TEST_ASSERT(std::abs(device.max_active - host.max_active) <= 0.2 * host.max_active + 2);
    return SFEM_TEST_SUCCESS;
}

int test_device_qbsr16_sheet_folds() {
    // The tangent in sfem's quantized BSR (f16) on the device: the fold as in f64, within the store's rounding
    Fold host, device;
    SFEM_TEST_ASSERT(fold(false, "host", {"contact.al_self.linear={type: cg, storage: qbsr16}"}, &host) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(fold(false, "device", {"contact.al_self.linear={type: cg, storage: qbsr16}"}, &device) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(device.steps >= 36 && device.max_active > 0);
    SFEM_TEST_ASSERT(device.crossings == 0 && device.inverted == 0 && device.dmin > 0);
    SFEM_TEST_ASSERT(std::abs(device.max_pairs - host.max_pairs) <= 0.2 * host.max_pairs + 2);
    return SFEM_TEST_SUCCESS;
}

int test_device_hex8_sheet_folds() {
    Fold device;
    const std::string twist =
            "constraints=["
            "{type: rotation, sideset: pos, axis: y, center: [0, 0, 0], angle: -3.2, hold_axial: true, profile: {type: linear_ramp, start_time: 0, end_time: 0.6}}, "
            "{type: rotation, sideset: neg, axis: y, center: [0, 0, 0], angle: 3.2, hold_axial: true, profile: {type: linear_ramp, start_time: 0, end_time: 0.6}}]";
    SFEM_TEST_ASSERT(fold(true, "device", {twist}, &device) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(device.steps >= 36 && device.max_active > 0);
    SFEM_TEST_ASSERT(device.crossings == 0 && device.inverted == 0 && device.dmin > 0);
    return SFEM_TEST_SUCCESS;
}

int test_device_refuses_what_it_does_not_support() {
    const auto dir  = temp_dir("sfem_cuda_al_self_refuse_");
    const auto mesh = write_sheet(dir, false);
    SFEM_TEST_ASSERT(!mesh.empty());
    SFEM_TEST_ASSERT(assemble_twist(mesh, {"execution_space=device", "contact.al_self.linear={type: cholmod}"}) == nullptr);
    SFEM_TEST_ASSERT(assemble_twist(mesh, {"execution_space=device", "contact.al_self.lookahead={mode: relative, factor: 2}"}) == nullptr);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_device_refuses_what_it_does_not_support);
    SFEM_RUN_TEST(test_device_sheet_folds_as_the_host);
    SFEM_RUN_TEST(test_device_qbsr16_sheet_folds);
    SFEM_RUN_TEST(test_device_hex8_sheet_folds);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
