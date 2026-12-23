// Train the learned optimizer on Playground cases.
//
//   ml_train train.yaml --out dir [--device auto|cuda|mps|cpu] [--steps n] [--resume dir]
//            [--set key=value]...
//
// --device is where the network trains; --set overrides a key of every case, as playground's:
// `--set execution_space=device` puts SFEM on the GPU as well. Writes dir/weights.pt (what ml_run
// and ml_compare read), dir/optimizer.pt and dir/train.csv.

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#include "ml_Trainer.hpp"

#include "sfem_API.hpp"

int main(int argc, char *argv[]) {
    auto ctx = sfem::initialize(argc, argv);

    std::string              config, out, device_name = "auto", resume;
    std::vector<std::string> overrides;
    int                      steps = 0;
    for (int i = 1; i < argc; ++i) {
        const bool has_value = i + 1 < argc;
        if (!strcmp(argv[i], "--out") && has_value) {
            out = argv[++i];
        } else if (!strcmp(argv[i], "--device") && has_value) {
            device_name = argv[++i];
        } else if (!strcmp(argv[i], "--steps") && has_value) {
            steps = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--resume") && has_value) {
            resume = argv[++i];
        } else if (!strcmp(argv[i], "--set") && has_value) {
            overrides.push_back(argv[++i]);
        } else if (config.empty() && argv[i][0] != '-') {
            config = argv[i];
        } else {
            config.clear();
            break;
        }
    }
    if (config.empty() || out.empty()) {
        fprintf(stderr, "usage: %s train.yaml --out dir [--device name] [--steps n] [--resume dir] [--set key=value]...\n", argv[0]);
        return SFEM_FAILURE;
    }

    try {
        auto options = sfem::ml::TrainOptions::read(config);
        options.case_overrides.insert(options.case_overrides.end(), overrides.begin(), overrides.end());
        if (steps > 0) options.steps = steps;

        const auto device = sfem::ml::device_from_name(device_name);
        torch::manual_seed(options.seed);
        auto network = resume.empty() ? sfem::ml::Network() : sfem::ml::load_weights(resume + "/weights.pt");
        network->to(device);

        // A resumed run goes on from the step and the optimizer's state; its pool starts afresh.
        int first = 1;
        if (!resume.empty()) {
            FILE *f = fopen((resume + "/step.txt").c_str(), "r");
            if (!f || fscanf(f, "%d", &first) != 1) throw std::runtime_error("cannot read " + resume + "/step.txt");
            fclose(f);
            first++;
        }

        sfem::ml::Trainer trainer(options, network, device);
        if (!resume.empty()) trainer.optimizer().load(resume + "/optimizer.pt");

        std::filesystem::create_directories(out);
        FILE *csv = fopen((out + "/train.csv").c_str(), first > 1 ? "a" : "w");
        if (!csv) throw std::runtime_error("cannot write " + out + "/train.csv");
        if (first == 1) fprintf(csv, "step,reduction,time_steps,resets,learning_rate,seconds\n");
        printf("ml_train: %lld parameters on %s, %zu cases, steps %d to %d\n",
               (long long)network->n_parameters(),
               device.str().c_str(),
               options.cases.size(),
               first,
               options.steps);

        const auto start = std::chrono::steady_clock::now();
        for (int step = first; step <= options.steps; ++step) {
            trainer.step(step);
            const bool last = step == options.steps;
            if (last || step % options.log_every == 0) {
                const auto   r       = trainer.take_report();
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                const double rate    = trainer.learning_rate(step);
                printf("step %7d  log10|g|/|g0| %7.3f over %4d time steps  resets %3d  lr %.2e  %8.1f s\n",
                       step, r.reduction, r.finished, r.resets, rate, seconds);
                fflush(stdout);
                fprintf(csv, "%d,%g,%d,%d,%g,%g\n", step, r.reduction, r.finished, r.resets, rate, seconds);
                fflush(csv);
            }
            if (last || step % options.save_every == 0) {
                sfem::ml::save_weights(network, out + "/weights.pt");
                trainer.optimizer().save(out + "/optimizer.pt");
                if (FILE *f = fopen((out + "/step.txt").c_str(), "w")) {
                    fprintf(f, "%d\n", step);
                    fclose(f);
                }
            }
        }
        fclose(csv);
    } catch (const std::exception &e) {
        fprintf(stderr, "ml_train: %s\n", e.what());
        return SFEM_FAILURE;
    }
    return SFEM_SUCCESS;
}
