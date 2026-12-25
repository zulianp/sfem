// An error raised by several threads at once ends the process: MPI_Abort called concurrently may never return (Open MPI
// spins in the message it prints), and a job that has failed keeps its nodes until the time limit.
#include "sfem_test.hpp"

#include <csignal>
#include <cstdio>
#include <cstdlib>

#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char *argv[]) {
    const int          n_repeats = argc > 1 ? std::atoi(argv[1]) : 10;
    const unsigned     limit     = argc > 2 ? std::atoi(argv[2]) : 20;  // seconds; an abort takes a fraction of one
    setenv("OMP_NUM_THREADS", "4", 1);
    // The library is initialised in the children only: threads and MPI do not survive a fork.
    for (int i = 0; i < n_repeats; ++i) {
        std::fflush(nullptr);
        const pid_t pid = fork();
        if (pid < 0) return EXIT_FAILURE;
        if (!pid) {
            if (!std::freopen("/dev/null", "w", stderr) || !std::freopen("/dev/null", "w", stdout)) _exit(EXIT_SUCCESS);
            auto context = sfem::initialize(argc, argv);
            alarm(limit);
#pragma omp parallel
            {
#pragma omp barrier
                sfem_abort();
            }
            _exit(EXIT_SUCCESS);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        if (WIFSIGNALED(status) && WTERMSIG(status) == SIGALRM) {
            std::printf("abort %d of %d did not end the process within %u s\n", i + 1, n_repeats, limit);
            return EXIT_FAILURE;
        }
        if (WIFEXITED(status) && WEXITSTATUS(status) == EXIT_SUCCESS) {
            std::printf("abort %d of %d returned\n", i + 1, n_repeats);
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}
