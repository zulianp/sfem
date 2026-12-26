#include "sfem_base.hpp"

#ifdef SFEM_ENABLE_MPI
#include <mpi.h>
#endif

#include <cassert>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

void sfem_abort(){
	// One thread ends the job. A second MPI_Abort at the same time may never return (Open MPI spins
	// while it prints its message); an error raised again on the way out of this one leaves at once.
	static std::atomic_flag  aborting = ATOMIC_FLAG_INIT;
	static thread_local bool aborting_here = false;
	if (aborting_here) _Exit(SFEM_FAILURE);
	aborting_here = true;
	while (aborting.test_and_set()) std::this_thread::sleep_for(std::chrono::seconds(1));
	// Every open output stream first (the message, a history's CSV): neither MPI_Abort nor _Exit
	// flushes them.
	fflush(nullptr);
	// The whole job, where MPI runs: a rank leaving alone strands its peers in their collectives.
	// MPI_Initialized and MPI_Finalized may be called from any thread. MPI_Abort may then be called
	// from a thread other than the main one under MPI_THREAD_FUNNELED (an error raised in a parallel
	// region): the accepted exception, as smesh's set-up thread makes, since the job ends anyway.
#ifdef SFEM_ENABLE_MPI
	int initialized = 0, finalized = 0;
	MPI_Initialized(&initialized);
	MPI_Finalized(&finalized);
	if (initialized && !finalized) MPI_Abort(MPI_COMM_WORLD, SFEM_FAILURE);
#endif
	// Without MPI: a debug build stops where a debugger catches it. Not exit(): it may be called
	// from exit's own destructors (an error while a static is freed), and it would run them while
	// other threads still work.
	assert(0);
	_Exit(SFEM_FAILURE);
}
