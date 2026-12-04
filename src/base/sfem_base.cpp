#include "sfem_base.hpp"

#include <mpi.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>

void sfem_abort(){
	// Every open output stream first (the message, a history's CSV): neither MPI_Abort nor _Exit
	// flushes them.
	fflush(nullptr);
	// The whole job, where MPI runs: a rank leaving alone strands its peers in their collectives.
	// MPI_Initialized and MPI_Finalized may be called from any thread; nothing else is asked here
	// (an error may be raised off the main thread under MPI_THREAD_FUNNELED).
	int initialized = 0, finalized = 0;
	MPI_Initialized(&initialized);
	MPI_Finalized(&finalized);
	if (initialized && !finalized) MPI_Abort(MPI_COMM_WORLD, SFEM_FAILURE);
	// Without MPI: a debug build stops where a debugger catches it. Not exit(): it may be called
	// from exit's own destructors (an error while a static is freed), and it would run them while
	// other threads still work.
	assert(0);
	_Exit(SFEM_FAILURE);
}
