#include "sfem_base.hpp"

#include <mpi.h>

#include <cstdio>
#include <cstdlib>

void sfem_abort(){ 
	// The whole job, where MPI runs: a rank leaving alone strands its peers in their collectives.
	int initialized = 0, finalized = 0;
	MPI_Initialized(&initialized);
	MPI_Finalized(&finalized);
	if (initialized && !finalized) MPI_Abort(MPI_COMM_WORLD, SFEM_FAILURE);
	// Not exit(): it may be called from exit's own destructors (an error while a static is freed),
	// and it would run them while other threads still work. The streams are flushed, nothing else.
	fflush(stdout);
	fflush(stderr);
	_Exit(SFEM_FAILURE);
}
