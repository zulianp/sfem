#include "sfem_base.hpp"

#include <mpi.h>

void sfem_abort(){ 
	// The whole job, where MPI runs: a rank leaving alone strands its peers in their collectives.
	int initialized = 0, finalized = 0;
	MPI_Initialized(&initialized);
	MPI_Finalized(&finalized);
	if (initialized && !finalized) MPI_Abort(MPI_COMM_WORLD, SFEM_FAILURE);
	exit(SFEM_FAILURE);
}
