#include "grid.hpp"

#include "sfem_base.hpp"

#include "utils.h"

#include <stdio.h>

void grid1_synchronize(MPI_Comm comm,
                       ptrdiff_t ln,
                       ptrdiff_t stride,
                       ptrdiff_t lmargin,
                       ptrdiff_t rmargin,
                       MPI_Datatype datatype,
                       char *const data) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    if (size == 1) return;

    int isodd = (rank & 1);
    for (int m = 0; m < 2; ++m) {
        if (m == isodd) {
            if (lmargin) {
                int lneigh = rank - 1;
                lneigh = (lneigh < 0) ? (lneigh + size) : lneigh;

                ptrdiff_t sendoffset = lmargin;
                ptrdiff_t recvoffset = 0;

                int recvtag = m;
                int sendtag = m;

                MPI_CATCH_ERROR(MPI_Sendrecv(
                    // send
                    &data[sendoffset * stride],
                    stride * lmargin,
                    datatype,
                    lneigh,
                    sendtag,
                    // recv
                    &data[recvoffset * stride],
                    stride * lmargin,
                    datatype,
                    lneigh,
                    recvtag,
                    //
                    comm,
                    MPI_STATUS_IGNORE));
            }

        } else {
            if (rmargin) {
                int rneigh = rank + 1;
                rneigh = (rneigh >= size) ? (rneigh - size) : rneigh;

                ptrdiff_t sendoffset = (lmargin + ln - rmargin);
                ptrdiff_t recvoffset = (lmargin + ln);

                int recvtag = m;
                int sendtag = m;
                MPI_CATCH_ERROR(MPI_Sendrecv(
                    // send
                    &data[sendoffset * stride],
                    stride * rmargin,
                    datatype,
                    rneigh,
                    sendtag,
                    // recv
                    &data[recvoffset * stride],
                    stride * rmargin,
                    datatype,
                    rneigh,
                    recvtag,
                    //
                    comm,
                    MPI_STATUS_IGNORE));
            }
        }
    }
}

int read_raw_file(MPI_Comm comm,
                  const char *path,
                  ptrdiff_t z_begin,
                  ptrdiff_t ln,
                  MPI_Datatype datatype,
                  void *const data) {
    MPI_File handle;
    MPI_Offset offset = z_begin;
    MPI_Status status;

    if (MPI_File_open(comm, path, MPI_MODE_RDONLY, MPI_INFO_NULL, &handle) != MPI_SUCCESS) {
        int rank;
        MPI_Comm_rank(comm, &rank);

        if (!rank) {
            fprintf(stderr, "Unable to read %s\n", path);
        }

        return 1;
    }

    MPI_CATCH_ERROR(MPI_File_read_at_all(handle, offset, data, ln, datatype, &status));

    MPI_CATCH_ERROR(MPI_File_close(&handle));
    return 0;
}

int write_raw_file(MPI_Comm comm,
                   const char *path,
                   ptrdiff_t n,
                   ptrdiff_t z_begin,
                   ptrdiff_t ln,
                   MPI_Datatype datatype,
                   const void *const data) {
    MPI_File handle;
    MPI_Offset offset = z_begin;
    MPI_Status status;

    if (MPI_File_open(comm, path, MPI_MODE_WRONLY | MPI_MODE_CREATE, MPI_INFO_NULL, &handle) !=
        MPI_SUCCESS) {
        int rank;
        MPI_Comm_rank(comm, &rank);

        if (!rank) {
            fprintf(stderr, "Unable to write %s\n", path);
        }

        return 1;
    }

    MPI_CATCH_ERROR(MPI_File_set_size(handle, n));

    MPI_CATCH_ERROR(MPI_File_write_at_all(handle, offset, data, ln, datatype, &status));

    MPI_CATCH_ERROR(MPI_File_close(&handle));
    return 0;
}

