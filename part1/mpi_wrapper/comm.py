"""MPI wrapper for PA3 Part 1.

This wrapper exposes both the buffered NumPy-style collectives that you used
in PA2 (`Allreduce`, `Allgather`, `Reduce_scatter`, `Alltoall`) and the
pickle-based Python-object collectives (`bcast`, `allgather`, `alltoall`, ...).

In Part 1 you will mostly use the pickle-based variants because token routing
in a Mixture-of-Experts produces variable-sized payloads per rank. The buffered
variants are still available if you want to use them in optimized code paths.

The optional `myAllreduce` / `myAlltoall` below are pasted from my PA2
`mpi_wrapper/comm.py` (Section 2.1) so the EP path can route its all-to-all
through my own implementation for the bonus (see README 1.2).
"""

from mpi4py import MPI
import numpy as np


class Communicator(object):
    def __init__(self, comm: MPI.Comm):
        self.comm = comm
        self.total_bytes_transferred = 0

    # ---------- basic info ----------
    def Get_size(self):
        return self.comm.Get_size()

    def Get_rank(self):
        return self.comm.Get_rank()

    def Barrier(self):
        return self.comm.Barrier()

    # ---------- pickle-based (Python object) collectives ----------
    def bcast(self, data, root=0):
        return self.comm.bcast(data, root=root)

    def allgather(self, data):
        return self.comm.allgather(data)

    def alltoall(self, send_data):
        return self.comm.alltoall(send_data)

    def allreduce(self, data, op=MPI.SUM):
        return self.comm.allreduce(data, op=op)

    # ---------- buffered (NumPy) collectives ----------
    def Allreduce(self, src_array, dest_array, op=MPI.SUM):
        assert src_array.size == dest_array.size
        src_bytes = src_array.itemsize * src_array.size
        self.total_bytes_transferred += src_bytes * 2 * (self.comm.Get_size() - 1)
        self.comm.Allreduce(src_array, dest_array, op)

    def Allgather(self, src_array, dest_array):
        src_bytes = src_array.itemsize * src_array.size
        dest_bytes = dest_array.itemsize * dest_array.size
        self.total_bytes_transferred += src_bytes * (self.comm.Get_size() - 1)
        self.total_bytes_transferred += dest_bytes * (self.comm.Get_size() - 1)
        self.comm.Allgather(src_array, dest_array)

    def Reduce_scatter(self, src_array, dest_array, op=MPI.SUM):
        src_bytes = src_array.itemsize * src_array.size
        dest_bytes = dest_array.itemsize * dest_array.size
        self.total_bytes_transferred += src_bytes * (self.comm.Get_size() - 1)
        self.total_bytes_transferred += dest_bytes * (self.comm.Get_size() - 1)
        self.comm.Reduce_scatter_block(src_array, dest_array, op)

    def Alltoall(self, src_array, dest_array):
        nprocs = self.comm.Get_size()
        assert src_array.size % nprocs == 0
        assert dest_array.size % nprocs == 0
        send_seg_bytes = src_array.itemsize * (src_array.size // nprocs)
        recv_seg_bytes = dest_array.itemsize * (dest_array.size // nprocs)
        self.total_bytes_transferred += send_seg_bytes * (nprocs - 1)
        self.total_bytes_transferred += recv_seg_bytes * (nprocs - 1)
        self.comm.Alltoall(src_array, dest_array)

    def Split(self, key, color):
        return __class__(self.comm.Split(key=key, color=color))

    # ---------- optional: PA2 (Section 2.1) implementations ----------
    def myAllreduce(self, src_array, dest_array, op=MPI.SUM):
        """Manual all-reduce: reduce-to-root (rank 0) then broadcast back."""
        rank = self.comm.Get_rank()
        nprocs = self.comm.Get_size()
        elem_bytes = src_array.itemsize * src_array.size

        if nprocs == 1:
            np.copyto(dest_array, src_array)
            return

        if rank == 0:
            np.copyto(dest_array, src_array)
            tmp = np.empty_like(src_array)
            for src_rank in range(1, nprocs):
                self.comm.Recv(tmp, source=src_rank, tag=0)
                if op == MPI.SUM:
                    dest_array += tmp
                elif op == MPI.MIN:
                    np.minimum(dest_array, tmp, out=dest_array)
                elif op == MPI.MAX:
                    np.maximum(dest_array, tmp, out=dest_array)
                elif op == MPI.PROD:
                    dest_array *= tmp
                else:
                    raise NotImplementedError(
                        "myAllreduce: unsupported MPI op {}".format(op))
            self.total_bytes_transferred += elem_bytes * (nprocs - 1)
            for dst_rank in range(1, nprocs):
                self.comm.Send(dest_array, dest=dst_rank, tag=1)
            self.total_bytes_transferred += elem_bytes * (nprocs - 1)
        else:
            self.comm.Send(src_array, dest=0, tag=0)
            self.comm.Recv(dest_array, source=0, tag=1)
            self.total_bytes_transferred += elem_bytes * 2

    def myAlltoall(self, src_array, dest_array):
        """Manual all-to-all: pairwise Sendrecv of equal-size segments.

        Total length must be divisible by nprocs. Segment `j` of every rank's
        src is shipped to rank `j`; dest segment `i` is what arrived from rank
        `i`. Works on 1D or ND arrays via flat views.
        """
        rank = self.comm.Get_rank()
        nprocs = self.comm.Get_size()
        assert src_array.size % nprocs == 0
        assert dest_array.size % nprocs == 0

        seg_size = src_array.size // nprocs
        seg_bytes = src_array.itemsize * seg_size
        src_flat = src_array.reshape(-1)
        dest_flat = dest_array.reshape(-1)

        for other in range(nprocs):
            lo, hi = other * seg_size, other * seg_size + seg_size
            if other == rank:
                dest_flat[lo:hi] = src_flat[lo:hi]
            else:
                send_buf = np.ascontiguousarray(src_flat[lo:hi])
                recv_buf = np.empty(seg_size, dtype=dest_array.dtype)
                self.comm.Sendrecv(
                    sendbuf=send_buf, dest=other, sendtag=rank,
                    recvbuf=recv_buf, source=other, recvtag=other)
                dest_flat[lo:hi] = recv_buf
                self.total_bytes_transferred += seg_bytes * 2


# Default global communicator (mirrors the pa2 convention).
mpi = Communicator(MPI.COMM_WORLD)