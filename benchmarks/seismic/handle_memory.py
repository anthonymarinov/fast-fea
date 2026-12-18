"""Isolate handle allocations on an idle Linux CUDA device in a fresh process."""

import argparse
import ctypes
import json
import os
from contextlib import ExitStack


def check(call, *args):
    status = call(*args)
    if status:
        raise RuntimeError(f"{call.__name__} returned {status}")


def measure(workers):
    rt, solver, blas = [ctypes.CDLL(f"lib{name}.so") for name in ("cudart", "cusolver", "cublas")]

    def free():
        available, total = ctypes.c_size_t(), ctypes.c_size_t()
        check(rt.cudaDeviceSynchronize)
        check(rt.cudaMemGetInfo, ctypes.byref(available), ctypes.byref(total))
        return available.value

    rows = []
    with ExitStack() as cleanup:

        def create(init, destroy, *args):
            handle = ctypes.c_void_p()
            check(init, ctypes.byref(handle), *args)
            cleanup.callback(check, destroy, handle)
            return handle

        start = before = free()
        for worker in range(1, workers + 1):
            # Nonblocking stream and a pair of private library handles, just as in Lu::new.
            stream = create(rt.cudaStreamCreateWithFlags, rt.cudaStreamDestroy, 1)
            after_stream = free()
            lu = create(solver.cusolverDnCreate, solver.cusolverDnDestroy)
            check(solver.cusolverDnSetStream, lu, stream)
            after_solver = free()
            gemv = create(blas.cublasCreate_v2, blas.cublasDestroy_v2)
            check(blas.cublasSetStream_v2, gemv, stream)
            after_blas = free()
            rows.append(
                {
                    "worker": worker,
                    "stream_bytes": before - after_stream,
                    "cusolver_bytes": after_stream - after_solver,
                    "cublas_bytes": after_solver - after_blas,
                    "cumulative_bytes": start - after_blas,
                }
            )
            before = after_blas
    return {
        "workspace": os.getenv("CUBLAS_WORKSPACE_CONFIG"),
        "allocations": rows,
        "remaining_bytes_after_destroy": start - free(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=11)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    print(json.dumps(measure(args.workers), indent=2))
