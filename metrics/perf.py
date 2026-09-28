"""Throughput, CPU time (psutil) and peak memory (tracemalloc)."""

import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import psutil


@dataclass(frozen=True)
class Measurement:
    """Averages over the runs of :func:`measure`."""

    wall_seconds: float
    cpu_seconds: float  # user + system time of this process
    peak_bytes: int  # largest Python heap allocation peak seen in any run
    runs: int

    def throughput(self, n_bytes: int) -> float:
        """MB/s for processing ``n_bytes`` per run (wall clock)."""
        return n_bytes / 1e6 / self.wall_seconds if self.wall_seconds > 0 else float("inf")


MIN_RUN_SECONDS = 0.05  # psutil reports CPU time in clock ticks (~10 ms)


def measure(fn: Callable[[], object], runs: int = 5, warmup: int = 1) -> Measurement:
    """Time ``fn`` over ``runs`` runs after ``warmup`` untimed calls; per-call averages.

    Fast functions are called repeatedly within each run until the run lasts
    at least ``MIN_RUN_SECONDS``, as ``timeit`` does, so that psutil's coarse
    CPU clock still gives a meaningful per-call figure.

    Peak memory is measured with tracemalloc in a separate run, because
    tracing slows the timed runs down. It covers Python allocations, which
    include the buffers returned by the ``cryptography`` library.
    """
    if runs < 1:
        raise ValueError("runs must be at least 1")
    start = time.perf_counter()
    for _ in range(max(warmup, 1)):
        fn()
    once = (time.perf_counter() - start) / max(warmup, 1)
    calls = max(1, int(MIN_RUN_SECONDS / once) if once > 0 else 1000)
    process = psutil.Process()
    walls, cpus = [], []
    for _ in range(runs):
        cpu_before = process.cpu_times()
        start = time.perf_counter()
        for _ in range(calls):
            fn()
        walls.append((time.perf_counter() - start) / calls)
        cpu_after = process.cpu_times()
        cpu = (cpu_after.user - cpu_before.user) + (cpu_after.system - cpu_before.system)
        cpus.append(cpu / calls)

    tracemalloc.start()
    try:
        fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return Measurement(float(np.mean(walls)), float(np.mean(cpus)), peak, runs)
