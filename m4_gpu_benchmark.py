"""Run in macOS Terminal: python3 m4_gpu_benchmark.py

Keep primitive_direct.py and m4_autocorrelation.m in this folder.
This measures a few candidates, not the full degree-15/16 searches.
"""

import ctypes
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
from primitive_direct import generate_lfsr, autocorrelation_direct

SAMPLES = 5


def load_metal(build_directory):
    source = Path(__file__).resolve().with_name("m4_autocorrelation.m")
    library = Path(build_directory) / "m4_autocorrelation.dylib"
    subprocess.run([
        "xcrun", "clang", "-O3", "-fobjc-arc", "-fno-modules", "-dynamiclib",
        "-framework", "Foundation", "-framework", "Metal",
        str(source), "-o", str(library),
    ], check=True)
    metal = ctypes.CDLL(str(library))
    int_pointer = ctypes.POINTER(ctypes.c_int32)
    metal.metal_initialize.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    metal.metal_initialize.restype = ctypes.c_int
    metal.metal_device_name.argtypes = []
    metal.metal_device_name.restype = ctypes.c_char_p
    metal.metal_autocorrelation.argtypes = [
        int_pointer, int_pointer, ctypes.c_uint32,
        ctypes.c_char_p, ctypes.c_size_t,
    ]
    metal.metal_autocorrelation.restype = ctypes.c_int

    error = ctypes.create_string_buffer(4096)
    if metal.metal_initialize(error, len(error)):
        raise RuntimeError(error.value.decode(errors="replace"))
    print("GPU:", metal.metal_device_name().decode(), flush=True)

    def gpu_correlation(s):
        # Integer width changes, but the result is exact for these lengths.
        s = np.ascontiguousarray(s, dtype=np.int32)
        R = np.empty(len(s), dtype=np.int32)
        status = metal.metal_autocorrelation(
            s.ctypes.data_as(int_pointer), R.ctypes.data_as(int_pointer),
            len(s), error, len(error),
        )
        if status:
            raise RuntimeError(error.value.decode(errors="replace"))
        return R

    return gpu_correlation


def measure(polynomial, n, correlation):
    start = perf_counter()
    x, final_state = generate_lfsr(polynomial, n)
    s = 1 - 2 * x
    R = correlation(s)
    passed = final_state == 1 and R[0] == len(s) and np.all(R[1:] == -1)
    return perf_counter() - start, R, passed


def duration(seconds):
    hours, remainder = divmod(round(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}h {minutes:02d}m {seconds:02d}s"


def benchmark(gpu_correlation):
    # Warm up Metal and check periodic indexing on several short sequences.
    rng = np.random.default_rng(2026)
    for length in [7, 31, 255, 257]:
        s = rng.choice([-1, 1], size=length)
        np.testing.assert_array_equal(gpu_correlation(s), autocorrelation_direct(s))
    print("Small-sequence CPU/GPU checks: PASS", flush=True)
    print("Timing includes LFSR, conversion, allocation/copy, GPU wait, and classification.")
    print("CPU = original NumPy int64; GPU = direct Metal int32. Neither uses FFT.")
    print("Compilation and warm-up are excluded. Full-search times below are estimates.", flush=True)

    cpu_total = gpu_total = 0.0
    for n in [15, 16]:
        candidates = 1 << (n - 1)
        cpu_times, gpu_times = [], []
        # Warm up this length before collecting timed samples.
        measure((1 << n) | 1, n, gpu_correlation)
        print(f"\nDegree {n}: {SAMPLES} sampled candidates / {candidates:,} total", flush=True)
        for i in range(SAMPLES):
            middle = i * (candidates - 1) // (SAMPLES - 1)
            polynomial = (1 << n) | (middle << 1) | 1
            cpu_time, cpu_R, cpu_passed = measure(polynomial, n, autocorrelation_direct)
            gpu_time, gpu_R, gpu_passed = measure(polynomial, n, gpu_correlation)
            np.testing.assert_array_equal(gpu_R, cpu_R)
            assert gpu_passed == cpu_passed
            cpu_times.append(cpu_time)
            gpu_times.append(gpu_time)
            print(f"  {i+1}/{SAMPLES}: CPU={cpu_time:.6f}s, GPU={gpu_time:.6f}s, match=PASS", flush=True)

        cpu_estimate = mean(cpu_times) * candidates
        gpu_estimate = mean(gpu_times) * candidates
        cpu_total += cpu_estimate
        gpu_total += gpu_estimate
        print(f"  Mean per candidate: CPU={mean(cpu_times):.6f}s, GPU={mean(gpu_times):.6f}s")
        print(f"  GPU sample range: {min(gpu_times):.6f} to {max(gpu_times):.6f}s")
        print(f"  End-to-end speedup: {cpu_estimate / gpu_estimate:.2f}x")
        print(f"  Estimated full CPU search: {duration(cpu_estimate)}")
        print(f"  Estimated full GPU search: {duration(gpu_estimate)}", flush=True)

    print(f"\nEstimated CPU total (15 + 16): {duration(cpu_total)}")
    print(f"Estimated GPU total (15 + 16): {duration(gpu_total)}")
    print("These estimates describe this simple GPU implementation, not the maximum GPU speed.")
    print("Long-run heat and other work can change the total time.", flush=True)


if __name__ == "__main__":
    try:
        with tempfile.TemporaryDirectory(prefix="lfsr_metal_") as build_directory:
            benchmark(load_metal(build_directory))
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
