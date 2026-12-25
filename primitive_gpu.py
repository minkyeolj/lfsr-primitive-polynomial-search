"""M4 GPU로 15차/16차 primitive polynomial 전체 탐색.
실행: python primitive_gpu.py
같은 폴더에 m4_autocorrelation.m이 필요합니다.
"""

import ctypes
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np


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



def generate_lfsr(polynomial, n):
    # 상태 비트 i = x(t+i), 초기 상태 = [1, 0, ..., 0].
    N = (1 << n) - 1
    taps = polynomial & N
    state = 1
    x = np.empty(N, dtype=np.int64)
    for t in range(N):
        x[t] = state & 1
        feedback = (state & taps).bit_count() & 1
        state = (state >> 1) | (feedback << (n - 1))
    return x, state


def search_primitives(n, gpu_correlation):
    result = []
    N = (1 << n) - 1
    for middle in range(1 << (n - 1)):
        polynomial = (1 << n) | (middle << 1) | 1
        x, final_state = generate_lfsr(polynomial, n)
        s = 1 - 2 * x
        R = gpu_correlation(s)
        # 모든 후보에서 모든 이동량을 계산하고 초기 상태 복귀도 확인한다.
        if final_state == 1 and R[0] == N and np.all(R[1:] == -1):
            result.append(polynomial)
    return result


def polynomial_text(polynomial, n):
    return " + ".join(
        "1" if i == 0 else "z" if i == 1 else f"z^{i}"
        for i in range(n, -1, -1) if (polynomial >> i) & 1
    )


def run_search(gpu_correlation, output_directory, degrees=(15, 16)):
    # 실행 전 작은 예제로 GPU 결과를 확인한다. 이 과정은 탐색 시간에서 제외한다.
    x, state = generate_lfsr(0b1011, 3)
    if state != 1 or not np.array_equal(
        gpu_correlation(1 - 2*x), [7, -1, -1, -1, -1, -1, -1]
    ):
        raise RuntimeError("GPU 자기상관 검증 실패")

    total_seconds = 0.0
    summary_path = output_directory / "gpu_summary.txt"
    with summary_path.open("w", encoding="utf-8") as summary:
        summary.write("방법: Metal GPU 직접 자기상관, FFT 사용 없음\n")
        summary.write("시간: LFSR + s 변환 + GPU 준비/계산/완료 대기 + 판정\n")
        summary.write("최초 컴파일, 워밍업, 결과 파일 저장 시간 제외\n\n")
        for n in degrees:
            # 해당 길이의 워밍업도 측정 전에 실시한다.
            x, _ = generate_lfsr((1 << n) | 1, n)
            gpu_correlation(1 - 2*x)
            print(f"{n}차 전체 탐색 시작: {1 << (n-1):,}개 후보", flush=True)
            start = perf_counter()
            result = search_primitives(n, gpu_correlation)
            elapsed = perf_counter() - start
            total_seconds += elapsed

            result_path = output_directory / f"primitive_gpu_{n}.txt"
            line = f"{n}차: {len(result)}개, 탐색 시간: {elapsed:.3f}초"
            with result_path.open("w", encoding="utf-8") as output:
                output.write(line + "\n")
                for polynomial in result:
                    output.write(polynomial_text(polynomial, n) + "\n")
            print(line, flush=True)
            print(f"다항식 목록 저장: {result_path.name}", flush=True)
            summary.write(line + "\n")
            summary.flush()

        total = f"전체 탐색 시간 합계: {total_seconds:.3f}초 ({total_seconds/60:.2f}분)"
        print(total, flush=True)
        summary.write(total + "\n")


if __name__ == "__main__":
    try:
        with tempfile.TemporaryDirectory(prefix="lfsr_metal_") as build_directory:
            gpu_correlation = load_metal(build_directory)
            run_search(gpu_correlation, Path(__file__).resolve().parent)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
