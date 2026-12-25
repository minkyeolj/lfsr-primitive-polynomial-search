"""M4 GPU FFT로 15차/16차 primitive polynomial 전체 탐색.
설치: python -m pip install numpy mlx
실행: python primitive_fft.py
같은 폴더에 primitive_gpu.py가 필요합니다.
"""

from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
from primitive_gpu import generate_lfsr, polynomial_text, search_primitives


def autocorrelation_fft(s, xp):
    N = len(s)
    M = 1 << (2 * N - 2).bit_length()  # 2N-1 이상인 최소 2의 거듭제곱
    S = xp.fft.rfft(xp.array(s, dtype=xp.float32), n=M)
    linear = xp.fft.irfft(S * xp.conj(S), n=M)
    # 0-padding으로 얻은 선형 자기상관을 길이 N의 주기적 자기상관으로 합친다.
    R = xp.concatenate((linear[:1], linear[1:N] + linear[M-N+1:]))
    values = np.array(R)  # MLX는 여기서 GPU 계산 완료를 기다린다.
    rounded = np.rint(values)
    error = float(np.max(np.abs(values - rounded)))
    if not np.isfinite(error) or error > 0.25:
        raise RuntimeError(f"FFT 정수 복원 오차가 너무 큼: {error}")
    return rounded.astype(np.int64)


def validate_fft(correlation, degrees):
    # 패딩하지 않은 길이 N의 CPU FFT와 GPU 결과를 모든 이동량에서 비교한다.
    for n in sorted(set((3, *degrees))):
        x, _ = generate_lfsr((1 << n) | 3, n)
        s = 1 - 2*x
        S = np.fft.fft(s)
        reference = np.rint(np.fft.ifft(S * S.conjugate()).real).astype(np.int64)
        if not np.array_equal(correlation(s), reference):
            raise RuntimeError(f"{n}차 CPU/GPU FFT 검증 실패")
    print("FFT 검증 통과: CPU 기준과 모든 이동량에서 일치", flush=True)


def write_comparison(output_directory, degrees):
    lines = ["GPU 직접법과 GPU FFT법 비교 (실제 전체 탐색 시간)"]
    for n in degrees:
        direct_path = output_directory / f"primitive_gpu_{n}.txt"
        fft_path = output_directory / f"primitive_fft_{n}.txt"
        if not direct_path.exists():
            lines.append(f"{n}차: 직접법 결과 파일이 없어 비교 보류")
            continue
        direct = direct_path.read_text(encoding="utf-8").splitlines()
        fft = fft_path.read_text(encoding="utf-8").splitlines()
        if not direct or direct[1:] != fft[1:]:
            raise RuntimeError(f"{n}차 직접법과 FFT법의 다항식 목록 불일치")
        a = re.search(r"탐색 시간: ([0-9.]+)초", direct[0])
        b = re.search(r"탐색 시간: ([0-9.]+)초", fft[0])
        if a is None or b is None:
            raise RuntimeError(f"{n}차 결과 파일의 시간 형식을 확인하세요")
        direct_time, fft_time = float(a[1]), float(b[1])
        speedup = direct_time / fft_time if fft_time > 0 else float("inf")
        lines.append(f"{n}차: 다항식 {len(fft)-1}개 일치, "
                     f"직접법 {direct_time:.3f}초 / FFT법 {fft_time:.3f}초, "
                     f"직접법 시간 / FFT 시간 = {speedup:.2f}배")
    text = "\n".join(lines) + "\n"
    (output_directory / "comparison.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)


def run_fft_search(xp, output_directory, degrees=(15, 16)):
    correlation = lambda s: autocorrelation_fft(s, xp)
    validate_fft(correlation, degrees)  # 검증과 워밍업은 측정에서 제외한다.
    total_seconds = 0.0
    with (output_directory / "fft_summary.txt").open("w", encoding="utf-8") as summary:
        summary.write("방법: GPU FFT (MLX), 제곱 크기 스펙트럼의 역변환\n")
        summary.write("선형 자기상관을 합쳐 길이 N의 주기적 자기상관 계산\n")
        summary.write("시간: LFSR + s 변환 + FFT/IFFT + 결과 회수/오차 확인 + 판정\n")
        summary.write("최초 준비, 검증, 워밍업, 결과 저장 시간 제외\n\n")
        for n in degrees:
            print(f"{n}차 FFT 전체 탐색 시작: {1 << (n-1):,}개 후보", flush=True)
            start = perf_counter()
            result = search_primitives(n, correlation)
            elapsed = perf_counter() - start
            total_seconds += elapsed
            line = f"{n}차: {len(result)}개, 탐색 시간: {elapsed:.3f}초"
            result_path = output_directory / f"primitive_fft_{n}.txt"
            with result_path.open("w", encoding="utf-8") as output:
                output.write(line + "\n")
                for polynomial in result:
                    output.write(polynomial_text(polynomial, n) + "\n")
            print(line, flush=True)
            print(f"다항식 목록 저장: {result_path.name}", flush=True)
            summary.write(line + "\n")
            summary.flush()
        total = f"전체 FFT 탐색 시간 합계: {total_seconds:.3f}초 ({total_seconds/60:.2f}분)"
        print(total, flush=True)
        summary.write(total + "\n")
    write_comparison(output_directory, degrees)


if __name__ == "__main__":
    try:
        import mlx.core as mx

        mx.set_default_device(mx.gpu)
        print("FFT 실행 장치:", mx.default_device(), "(MLX GPU)", flush=True)
        run_fft_search(mx, Path(__file__).resolve().parent)
    except ImportError as error:
        print(f"ERROR: {error}\n먼저 python -m pip install mlx 를 실행하세요.", file=sys.stderr)
        sys.exit(1)
    except (OSError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
