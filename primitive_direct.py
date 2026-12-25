"""설치: python3 -m pip install numpy
실행: python3 primitive_direct.py
"""

from time import perf_counter
import numpy as np


def generate_lfsr(polynomial, n):
    # 상태의 i번째 비트 = x(t+i), 초기 상태 = [1, 0, ..., 0].
    N = (1 << n) - 1
    taps = polynomial & N
    state = 1
    x = np.empty(N, dtype=np.int64)

    for t in range(N):
        x[t] = state & 1
        feedback = (state & taps).bit_count() & 1
        state = (state >> 1) | (feedback << (n - 1))

    return x, state


def autocorrelation_direct(s):
    # 수열을 두 번 이어 붙여 (t+tau) mod N을 표현한다.
    N = len(s)
    repeated = np.concatenate((s, s))
    R = np.empty(N, dtype=np.int64)

    for tau in range(N):
        R[tau] = np.dot(s, repeated[tau:tau + N])

    return R


def search_primitives(n):
    result = []
    N = (1 << n) - 1

    for middle in range(1 << (n - 1)):
        polynomial = (1 << n) | (middle << 1) | 1
        x, final_state = generate_lfsr(polynomial, n)
        s = 1 - 2 * x
        R = autocorrelation_direct(s)

        # N스텝 뒤 초기 상태 복귀 및 자기상관 조건을 확인한다.
        if final_state == 1 and R[0] == N and np.all(R[1:] == -1):
            result.append(polynomial)

    return result


if __name__ == "__main__":
    for n in (15, 16):
        start = perf_counter()
        result = search_primitives(n)
        elapsed = perf_counter() - start

        print(f"{n}차: {len(result)}개, 탐색 시간: {elapsed:.3f}초", flush=True)
        for polynomial in result:
            terms = ["1" if i == 0 else "z" if i == 1 else f"z^{i}"
                     for i in range(n, -1, -1) if (polynomial >> i) & 1]
            print(" + ".join(terms))
