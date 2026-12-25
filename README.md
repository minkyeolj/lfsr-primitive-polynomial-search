# LFSR Primitive Polynomial Search

A probability and random processes coursework project that enumerates primitive binary polynomials of degree 15 and 16 using linear feedback shift registers (LFSRs) and periodic autocorrelation.

The experiment compares an integer direct-autocorrelation Metal GPU kernel with an FFT-based implementation using MLX on Apple Silicon.

## Results

Both implementations examined all 49,152 candidates and returned identical polynomial lists.

| Degree | Candidates | Primitive polynomials | Metal direct (s) | MLX FFT (s) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15 | 16,384 | 1,800 | 237.554 | 101.571 | 2.34× |
| 16 | 32,768 | 2,048 | 1,827.805 | 377.196 | 4.85× |
| Total | 49,152 | 3,848 | 2,065.358 | 478.767 | **4.31×** |

Total search time decreased from **34.42 minutes to 7.98 minutes**. These are measured end-to-end search times from one run per method on an Apple M4 GPU, not averaged benchmarks or kernel-only timings. Compilation, warm-up, pre-validation, and output-file writing were excluded. Rounded component timings may differ from the logged total by 0.001 s.

## Method

For each candidate, generate a binary LFSR sequence starting from a nonzero state, convert it to a ±1 sequence, and compute cyclic autocorrelation. A candidate is accepted when the sequence returns to the initial state at the target period, R(0) = N, and every nonzero lag equals −1.

The direct implementation sums products at every cyclic lag. The FFT implementation zero-pads to a power-of-two length sufficient for linear autocorrelation, applies FFT → magnitude squared → inverse FFT, then combines the positive and wrapped lag terms to recover periodic autocorrelation. It checks rounding error before reconstructing integer values.

The number of accepted degree-n polynomials also matches the theoretical count: Euler's totient of (2^n − 1) divided by n.

## Files

- `primitive_direct.py`: CPU reference implementation
- `primitive_gpu.py` and `m4_autocorrelation.m`: Metal GPU direct method
- `primitive_fft.py`: MLX GPU FFT method
- `m4_gpu_benchmark.py`: sampled CPU/GPU benchmark (not the full search)
- `benchmark_results.csv`: recorded full-search timings
- `primitive_polynomials_15.txt` and `primitive_polynomials_16.txt`: verified output lists

## Reproduce

On a compatible Apple Silicon Mac with native Python 3.10+ and Xcode command-line tools for Metal:

```sh
python -m pip install -r requirements.txt
python primitive_gpu.py
python primitive_fft.py
```

Run the methods sequentially for comparable timings. The programs write their search results and compare the returned lists. To perform a quick CPU-only correctness test, install NumPy and run `python test_small.py`.

AI assistance was used in implementing and organizing the coursework code. This repository contains source code and mathematical results; it does not include student identifiers or course documents.
