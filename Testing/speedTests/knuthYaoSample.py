import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchcsprng as csprng


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cythonImp.BitStream import BitBuffer as CythonBitBuffer
from cythonImp.buildDiscreteGaussian import build_discrete_gaussian_symmetrical
from cythonImp.knuthYao import build_probability_matrix as cython_probability_matrix
from cythonImp.knuthYao import get_rows_by_col as cython_rows_by_col
from cythonImp.speedBench import knuth_yao_redraw_many as cython_redraw_matrix_many
from cythonImp.speedBench import knuth_yao_redraw_fast_many as cython_redraw_rows_many
from pythonImp.BitBuffer import UnpackedBitBuffer as PythonBitBuffer
from pythonImp.knuthYao import build_probability_matrix as python_probability_matrix
from pythonImp.knuthYao import get_rows_by_col as python_rows_by_col
from pythonImp.knuthYao import knuth_yao_redraw as python_redraw_matrix
from pythonImp.knuthYao import knuth_yao_redraw_fast as python_redraw_rows


N_SAMPLES = 50_000
WARMUP_SAMPLES = 1_000
REPEATS = 3
WORDS_PER_BATCH = 1 << 16
USE_GPU_BITBUFFER = False

R = 0.25
MASS_THRESHOLD = 0.999
START_K = 0
DIRECTION_BOTH = 0
DISTRIBUTION_SCALE = 2.0
MAX_BITS = 64


def median(times):
    times.sort()
    return times[len(times) // 2]


def make_generator():
    return csprng.create_random_device_generator("/dev/urandom")


def build_tables():
    outcomes, probabilities, _ = build_discrete_gaussian_symmetrical(
        R,
        mass_threshold=MASS_THRESHOLD,
        start_k=START_K,
        direction=DIRECTION_BOTH,
        distribution_scale=DISTRIBUTION_SCALE,
    )

    numpy_probs = np.asarray(probabilities, dtype=np.float64)
    torch_probs = torch.tensor(probabilities, dtype=torch.float64)

    return {
        "outcomes": outcomes,
        "python_matrix": python_probability_matrix(torch_probs, MAX_BITS),
        "cython_matrix": cython_probability_matrix(numpy_probs, MAX_BITS),
        "python_rows": python_rows_by_col(numpy_probs, MAX_BITS),
        "cython_rows": cython_rows_by_col(numpy_probs, MAX_BITS),
    }


def sample_many(redraw, bit_buffer, table, n_samples):
    total = 0

    for _ in range(n_samples):
        total += redraw(bit_buffer, table)

    return total


def python_sample_many(redraw):
    def run(bit_buffer, table, n_samples):
        return sample_many(redraw, bit_buffer, table, n_samples)

    return run


def benchmark(name, run_samples, bit_buffer_class, table):
    times = []
    totals = []

    for _ in range(REPEATS):
        bit_buffer = bit_buffer_class(
            make_generator(),
            words_per_batch=WORDS_PER_BATCH,
            use_gpu=USE_GPU_BITBUFFER,
        )

        run_samples(bit_buffer, table, WARMUP_SAMPLES)

        start = time.perf_counter()
        total = run_samples(bit_buffer, table, N_SAMPLES)
        seconds = time.perf_counter() - start

        times.append(seconds)
        totals.append(total)

    seconds = median(times)

    return {
        "name": name,
        "seconds": seconds,
        "samples_per_second": N_SAMPLES / seconds,
        "us_per_sample": seconds * 1e6 / N_SAMPLES,
        "mean_row": sum(totals) / (len(totals) * N_SAMPLES),
    }


tables = build_tables()

CASES = [
    ("python probability matrix", python_sample_many(python_redraw_matrix), PythonBitBuffer, tables["python_matrix"]),
    ("python rows by col", python_sample_many(python_redraw_rows), PythonBitBuffer, tables["python_rows"]),
    ("cython probability matrix", cython_redraw_matrix_many, CythonBitBuffer, tables["cython_matrix"]),
    ("cython rows by col", cython_redraw_rows_many, CythonBitBuffer, tables["cython_rows"]),
]

def main():
    print(
        f"samples={N_SAMPLES:,}, warmup={WARMUP_SAMPLES:,}, repeats={REPEATS}, "
        f"words_per_batch={WORDS_PER_BATCH:,}, max_bits={MAX_BITS}"
    )
    print(
        f"r={R}, mass_threshold={MASS_THRESHOLD}, start_k={START_K}, "
        f"distribution_scale={DISTRIBUTION_SCALE}, outcomes={len(tables['outcomes'])}"
    )
    print()

    results = [benchmark(*case) for case in CASES]
    best_seconds = min(result["seconds"] for result in results)

    print(
        f"{'case':28} {'seconds':>10} {'samples/s':>15} "
        f"{'us/sample':>11} {'x best':>10} {'mean row':>9}"
    )
    print("-" * 100)

    for result in sorted(results, key=lambda item: item["seconds"]):
        print(
            f"{result['name']:28} "
            f"{result['seconds']:10.4f} "
            f"{result['samples_per_second']:15,.1f} "
            f"{result['us_per_sample']:11.2f} "
            f"{result['seconds'] / best_seconds:10.2f} "
            f"{result['mean_row']:9.3f}"
        )

    print("-" * 100)
    print(f"Python matrix/rows ratio: {results[0]['seconds'] / results[1]['seconds']:.2f}x")
    print(f"Cython matrix/rows ratio: {results[2]['seconds'] / results[3]['seconds']:.2f}x")
    print(f"Matrix python/cython ratio: {results[0]['seconds'] / results[2]['seconds']:.2f}x")
    print(f"Rows python/cython ratio: {results[1]['seconds'] / results[3]['seconds']:.2f}x")

if __name__ == "__main__":
    main()
