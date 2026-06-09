import time

import numpy as np
import torch

from cythonImp.buildDiscreteGaussian import build_discrete_gaussian_symmetrical
from cythonImp.speedBench import build_probability_matrix_many as cython_probability_matrix_many
from cythonImp.speedBench import get_rows_by_col_many as cython_rows_by_col_many
from pythonImp.knuthYao import build_probability_matrix as python_probability_matrix
from pythonImp.knuthYao import get_rows_by_col as python_rows_by_col


R_MIN = -0.5
R_MAX = 0.5
R_COUNT = 1_001
ROUNDS = 3
REPEATS = 3

MASS_THRESHOLD = 0.999
START_K = 0
DIRECTION_BOTH = 0
DISTRIBUTION_SCALE = 2.0
MAX_BITS = 64


def build_probabilities():
    numpy_probs = []

    for r in np.linspace(R_MIN, R_MAX, R_COUNT):
        _, probabilities, _ = build_discrete_gaussian_symmetrical(
            r,
            mass_threshold=MASS_THRESHOLD,
            start_k=START_K,
            direction=DIRECTION_BOTH,
            distribution_scale=DISTRIBUTION_SCALE,
        )
        numpy_probs.append(np.asarray(probabilities, dtype=np.float64))

    torch_probs = [
        torch.tensor(probabilities, dtype=torch.float64)
        for probabilities in numpy_probs
    ]

    return numpy_probs, torch_probs


def benchmark_python(name, builder, probabilities, output_kind):
    times = []
    n_builds = len(probabilities) * ROUNDS
    best_avg_size = 0.0
    best_avg_nonzero = 0.0

    for _ in range(REPEATS):
        checksum = 0
        total_size = 0
        total_nonzero = 0

        start = time.perf_counter()
        for _ in range(ROUNDS):
            for probs in probabilities:
                built = builder(probs, MAX_BITS)
                checksum += len(built)
                if output_kind == "matrix":
                    total_size += built.shape[0] * built.shape[1]
                    total_nonzero += int(built.sum())
                else:
                    total_size += len(built)
                    total_nonzero += sum(len(rows) for rows in built)
        seconds = time.perf_counter() - start

        if checksum == 0:
            raise RuntimeError("benchmark did not build anything")

        times.append((seconds, total_size / n_builds, total_nonzero / n_builds))

    times.sort(key=lambda item: item[0])
    seconds, best_avg_size, best_avg_nonzero = times[len(times) // 2]

    return {
        "name": name,
        "seconds": seconds,
        "builds_per_second": n_builds / seconds,
        "us_per_build": seconds * 1e6 / n_builds,
        "avg_size": best_avg_size,
        "avg_nonzero": best_avg_nonzero,
    }


def benchmark_cython(name, builder_many, probabilities):
    times = []
    n_builds = len(probabilities) * ROUNDS

    for _ in range(REPEATS):
        start = time.perf_counter()
        checksum, total_size, total_nonzero = builder_many(
            probabilities,
            MAX_BITS,
            ROUNDS,
        )
        seconds = time.perf_counter() - start

        if checksum == 0:
            raise RuntimeError("benchmark did not build anything")

        times.append((seconds, total_size / n_builds, total_nonzero / n_builds))

    times.sort(key=lambda item: item[0])
    seconds, avg_size, avg_nonzero = times[len(times) // 2]

    return {
        "name": name,
        "seconds": seconds,
        "builds_per_second": n_builds / seconds,
        "us_per_build": seconds * 1e6 / n_builds,
        "avg_size": avg_size,
        "avg_nonzero": avg_nonzero,
    }


numpy_probs, torch_probs = build_probabilities()

CASES = [
    ("python probability matrix", python_probability_matrix, None, torch_probs, "matrix"),
    ("cython probability matrix", None, cython_probability_matrix_many, numpy_probs, "matrix"),
    ("python rows by col", python_rows_by_col, None, numpy_probs, "rows"),
    ("cython rows by col", None, cython_rows_by_col_many, numpy_probs, "rows"),
]


def main():
    print(
        f"r=[{R_MIN}, {R_MAX}], r_count={R_COUNT:,}, rounds={ROUNDS:,}, "
        f"builds/repeat={R_COUNT * ROUNDS:,}, repeats={REPEATS}, max_bits={MAX_BITS}"
    )
    print(
        f"mass_threshold={MASS_THRESHOLD}, start_k={START_K}, "
        f"distribution_scale={DISTRIBUTION_SCALE}"
    )
    print()

    results = []
    for name, builder, builder_many, probabilities, output_kind in CASES:
        if builder_many is None:
            result = benchmark_python(name, builder, probabilities, output_kind)
        else:
            result = benchmark_cython(name, builder_many, probabilities)
        results.append(result)

    best_seconds = min(result["seconds"] for result in results)

    print(
        f"{'case':28} {'seconds':>9} {'builds/s':>11} "
        f"{'us/build':>10} {'x best':>8} {'size':>9} {'ones/rows':>10}"
    )
    print("-" * 94)

    for result in sorted(results, key=lambda item: item["seconds"]):
        print(
            f"{result['name']:28} "
            f"{result['seconds']:9.4f} "
            f"{result['builds_per_second']:11,.1f} "
            f"{result['us_per_build']:10.2f} "
            f"{result['seconds'] / best_seconds:8.2f} "
            f"{result['avg_size']:9.2f} "
            f"{result['avg_nonzero']:10.2f}"
        )

    print("-" * 94)
    print(f"Python matrix/rows ratio: {results[0]['seconds'] / results[2]['seconds']:.2f}x")
    print(f"Cython matrix/rows ratio: {results[1]['seconds'] / results[3]['seconds']:.2f}x")
    print(f"Matrix python/cython ratio: {results[0]['seconds'] / results[1]['seconds']:.2f}x")
    print(f"Rows python/cython ratio: {results[2]['seconds'] / results[3]['seconds']:.2f}x")

if __name__ == "__main__":
    main()
