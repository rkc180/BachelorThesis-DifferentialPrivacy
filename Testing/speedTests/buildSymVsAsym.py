import time

import numpy as np


from cythonImp.buildDiscreteGaussian import (
    build_discrete_gaussian_asymmetrical as cython_asymmetrical,
)
from cythonImp.buildDiscreteGaussian import (
    build_discrete_gaussian_symmetrical as cython_symmetrical,
)
from cythonImp.speedBench import build_discrete_gaussian_many
from pythonImp.buildDiscreteGaussian import (
    build_discrete_gaussian_asymmetrical as python_asymmetrical,
)
from pythonImp.buildDiscreteGaussian import (
    build_discrete_gaussian_symmetrical as python_symmetrical,
)


R_MIN = -0.5
R_MAX = 0.5
R_COUNT = 1_001
ROUNDS = 10
REPEATS = 3

MASS_THRESHOLD = 0.999
START_K = 0
DIRECTION_BOTH = 0
DISTRIBUTION_SCALE = 2.0


CASES = [
    ("python symmetrical", python_symmetrical, None),
    ("python asymmetrical", python_asymmetrical, None),
    ("cython symmetrical", cython_symmetrical, True),
    ("cython asymmetrical", cython_asymmetrical, False),
]


def median(times):
    times.sort()
    return times[len(times) // 2]


def build_once(builder, r):
    return builder(
        r,
        mass_threshold=MASS_THRESHOLD,
        start_k=START_K,
        direction=DIRECTION_BOTH,
        distribution_scale=DISTRIBUTION_SCALE,
    )


def benchmark_python(name, builder, r_values):
    times = []
    avg_outcomes = 0.0
    avg_prob_sum = 0.0
    n_builds = len(r_values) * ROUNDS

    for _ in range(REPEATS):
        total_outcomes = 0
        total_prob_sum = 0.0

        start = time.perf_counter()
        for _ in range(ROUNDS):
            for r in r_values:
                outcomes, probabilities, _ = build_once(builder, r)
                total_outcomes += len(outcomes)
                total_prob_sum += sum(probabilities)
        seconds = time.perf_counter() - start

        times.append(seconds)
        avg_outcomes = total_outcomes / n_builds
        avg_prob_sum = total_prob_sum / n_builds

    seconds = median(times)

    return {
        "name": name,
        "seconds": seconds,
        "builds_per_second": n_builds / seconds,
        "us_per_build": seconds * 1e6 / n_builds,
        "avg_outcomes": avg_outcomes,
        "avg_prob_sum": avg_prob_sum,
    }


def benchmark_cython(name, symmetrical, r_values):
    times = []
    avg_outcomes = 0.0
    avg_prob_sum = 0.0
    n_builds = len(r_values) * ROUNDS

    r_values = np.asarray(r_values, dtype=np.float64)

    for _ in range(REPEATS):
        start = time.perf_counter()
        total_outcomes, total_prob_sum = build_discrete_gaussian_many(
            r_values,
            ROUNDS,
            MASS_THRESHOLD,
            START_K,
            DIRECTION_BOTH,
            DISTRIBUTION_SCALE,
            symmetrical,
        )
        seconds = time.perf_counter() - start

        times.append(seconds)
        avg_outcomes = total_outcomes / n_builds
        avg_prob_sum = total_prob_sum / n_builds

    seconds = median(times)

    return {
        "name": name,
        "seconds": seconds,
        "builds_per_second": n_builds / seconds,
        "us_per_build": seconds * 1e6 / n_builds,
        "avg_outcomes": avg_outcomes,
        "avg_prob_sum": avg_prob_sum,
    }


def benchmark(name, builder, cython_symmetrical, r_values):
    if cython_symmetrical is None:
        return benchmark_python(name, builder, r_values)
    return benchmark_cython(name, cython_symmetrical, r_values)


r_values = np.linspace(R_MIN, R_MAX, R_COUNT)
n_builds = len(r_values) * ROUNDS

def main():
    print(
        f"r=[{R_MIN}, {R_MAX}], r_count={R_COUNT:,}, rounds={ROUNDS:,}, "
        f"builds/repeat={n_builds:,}, repeats={REPEATS}"
    )
    print(
        f"mass_threshold={MASS_THRESHOLD}, start_k={START_K}, "
        f"distribution_scale={DISTRIBUTION_SCALE}"
    )
    print()

    results = [benchmark(*case, r_values) for case in CASES]
    best_seconds = min(result["seconds"] for result in results)

    print(
        f"{'case':24} {'seconds':>9} {'builds/s':>11} "
        f"{'us/build':>10} {'x best':>8} {'outcomes':>9} {'prob sum':>9}"
    )
    print("-" * 92)

    for result in sorted(results, key=lambda item: item["seconds"]):
        print(
            f"{result['name']:24} "
            f"{result['seconds']:9.4f} "
            f"{result['builds_per_second']:11,.2f} "
            f"{result['us_per_build']:10.2f} "
            f"{result['seconds'] / best_seconds:8.2f} "
            f"{result['avg_outcomes']:9.2f} "
            f"{result['avg_prob_sum']:9.6f}"
        )

    print("-" * 92)
    print(f"Python asym/sym ratio: {results[1]['seconds'] / results[0]['seconds']:.2f}x")
    print(f"Cython asym/sym ratio: {results[3]['seconds'] / results[2]['seconds']:.2f}x")
    print(f"Symmetrical python/cython ratio: {results[0]['seconds'] / results[2]['seconds']:.2f}x")
    print(f"Asymmetrical python/cython ratio: {results[1]['seconds'] / results[3]['seconds']:.2f}x")

if __name__ == "__main__":
    main()
