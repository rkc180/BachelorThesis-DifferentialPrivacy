import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Testing.automatic.grid_params import (
    DIR_BOTH,
    DISTRIBUTION_SCALE,
    MASS_THRESHOLD,
    MAX_BITS_KY,
    R_GRID,
    R_MAX,
    R_MIN,
    R_NUM,
    START_K,
)
from cythonImp.buildDiscreteGaussian import (
    build_discrete_gaussian_symmetrical as cython_build_discrete_gaussian,
)
from cythonImp.knuthYao import get_rows_by_col as cython_rows_by_col
from cythonImp.speedBench import build_discrete_gaussian_rows_many as cython_continuous_rows_many
from cythonImp.speedBench import quantized_cache_lookup_many
from pythonImp.buildDiscreteGaussian import (
    build_discrete_gaussian_symmetrical as python_build_discrete_gaussian,
)
from pythonImp.knuthYao import get_rows_by_col as python_rows_by_col


BUILD_ROUNDS = 10
LOOKUP_ROUNDS = 100
REPEATS = 3

CASES = [
    ("python", python_build_discrete_gaussian, python_rows_by_col, None),
    ("cython", cython_build_discrete_gaussian, cython_rows_by_col, cython_continuous_rows_many),
]

MIN_CACHE_KEY = int(R_MIN * R_GRID)
MAX_CACHE_KEY = int(R_MAX * R_GRID)


def median(times):
    times.sort()
    return times[len(times) // 2]


def quantize_r(r):
    if r < 0:
        return np.ceil(r * R_GRID) / R_GRID
    return np.floor(r * R_GRID) / R_GRID


def cache_key(r_quantized):
    return int(round(r_quantized * R_GRID)) - MIN_CACHE_KEY


def build_sampling_table(builder, rows_builder, r):
    outcomes, probabilities, k_max = builder(
        r=r,
        mass_threshold=MASS_THRESHOLD,
        start_k=START_K,
        direction=DIR_BOTH,
        distribution_scale=DISTRIBUTION_SCALE,
    )
    rows_by_col = rows_builder(np.asarray(probabilities, dtype=np.float64), MAX_BITS_KY)
    return outcomes, rows_by_col, k_max


def build_quantized_cache(builder, rows_builder):
    cache = []

    for key in range(MIN_CACHE_KEY, MAX_CACHE_KEY + 1):
        r_quantized = key / R_GRID
        cache.append(build_sampling_table(builder, rows_builder, r_quantized))

    return cache


def benchmark_continuous(case_name, builder, rows_builder, continuous_many, r_values):
    times = []
    total_tables = len(r_values) * BUILD_ROUNDS
    avg_outcomes = 0.0

    for _ in range(REPEATS):
        start = time.perf_counter()
        if continuous_many is None:
            total_outcomes = 0
            for _ in range(BUILD_ROUNDS):
                for r in r_values:
                    outcomes, _, _ = build_sampling_table(builder, rows_builder, float(r))
                    total_outcomes += len(outcomes)
        else:
            total_outcomes, _, _ = continuous_many(
                np.asarray(r_values, dtype=np.float64),
                BUILD_ROUNDS,
                MASS_THRESHOLD,
                START_K,
                DIR_BOTH,
                DISTRIBUTION_SCALE,
                MAX_BITS_KY,
                True,
            )
        seconds = time.perf_counter() - start

        times.append(seconds)
        avg_outcomes = total_outcomes / total_tables

    seconds = median(times)
    return {
        "name": f"{case_name} continuous build+rows",
        "case": case_name,
        "seconds": seconds,
        "tables_per_second": total_tables / seconds,
        "us_per_table": seconds * 1e6 / total_tables,
        "avg_outcomes": avg_outcomes,
    }


def benchmark_quantized_lookup(case_name, r_values, cache):
    times = []
    total_lookups = len(r_values) * LOOKUP_ROUNDS
    avg_outcomes = 0.0

    for _ in range(REPEATS):
        start = time.perf_counter()
        if case_name == "cython":
            total_outcomes = quantized_cache_lookup_many(
                np.asarray(r_values, dtype=np.float64),
                cache,
                LOOKUP_ROUNDS,
                R_GRID,
                MIN_CACHE_KEY,
            )
        else:
            total_outcomes = 0
            for _ in range(LOOKUP_ROUNDS):
                for r in r_values:
                    r_quantized = quantize_r(float(r))
                    outcomes, _, _ = cache[cache_key(r_quantized)]
                    total_outcomes += len(outcomes)
        seconds = time.perf_counter() - start

        times.append(seconds)
        avg_outcomes = total_outcomes / total_lookups

    seconds = median(times)
    return {
        "name": f"{case_name} quantized lookup",
        "case": case_name,
        "seconds": seconds,
        "tables_per_second": total_lookups / seconds,
        "us_per_table": seconds * 1e6 / total_lookups,
        "avg_outcomes": avg_outcomes,
    }


def benchmark_quantized_amortized(case_name, builder, rows_builder, r_values):
    times = []
    total_lookups = len(r_values) * LOOKUP_ROUNDS
    avg_outcomes = 0.0
    avg_cache_size = 0.0

    for _ in range(REPEATS):
        start = time.perf_counter()
        cache = build_quantized_cache(builder, rows_builder)
        if case_name == "cython":
            total_outcomes = quantized_cache_lookup_many(
                np.asarray(r_values, dtype=np.float64),
                cache,
                LOOKUP_ROUNDS,
                R_GRID,
                MIN_CACHE_KEY,
            )
        else:
            total_outcomes = 0
            for _ in range(LOOKUP_ROUNDS):
                for r in r_values:
                    r_quantized = quantize_r(float(r))
                    outcomes, _, _ = cache[cache_key(r_quantized)]
                    total_outcomes += len(outcomes)
        seconds = time.perf_counter() - start

        times.append(seconds)
        avg_outcomes = total_outcomes / total_lookups
        avg_cache_size = len(cache)

    seconds = median(times)
    return {
        "name": f"{case_name} quantized incl build",
        "case": case_name,
        "seconds": seconds,
        "tables_per_second": total_lookups / seconds,
        "us_per_table": seconds * 1e6 / total_lookups,
        "avg_outcomes": avg_outcomes,
        "cache_size": avg_cache_size,
    }


def benchmark_cache_build(case_name, builder, rows_builder):
    times = []
    cache_size = 0
    avg_outcomes = 0.0

    for _ in range(REPEATS):
        start = time.perf_counter()
        cache = build_quantized_cache(builder, rows_builder)
        seconds = time.perf_counter() - start

        times.append(seconds)
        cache_size = len(cache)
        avg_outcomes = sum(len(table[0]) for table in cache) / cache_size

    seconds = median(times)
    return {
        "name": f"{case_name} cache build",
        "case": case_name,
        "seconds": seconds,
        "tables_per_second": cache_size / seconds,
        "us_per_table": seconds * 1e6 / cache_size,
        "avg_outcomes": avg_outcomes,
        "cache_size": cache_size,
    }


def print_cache_build(results):
    print(f"{'cache build':22} {'seconds':>9} {'tables/s':>13} {'us/table':>10} {'outcomes':>9} {'cache':>7}")
    print("-" * 76)
    for result in sorted(results, key=lambda item: item["seconds"]):
        print(
            f"{result['name']:22} "
            f"{result['seconds']:9.4f} "
            f"{result['tables_per_second']:13,.1f} "
            f"{result['us_per_table']:10.2f} "
            f"{result['avg_outcomes']:9.2f} "
            f"{result['cache_size']:7}"
        )
    print("-" * 76)
    print(
        f"cache size is {results[0]['cache_size']:,} quantized tables "
        f"for R_GRID={R_GRID}"
    )
    print()


def print_results(results):
    best_us = min(result["us_per_table"] for result in results)

    print(
        f"{'case':34} {'seconds':>9} {'ops/s':>13} "
        f"{'us/op':>10} {'x best':>8} {'outcomes':>9}"
    )
    print("-" * 92)

    for result in sorted(results, key=lambda item: item["seconds"]):
        print(
            f"{result['name']:34} "
            f"{result['seconds']:9.4f} "
            f"{result['tables_per_second']:13,.1f} "
            f"{result['us_per_table']:10.2f} "
            f"{result['us_per_table'] / best_us:8.2f} "
            f"{result['avg_outcomes']:9.2f}"
        )

    print("-" * 92)


def print_speedups(results):
    by_name = {result["name"]: result for result in results}

    for case_name, _, _, _ in CASES:
        continuous = by_name[f"{case_name} continuous build+rows"]
        lookup = by_name[f"{case_name} quantized lookup"]
        amortized = by_name[f"{case_name} quantized incl build"]

        print(
            f"{case_name.capitalize()} quantized lookup speedup compared to continuous: "
            f"{continuous['us_per_table'] / lookup['us_per_table']:.2f}x"
        )
        print(
            f"{case_name.capitalize()} quantized lookup speedup including one cache build: "
            f"{continuous['us_per_table'] / amortized['us_per_table']:.2f}x"
        )

    print(
        "Continuous build python/cython ratio: "
        f"{by_name['python continuous build+rows']['us_per_table'] / by_name['cython continuous build+rows']['us_per_table']:.2f}x"
    )
    print(
        "Quantized lookup python/cython ratio: "
        f"{by_name['python quantized lookup']['us_per_table'] / by_name['cython quantized lookup']['us_per_table']:.2f}x"
    )


def main():
    r_values = np.linspace(R_MIN, R_MAX, R_NUM)
    total_tables = len(r_values) * BUILD_ROUNDS
    total_lookups = len(r_values) * LOOKUP_ROUNDS

    print(
        f"r=[{R_MIN}, {R_MAX}], r_count={len(r_values):,}, "
        f"build_rounds={BUILD_ROUNDS:,}, lookup_rounds={LOOKUP_ROUNDS:,}, "
        f"tables/repeat={total_tables:,}, lookups/repeat={total_lookups:,}, "
        f"repeats={REPEATS}"
    )
    print(
        f"R_GRID={R_GRID}, mass_threshold={MASS_THRESHOLD}, "
        f"distribution_scale={DISTRIBUTION_SCALE}, max_bits={MAX_BITS_KY}"
    )

    cache_build_results = []
    results = []

    for case_name, builder, rows_builder, continuous_many in CASES:
        cache_build = benchmark_cache_build(case_name, builder, rows_builder)
        cache = build_quantized_cache(builder, rows_builder)
        continuous = benchmark_continuous(case_name, builder, rows_builder, continuous_many, r_values)
        lookup = benchmark_quantized_lookup(case_name, r_values, cache)
        amortized = benchmark_quantized_amortized(case_name, builder, rows_builder, r_values)

        cache_build_results.append(cache_build)
        results.extend([continuous, lookup, amortized])

    print_cache_build(cache_build_results)
    print_results(results)
    print_speedups(results)


if __name__ == "__main__":
    main()
