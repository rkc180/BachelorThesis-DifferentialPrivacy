import math
import sys
import time
from pathlib import Path

import numpy as np
import torchcsprng as csprng


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cythonImp.BitStream import BitBuffer as CythonBitBuffer
from cythonImp.buildDiscreteGaussian import (
    build_discrete_gaussian_asymmetrical as cython_asymmetrical,
)
from cythonImp.buildDiscreteGaussian import (
    build_discrete_gaussian_symmetrical as cython_symmetrical,
)
from cythonImp.knuthYao import get_rows_by_col as cython_rows_by_col
from cythonImp.speedBench import knuth_yao_redraw_fast_resolve_tails_many
from pythonImp.BitBuffer import UnpackedBitBuffer as PythonBitBuffer
from pythonImp.buildDiscreteGaussian import DIRECTION_BOTH, DIRECTION_NEG, DIRECTION_POS
from pythonImp.buildDiscreteGaussian import (
    build_discrete_gaussian_asymmetrical as python_asymmetrical,
)
from pythonImp.buildDiscreteGaussian import (
    build_discrete_gaussian_symmetrical as python_symmetrical,
)
from pythonImp.knuthYao import get_rows_by_col as python_rows_by_col
from pythonImp.knuthYao import knuth_yao_redraw_fast_inlined as python_redraw_rows


N_SAMPLES_PER_R = 10_000
WARMUP_SAMPLES_PER_R = 250
REPEATS = 3
WORDS_PER_BATCH = 1 << 16
USE_GPU_BITBUFFER = False

#R_VALUES = (-0.5, -0.25, 0.0, 0.25, 0.5)
R_VALUES = np.linspace(-0.5, 0.5, 75)
MASS_THRESHOLD = 0.99 # For some mass thresholds it doesnt matter and for some it does, also depending on distribution scale
START_K = 0
DISTRIBUTION_SCALE = 1.0
MAX_BITS = 64


def median(times):
    times.sort()
    return times[len(times) // 2]


def make_bit_buffer(bit_buffer_class):
    return bit_buffer_class(
        csprng.create_random_device_generator("/dev/urandom"),
        words_per_batch=WORDS_PER_BATCH,
        use_gpu=USE_GPU_BITBUFFER,
    )


def make_stats(total, tail_hits, tail_tables_built=0, value_total=0.0):
    return {
        "total": total,
        "tail_hits": tail_hits,
        "tail_tables_built": tail_tables_built,
        "value_total": value_total,
    }


def build_table(builder, rows_builder, r):
    outcomes, probabilities, k_max = builder(
        r,
        mass_threshold=MASS_THRESHOLD,
        start_k=START_K,
        direction=DIRECTION_BOTH,
        distribution_scale=DISTRIBUTION_SCALE,
    )

    outcomes = np.asarray(outcomes, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    tail_indices = tuple(
        idx for idx, outcome in enumerate(outcomes) if math.isinf(float(outcome))
    )

    return {
        "r": r,
        "outcomes": outcomes,
        "rows_by_col": rows_builder(probabilities, MAX_BITS),
        "k_max": int(k_max),
        "tail_indices": tail_indices,
        "tail_probability": float(sum(probabilities[idx] for idx in tail_indices)),
        "n_outcomes": len(outcomes),
    }


CASES = [
    {
        "name": "python symmetrical",
        "builder": python_symmetrical,
        "rows_builder": python_rows_by_col,
        "bit_buffer_class": PythonBitBuffer,
        "is_cython": False,
        "is_symmetrical": True,
        "tables": tuple(build_table(python_symmetrical, python_rows_by_col, r) for r in R_VALUES),
    },
    {
        "name": "python asymmetrical",
        "builder": python_asymmetrical,
        "rows_builder": python_rows_by_col,
        "bit_buffer_class": PythonBitBuffer,
        "is_cython": False,
        "is_symmetrical": False,
        "tables": tuple(build_table(python_asymmetrical, python_rows_by_col, r) for r in R_VALUES),
    },
    {
        "name": "cython symmetrical",
        "builder": cython_symmetrical,
        "rows_builder": cython_rows_by_col,
        "bit_buffer_class": CythonBitBuffer,
        "is_cython": True,
        "is_symmetrical": True,
        "tables": tuple(build_table(cython_symmetrical, cython_rows_by_col, r) for r in R_VALUES),
    },
    {
        "name": "cython asymmetrical",
        "builder": cython_asymmetrical,
        "rows_builder": cython_rows_by_col,
        "bit_buffer_class": CythonBitBuffer,
        "is_cython": True,
        "is_symmetrical": False,
        "tables": tuple(build_table(cython_asymmetrical, cython_rows_by_col, r) for r in R_VALUES),
    },
]


def build_tail_table(case, r, start_k, direction):
    outcomes, probabilities, k_max = case["builder"](
        r,
        mass_threshold=MASS_THRESHOLD,
        start_k=start_k,
        direction=direction,
        distribution_scale=DISTRIBUTION_SCALE,
    )
    rows_by_col = case["rows_builder"](
        np.asarray(probabilities, dtype=np.float64),
        MAX_BITS,
    )
    return outcomes, rows_by_col, int(k_max)


def run_python_resolve_tails(case, bit_buffer, n_samples_per_r):
    total = 0
    tail_hits = 0
    tail_tables_built = 0
    value_total = 0.0

    for table in case["tables"]:
        for _ in range(n_samples_per_r):
            idx = python_redraw_rows(bit_buffer, table["rows_by_col"])
            total += idx
            sampled = float(table["outcomes"][idx])

            if not math.isinf(sampled):
                value_total += sampled
                continue

            tail_hits += 1
            direction = DIRECTION_POS if sampled > 0.0 else DIRECTION_NEG
            start_k = table["k_max"] + 1

            while True:
                outcomes, rows_by_col, k_max = build_tail_table(
                    case,
                    table["r"],
                    start_k,
                    direction,
                )
                tail_tables_built += 1

                idx = python_redraw_rows(bit_buffer, rows_by_col)
                total += idx
                sampled = float(outcomes[idx])

                if not math.isinf(sampled):
                    value_total += sampled
                    break

                direction = DIRECTION_POS if sampled > 0.0 else DIRECTION_NEG
                start_k = k_max + 1

    return make_stats(
        total,
        tail_hits,
        tail_tables_built,
        value_total,
    )


def run_cython_resolve_tails(case, bit_buffer, n_samples_per_r):
    total = 0
    tail_hits = 0
    tail_tables_built = 0
    value_total = 0.0

    for table in case["tables"]:
        result = knuth_yao_redraw_fast_resolve_tails_many(
            bit_buffer,
            table["outcomes"],
            table["rows_by_col"],
            table["r"],
            MASS_THRESHOLD,
            table["k_max"],
            DISTRIBUTION_SCALE,
            MAX_BITS,
            n_samples_per_r,
            case["is_symmetrical"],
        )

        total += result[0]
        tail_hits += result[1]
        tail_tables_built += result[2]
        value_total += result[4]

    return make_stats(
        total,
        tail_hits,
        tail_tables_built,
        value_total,
    )


def get_runner(case):
    return run_cython_resolve_tails if case["is_cython"] else run_python_resolve_tails


def benchmark(case):
    times = []
    stats = []
    runner = get_runner(case)

    if WARMUP_SAMPLES_PER_R:
        runner(case, make_bit_buffer(case["bit_buffer_class"]), WARMUP_SAMPLES_PER_R)

    for _ in range(REPEATS):
        bit_buffer = make_bit_buffer(case["bit_buffer_class"])

        start = time.perf_counter()
        sample_stats = runner(case, bit_buffer, N_SAMPLES_PER_R)
        seconds = time.perf_counter() - start
        sample_stats["bits_used"] = bit_buffer.get_bits_used()

        times.append(seconds)
        stats.append(sample_stats)

    total_samples = N_SAMPLES_PER_R * len(case["tables"])
    tail_hits = sum(item["tail_hits"] for item in stats) / len(stats)
    tail_tables_built = sum(item["tail_tables_built"] for item in stats) / len(stats)
    bits_used = sum(item["bits_used"] for item in stats) / len(stats)
    seconds = median(times)

    return {
        "name": case["name"],
        "seconds": seconds,
        "samples_per_second": total_samples / seconds,
        "us_per_sample": seconds * 1e6 / total_samples,
        "tail_rate": tail_hits / total_samples,
        "expected_tail_rate": avg_table_value(case, "tail_probability"),
        "tail_tables_per_sample": tail_tables_built / total_samples,
        "bits_per_sample": bits_used / total_samples,
        "avg_outcomes": avg_table_value(case, "n_outcomes"),
        "checksum": sum(item["total"] + item["value_total"] for item in stats),
    }


def avg_table_value(case, key):
    return sum(table[key] for table in case["tables"]) / len(case["tables"])


def print_results(title, results):
    best_seconds = min(result["seconds"] for result in results)

    print(title)
    print(
        f"{'case':24} {'seconds':>9} {'samples/s':>13} "
        f"{'us/sample':>11} {'x best':>8} {'root tail %':>9} {'exp root tail %':>12} "
        f"{'tail builds %':>13} {'bits/sample':>12} {'mean outcomes':>13}"
    )
    print("-" * 134)

    for result in sorted(results, key=lambda item: item["seconds"]):
        print(
            f"{result['name']:24} "
            f"{result['seconds']:9.4f} "
            f"{result['samples_per_second']:13,.1f} "
            f"{result['us_per_sample']:11.2f} "
            f"{result['seconds'] / best_seconds:8.2f} "
            f"{100.0 * result['tail_rate']:9.3f} "
            f"{100.0 * result['expected_tail_rate']:12.3f} "
            f"{100.0 * result['tail_tables_per_sample']:13.3f} "
            f"{result['bits_per_sample']:12.2f} "
            f"{result['avg_outcomes']:13.2f}"
        )

    print("-" * 134)
    print()


def print_ratios(results):
    by_name = {result["name"]: result for result in results}
    print(
        "Python asym/sym ratio: "
        f"{by_name['python asymmetrical']['seconds'] / by_name['python symmetrical']['seconds']:.2f}x"
    )
    print(
        "Cython asym/sym ratio: "
        f"{by_name['cython asymmetrical']['seconds'] / by_name['cython symmetrical']['seconds']:.2f}x"
    )
    print(
        "Symmetrical python/cython ratio: "
        f"{by_name['python symmetrical']['seconds'] / by_name['cython symmetrical']['seconds']:.2f}x"
    )
    print(
        "Asymmetrical python/cython ratio: "
        f"{by_name['python asymmetrical']['seconds'] / by_name['cython asymmetrical']['seconds']:.2f}x"
    )
    print()


def main():
    total_samples = N_SAMPLES_PER_R * len(R_VALUES)

    print(
        f"amount of r-values={len(R_VALUES)}, samples/repeat={total_samples:,}, "
        f"warmup/r={WARMUP_SAMPLES_PER_R:,}, repeats={REPEATS}"
    )
    print(
        f"mass_threshold={MASS_THRESHOLD}, distribution_scale={DISTRIBUTION_SCALE}, "
        f"max_bits={MAX_BITS}, words_per_batch={WORDS_PER_BATCH:,}"
    )
    print()

    tail_results = [benchmark(case) for case in CASES]
    print_results(
        "Resolve tails (build next tail table on each tail draw)",
        tail_results,
    )
    print_ratios(tail_results)


if __name__ == "__main__":
    main()
