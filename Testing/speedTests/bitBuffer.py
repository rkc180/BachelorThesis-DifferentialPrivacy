import time

import torchcsprng as csprng


from cythonImp.BitStream import BitBuffer as CythonBitBuffer
from cythonImp.BitStream import UnpackedBitBuffer as CythonUnpackedBitBuffer
from pythonImp.BitBuffer import BitBuffer as PythonBitBuffer
from pythonImp.BitBuffer import UnpackedBitBuffer as PythonUnpackedBitBuffer


N_BITS = 10_000_000
WARMUP_BITS = 100_000
WORDS_PER_BATCH = 1 << 12
REPEATS = 3
USE_GPU = False
REFILL_TARGET_WORDS = 1 << 20
MAX_REFILLS_PER_REPEAT = 1_000


CASES = [
    ("python BitBuffer", PythonBitBuffer, "next_bit", "_refill"),
    ("python UnpackedBitBuffer", PythonUnpackedBitBuffer, "next_bit", "_refill"),
    ("cython BitBuffer", CythonBitBuffer, "py_next_bit", "py_refill"),
    ("cython UnpackedBitBuffer", CythonUnpackedBitBuffer, "py_next_bit", "py_refill"),
]


def consume_bits(next_bit, n_bits):
    ones = 0
    for _ in range(n_bits):
        ones += next_bit()
    return ones


def median(times):
    times.sort()
    return times[len(times) // 2]


def refill_calls_per_repeat():
    return max(1, min(MAX_REFILLS_PER_REPEAT, REFILL_TARGET_WORDS // WORDS_PER_BATCH))


def benchmark_refill(buffer_class, refill_name):
    times = []
    n_refills = refill_calls_per_repeat()

    for _ in range(REPEATS):
        generator = csprng.create_random_device_generator("/dev/urandom")
        bit_buffer = buffer_class(
            generator,
            words_per_batch=WORDS_PER_BATCH,
            use_gpu=USE_GPU,
        )
        refill = getattr(bit_buffer, refill_name)

        start = time.perf_counter()
        for _ in range(n_refills):
            refill()
        seconds = time.perf_counter() - start

        times.append(seconds)

    median_seconds = median(times)

    return {
        "refills": n_refills,
        "refill_seconds": median_seconds,
        "us_per_refill": median_seconds * 1e6 / n_refills,
        "us_per_word": median_seconds * 1e6 / (n_refills * WORDS_PER_BATCH),
    }


def benchmark(name, buffer_class, next_bit_name, refill_name):
    times = []
    ones_counts = []

    for _ in range(REPEATS):
        generator = csprng.create_random_device_generator("/dev/urandom")
        bit_buffer = buffer_class(
            generator,
            words_per_batch=WORDS_PER_BATCH,
            use_gpu=USE_GPU,
        )
        next_bit = getattr(bit_buffer, next_bit_name)

        consume_bits(next_bit, WARMUP_BITS)

        start = time.perf_counter()
        ones = consume_bits(next_bit, N_BITS)
        seconds = time.perf_counter() - start

        times.append(seconds)
        ones_counts.append(ones)

    median_seconds = median(times)
    mean_bit = sum(ones_counts) / (len(ones_counts) * N_BITS)
    refill_result = benchmark_refill(buffer_class, refill_name)

    return {
        "name": name,
        "seconds": median_seconds,
        "mbits_per_second": N_BITS / median_seconds / 1e6,
        "ns_per_bit": median_seconds * 1e9 / N_BITS,
        "mean_bit": mean_bit,
        **refill_result,
    }

def main():
    print(
        f"bits={N_BITS:,}, warmup={WARMUP_BITS:,}, "
        f"words_per_batch={WORDS_PER_BATCH:,}, repeats={REPEATS}, "
        f"refills/repeat={refill_calls_per_repeat():,}"
    )
    print()

    results = [benchmark(*case) for case in CASES]
    best_seconds = min(result["seconds"] for result in results)

    print(f"{'case':28} {'seconds':>9} {'Mbit/s':>10} {'ns/bit':>10} {'x best':>8} {'mean':>8}")
    print("-" * 80)

    for result in sorted(results, key=lambda item: item["seconds"]):
        print(
            f"{result['name']:28} "
            f"{result['seconds']:9.4f} "
            f"{result['mbits_per_second']:10.2f} "
            f"{result['ns_per_bit']:10.2f} "
            f"{result['seconds'] / best_seconds:8.2f} "
            f"{result['mean_bit']:8.4f}"
        )

    print("-" * 80)
    print(f"{'case':28} {'refill sec':>11} {'us/refill':>11} {'us/word':>10}")
    print("-" * 80)

    for result in sorted(results, key=lambda item: item["us_per_refill"]):
        print(
            f"{result['name']:28} "
            f"{result['refill_seconds']:11.4f} "
            f"{result['us_per_refill']:11.2f} "
            f"{result['us_per_word']:10.4f}"
        )

    print("-" * 80)
    print(f"Cython packed/unpacked next-bit ratio: {results[2]['seconds'] / results[3]['seconds']:.2f}x")
    print(f"Python packed/unpacked next-bit ratio: {results[0]['seconds'] / results[1]['seconds']:.2f}x")
    print(f"Cython packed/unpacked refill ratio: {results[2]['us_per_refill'] / results[3]['us_per_refill']:.2f}x")
    print(f"Python packed/unpacked refill ratio: {results[0]['us_per_refill'] / results[1]['us_per_refill']:.2f}x")

if __name__ == "__main__":
    main()
