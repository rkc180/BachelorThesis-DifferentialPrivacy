import torch
# from BitBuffer import BitBuffer, UnpackedBitBuffer
import torchcsprng as csprng
import time
import numpy as np

def build_probability_matrix(probs: torch.tensor, max_bits = 64):
    n = probs.shape[0]
    matrix = torch.zeros((max_bits, n), dtype=torch.int8)

    p = probs.clone()
    
    for j in range(max_bits):
        p *= 2
        bits = torch.floor(p)
        matrix[j] = bits.to(torch.int8)
        p -= bits

    return matrix

nonzero_rows_cache = {}
def _get_nonzero_rows_by_col(probability_matrix: torch.tensor):
    # Use caching to avoid recomputing nonzero rows for the same probability matrix
    cache_key = id(probability_matrix)
    cache_signature = (
        probability_matrix.data_ptr(),
        tuple(probability_matrix.shape),
        str(probability_matrix.device),
    )
    cached = nonzero_rows_cache.get(cache_key)
    if cached is not None:
        cached_signature, cached_rows = cached
        if cached_signature == cache_signature:
            return cached_rows 

    cols = probability_matrix.shape[0]
    rows_by_col = []
    for col in range(cols):
        rows = torch.nonzero(probability_matrix[col], as_tuple=True)[0].tolist()
        rows.reverse()
        rows_by_col.append(tuple(rows))

    rows_by_col = tuple(rows_by_col)
    nonzero_rows_cache[cache_key] = (cache_signature, rows_by_col)
    return rows_by_col

def knuth_yao_redraw1(bit_buffer, probability_matrix: torch.tensor):
    rows_by_col = _get_nonzero_rows_by_col(probability_matrix)
    next_bit = bit_buffer.next_bit

    while True:
        d = 0

        for rows in rows_by_col:
            d = (d << 1) + next_bit()

            for row in rows:
                d -= 1
                if d < 0:
                    return row
                
def knuth_yao_redraw2(bit_buffer, probability_matrix: torch.tensor):
    rows_by_col = _get_nonzero_rows_by_col(probability_matrix)
    next_bit = bit_buffer.next_bit

    while True:
        d = 0 
        
        for rows in rows_by_col:
            d = (d << 1) | next_bit()

            m = len(rows)
            if d < m:
                return rows[d]
            d -= m


def get_rows_by_col_no_cache(probabilities, max_bits=64, scale_bits=20, decimals=10):  
    probs_np = np.asarray(probabilities, dtype=np.float64)

    p = probs_np.copy()
    rows_by_col = []

    for _ in range(max_bits):
        p *= 2.0
        bits = p.astype(np.int8)
        p -= bits

        rows = tuple(np.flatnonzero(bits)[::-1].tolist())

        rows_by_col.append(rows)
        # rows_by_col.append((rows, len(rows))) # Store length together to avoid len() call later

        # rows_by_col.append(memoryview(rows))
        # or memoryview(rows), but tuple is often faster for tiny arrays

    rows_by_col = tuple(rows_by_col)
    return rows_by_col


    # Integer quantization of probabilities to avoid floating-point issues and improve caching
    # total = probs_np.sum()
    # probs_np = probs_np / total

    # scale = 1 << scale_bits
    # probs_int = np.rint(probs_np * scale).astype(np.int64)
    # # diff = scale - probs_int.sum()
    # # if len(probs_int) > 0:
    # #     probs_int[np.argmax(probs_int)] += diff
    # # Cache by values, so different tensors with the same probabilities will hit the cache
    # cache_key = (probs_int.tobytes())

    # # # Rounding probabilities to a fixed number of decimals to mitigate floating-point precision issues in the cache key
    # # # Optional, but useful if sums are slightly off from 1.0
    # # # total = probs_np.sum()
    # # # probs_np = probs_np / total
    # # # Remove tiny floating-point differences
    # # probs_np = np.round(probs_np, decimals=decimals)
    # # # Minimum cache key if max_bits and decimals are fixed:
    # # cache_key = probs_np.tobytes()

    # cached = rows_by_col_cache.get(cache_key)
    # if cached is not None:
    #     # torch.set_printoptions(precision=12)
    #     # print("Cache hit for probabilities:", probabilities)
    #     return cached

    # Cache miss so compute it and store in cache
# rows_by_col_cache = {}
def get_rows_by_col_old(probabilities, max_bits=32):  
    probs_np = np.asarray(probabilities, dtype=np.float64)



    p = probs_np.copy() # Maybe change later
    rows_by_col = []

    for _ in range(max_bits):
        p *= 2.0
        bits = p.astype(np.int8)
        p -= bits

        rows = tuple(np.flatnonzero(bits)[::-1].tolist()) # Rækkerne i denne kolonne hvor bit er 1, i omvendt rækkefølge (så den største række kommer først)

        rows_by_col.append(rows)
        # rows_by_col.append((rows, len(rows))) # Store length together to avoid len() call later. Rememeber to change the redraw code to unpack this tuple if you do this optimization!

        # rows_by_col.append(memoryview(rows))
        # or memoryview(rows), but tuple is often faster for tiny arrays

    rows_by_col = tuple(rows_by_col)
    # rows_by_col_cache[cache_key] = rows_by_col
    return rows_by_col

def get_rows_by_col(probabilities, max_bits=32):  
    probs = np.asarray(probabilities, dtype=np.float64)
    # probs = np.maximum(probs, 0.0)
    # probs = probs / probs.sum()

    Q = 1 << max_bits

    raw = probs * Q
    weights = np.floor(raw).astype(np.int64)

    missing = Q - int(weights.sum())
    remainders = raw - weights

    # Give the missing integer units to the largest remainders.
    order = np.argsort(remainders)[::-1]
    weights[order[:missing]] += 1


    rows_by_col = []
    for col in range(max_bits):
        shift = max_bits - 1 - col
        bits = (weights >> shift) & 1
        rows = tuple(np.flatnonzero(bits)[::-1].tolist())
        rows_by_col.append(rows)
        

    rows_by_col = tuple(rows_by_col)
    # rows_by_col_cache[cache_key] = rows_by_col
    return rows_by_col


def knuth_yao_redraw_fast(bit_buffer, rows_by_col): # Faster than redraw_fast_inlined if called only a few times
    next_bit = bit_buffer.next_bit

    while True:
        d = 0

        for rows in rows_by_col:
            d = (d << 1) | next_bit()

            m = len(rows)
            if d < m:
                return rows[d]

            d -= m


def knuth_yao_redraw_fast_inlined(bit_buffer, rows_by_col): # Faster than redraw_fast if called many times
    bits = bit_buffer.bits
    bit_idx = bit_buffer.bit_idx
    num_bits = bit_buffer.num_bits
    refill = bit_buffer._refill

    # Evt træk 3 eller 4 bits ad gangen for at reducere overhead
    # Evt brug original bit buffer herinde og test om det er hurtigere
    first_iter = True

    while True:
        if not first_iter:
            print("Starting new while True loop iteration")
        first_iter = False
        d = 0

        for row in rows_by_col: 
            if bit_idx >= num_bits:
                refill()
                bits = bit_buffer.bits
                bit_idx = bit_buffer.bit_idx
                num_bits = bit_buffer.num_bits

            bit = bits[bit_idx]
            bit_idx += 1

            d = (d << 1) | bit

            m = len(row)
            if d < m:
                bit_buffer.bit_idx = bit_idx
                return row[d]

            d -= m

def knuth_yao_redraw_fast_inlined_old(bit_buffer, rows_by_col): # Faster than redraw_fast if called many times
    bits = bit_buffer.bits
    bit_idx = bit_buffer.bit_idx
    num_bits = bit_buffer.num_bits
    refill = bit_buffer._refill

    # Evt træk 3 eller 4 bits ad gangen for at reducere overhead
    # Evt brug original bit buffer herinde og test om det er hurtigere

    while True:
        d = 0

        for row in rows_by_col: 
            if bit_idx >= num_bits:
                refill()
                bits = bit_buffer.bits
                bit_idx = bit_buffer.bit_idx
                num_bits = bit_buffer.num_bits

            bit = bits[bit_idx]
            bit_idx += 1

            d = (d << 1) | bit

            m = len(row)
            if d < m:
                bit_buffer.bit_idx = bit_idx
                return row[d]

            d -= m

# This is the original version of knuth_yao_redraw, included for benchmarking against the optimized versions above
def knuth_yao_redraw(bit_buffer, probability_matrix: torch.tensor):
    cols = probability_matrix.shape[0]
    rows = probability_matrix.shape[1]
    r = 0
    d = 0.0

    while True:
        d = 0

        for col in range(cols):
            r = bit_buffer.next_bit()
            d = 2 * d + r

            for row in range(rows - 1, -1, -1):
                d -= probability_matrix[col, row]
                if d < 0:
                    return row
                

def generate_mixed_probs(
    num_groups=10,
    variants_per_group=5,
    n=4,
    noise_scale=1e-10,
    seed=42
):
    torch.manual_seed(seed)

    probs_list = []

    for _ in range(num_groups):
        # A genuinely different base distribution
        base = torch.rand(n, dtype=torch.float64)
        base = base / base.sum()

        for _ in range(variants_per_group):
            # Almost-the-same version of that base
            noise = torch.randn(n, dtype=torch.float64) * noise_scale
            p = base + noise

            # Keep valid probabilities
            p = torch.clamp(p, min=0)
            p = p / p.sum()

            probs_list.append(p)

    return probs_list

def benchmark_old_vs_new(probs_list, max_bits=64, scale_bits=20):
    global rows_by_col_cache

    # -------------------------
    # Old method
    # -------------------------
    start = time.perf_counter()

    for probs in probs_list:
        build_probability_matrix(probs, max_bits=max_bits)

    time_old = time.perf_counter() - start

    # -------------------------
    # New method, first pass
    # Some cache misses, some hits
    # -------------------------
    rows_by_col_cache.clear()

    start = time.perf_counter()

    for probs in probs_list:
        get_rows_by_col(
            probs,
            max_bits=max_bits,
            scale_bits=scale_bits
        )

    time_new_first = time.perf_counter() - start
    cache_size_first = len(rows_by_col_cache)

    # -------------------------
    # New method, second pass
    # Should be mostly/all cache hits
    # -------------------------
    start = time.perf_counter()

    for probs in probs_list:
        get_rows_by_col(
            probs,
            max_bits=max_bits,
            scale_bits=scale_bits
        )

    time_new_second = time.perf_counter() - start
    cache_size_second = len(rows_by_col_cache)

    print("Number of probability arrays:", len(probs_list))
    print("Cache size:", cache_size_second)
    print()

    print("Old build_probability_matrix time:", time_old)
    print("New get_rows_by_col first pass:", time_new_first)
    print("New get_rows_by_col second pass:", time_new_second)
    print()

    print("Speedup old / new first pass:", time_old / time_new_first)
    print("Speedup old / new second pass:", time_old / time_new_second)

# if __name__ == "__main__":

#     # probs_list = generate_mixed_probs(
#     # num_groups=10,
#     # variants_per_group=5,
#     # n=4,
#     # noise_scale=1e-10,
#     # seed=42
#     # )

#     # benchmark_old_vs_new(probs_list, max_bits=64, scale_bits=20)


#     probs = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
#     seed = 42
#     probability_matrix = build_probability_matrix(probs, max_bits=64)

#     optimized_rows_by_col = get_rows_by_col(probs)

#     gen_a = csprng.create_mt19937_generator(seed)
#     gen_b = csprng.create_mt19937_generator(seed)
#     gen_c = csprng.create_mt19937_generator(seed)
#     gen_d = csprng.create_mt19937_generator(seed)
#     gen_e = csprng.create_mt19937_generator(seed)

#     buf_a = UnpackedBitBuffer(generator=gen_a, words_per_batch=1 << 10)
#     buf_b = UnpackedBitBuffer(generator=gen_b, words_per_batch=1 << 10)
#     buf_c = UnpackedBitBuffer(generator=gen_c, words_per_batch=1 << 10)
#     buf_d = UnpackedBitBuffer(generator=gen_d, words_per_batch=1 << 10)
#     buf_e = UnpackedBitBuffer(generator=gen_e, words_per_batch=1 << 10)

#     rows_by_col_cache.clear()
#     import time
#     n = 10_000
#     start = time.perf_counter()
#     for _ in range(n):
#         sample_redraw = knuth_yao_redraw(buf_a, probability_matrix)
#     time_redraw = time.perf_counter() - start
    
#     start = time.perf_counter()
#     for _ in range(n):
#         sample_redraw1 = knuth_yao_redraw1(buf_b, probability_matrix)
#     time_redraw1 = time.perf_counter() - start

#     start = time.perf_counter()
#     for _ in range(n):
#         sample_redraw2 = knuth_yao_redraw2(buf_c, probability_matrix)
#     time_redraw2 = time.perf_counter() - start

#     start = time.perf_counter()
#     for _ in range(n):
#         sample_fast = knuth_yao_redraw_fast(buf_d, optimized_rows_by_col)
#     time_fast = time.perf_counter() - start

#     start = time.perf_counter()
#     for _ in range(n):
#         sample_fast_inlined = knuth_yao_redraw_fast_inlined(buf_e, optimized_rows_by_col)
#     time_fast_inlined = time.perf_counter() - start

#     # print(f"knuth_yao_redraw time: {time_redraw:.6f}s")
#     # print(f"knuth_yao_redraw1 time: {time_redraw1:.6f}s")
#     # print(f"knuth_yao_redraw2 time: {time_redraw2:.6f}s")
#     # print(f"knuth_yao_redraw_fast time: {time_fast:.6f}s")
#     # print(f"knuth_yao_redraw_fast_inlined time: {time_fast_inlined:.6f}s")
#     # print("Speedup is redraw1 over redraw:", time_redraw / time_redraw1)
#     # print("Speedup is redraw2 over redraw:", time_redraw / time_redraw2)
#     # print("Speedup is fast  over redraw:", time_redraw / time_fast)
#     # print("Speedup is fast_inlined  over redraw:", time_redraw / time_fast_inlined)

#     print("All methods produce the same sample:", sample_redraw == sample_redraw1 == sample_redraw2 == sample_fast == sample_fast_inlined)

#     print(f"{'Method':<36} {'Time':>12} {'Speedup vs redraw':>20}")
#     print("-" * 70)
#     print(f"{'knuth_yao_redraw':<36} {time_redraw:>12.6f}s {1.0:>20.2f}x")
#     print(f"{'knuth_yao_redraw1':<36} {time_redraw1:>12.6f}s {time_redraw / time_redraw1:>20.2f}x")
#     print(f"{'knuth_yao_redraw2':<36} {time_redraw2:>12.6f}s {time_redraw / time_redraw2:>20.2f}x")
#     print(f"{'knuth_yao_redraw_fast':<36} {time_fast:>12.6f}s {time_redraw / time_fast:>20.2f}x")
#     print(f"{'knuth_yao_redraw_fast_inlined':<36} {time_fast_inlined:>12.6f}s {time_redraw / time_fast_inlined:>20.2f}x")

#     rows_by_col_cache.clear()

#     start = time.perf_counter()
#     for _ in range(10000):
#         rows = get_rows_by_col(probs)
#     time_cached = time.perf_counter() - start

#     print(f"\nget_rows_by_col with caching time: {time_cached:.6f}s (should be very fast due to cache hits)")

#     start = time.perf_counter()
#     for _ in range(10000):
#         rows = get_rows_by_col_no_cache(probs)
#     time_no_cached = time.perf_counter() - start

#     print(f"get_rows_by_col without caching time: {time_no_cached:.6f}s (should be slower due to recomputation)")
#     print(f"Speedup of cached vs no cache: {time_no_cached / time_cached:.2f}x")
