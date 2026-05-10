from buildDiscreteGaussian import build_discrete_gaussian_symmetrical, DIRECTION_BOTH, DIRECTION_NEG, DIRECTION_POS, INF
from knuthYao import get_rows_by_col, knuth_yao_redraw_fast_inlined
from BitBuffer import UnpackedBitBuffer
import math
import torchcsprng as csprng
import numpy as np
import time

# Constants from buildDiscreteGaussian.py


R_GRID = 2048
symmetric_cache = [None] * (2 * R_GRID + 1)

# symmetric_cache = {}
tail_cache = {}

def get_symmetric_cache_key(r):
    r_idx = int(r * R_GRID + 0.5)

    if r_idx < -R_GRID:
        r_idx = -R_GRID
    elif r_idx > R_GRID:
        r_idx = R_GRID

    return r_idx + R_GRID


def get_symmetric_sampling_table(r, cache_key, distribution_scale, mass_threshold):
    # cache_key = get_symmetric_cache_key(r)
    cached = symmetric_cache[cache_key]
    if cached is not None:
        return cached
    
    # Cache miss, need to build the table
    outcomes, probabilities, k_max = build_discrete_gaussian_symmetrical(
        r=r,
        start_k=0,
        direction=DIRECTION_BOTH,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold
    )

    P_matrix_nonzero = get_rows_by_col(probabilities)
    result = (outcomes, P_matrix_nonzero, k_max)
    symmetric_cache[cache_key] = result

    return result

def get_tail_sampling_table(r, start_k, direction, distribution_scale, mass_threshold):
    cache_key = (get_symmetric_cache_key(r), start_k, direction)
    cached = tail_cache.get(cache_key)
    if cached is not None:
        return cached
    
    # Cache miss, need to build the table
    outcomes, probabilities, k_max = build_discrete_gaussian_symmetrical(
        r=r,
        start_k=start_k,
        direction=direction,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold
    )

    P_matrix_nonzero = get_rows_by_col(probabilities)
    result = (outcomes, P_matrix_nonzero, k_max)
    tail_cache[cache_key] = result

    return result




# Now for the snapped functions
def finish_snapped_point_from_tail(m, gamma, alpha, r, distribution_scale, mass_threshold, start_direction, start_k, bitbuf):
    direction = start_direction
    k = start_k

    while True:
        outcomes, rows_by_col, k_max = get_tail_sampling_table(r=r, start_k=k, direction=direction, distribution_scale=distribution_scale, mass_threshold=mass_threshold)
        idx = knuth_yao_redraw_fast_inlined(bitbuf, rows_by_col)
        sampled_k = outcomes[idx]

        if sampled_k != INF and sampled_k != -INF:
            return (m + sampled_k + gamma) * alpha

        if sampled_k > 0:
            direction = DIRECTION_POS
        else:
            direction = DIRECTION_NEG

        k = k_max + 1



def sample_snapped_point_core(fx, alpha, inv_alpha, gamma, distribution_scale, mass_threshold, bitbuf):
    scaled_fx = fx * inv_alpha - gamma
    m = math.floor(scaled_fx + 0.5)
    r = scaled_fx - m

    cache_key = get_symmetric_cache_key(r)
    outcomes, rows_by_col, k_max = get_symmetric_sampling_table(r=r, cache_key=cache_key, distribution_scale=distribution_scale, mass_threshold=mass_threshold)
    idx = knuth_yao_redraw_fast_inlined(bitbuf, rows_by_col)
    sampled_k = outcomes[idx]

    if sampled_k != INF and sampled_k != -INF:
        return (m + sampled_k + gamma) * alpha

    if sampled_k > 0:
        direction = DIRECTION_POS
    else:
        direction = DIRECTION_NEG

    return finish_snapped_point_from_tail(m=m, gamma=gamma, alpha=alpha, r=r, distribution_scale=distribution_scale, mass_threshold=mass_threshold, start_direction=direction, start_k=k_max + 1, bitbuf=bitbuf)


def sample_snapped_points_affine_gamma(fx_values, alpha, sigma, bitbuf, gamma_a=0.0, gamma_b=0.0, start_index=0, mass_threshold=0.99):
    n = fx_values.shape[0]
    snapped = np.empty(n, dtype=np.float64)

    distribution_scale = alpha / sigma
    inv_alpha = 1.0 / alpha

    gamma = gamma_a * start_index + gamma_b

    for i in range(n):
        snapped[i] = sample_snapped_point_core(
            fx=float(fx_values[i]),
            alpha=alpha,
            inv_alpha=inv_alpha,
            gamma=gamma,
            distribution_scale=distribution_scale,
            mass_threshold=mass_threshold,
            bitbuf=bitbuf,
        )

        gamma += gamma_a

    return snapped

# Now in sampler class
def sample_snapped_points_affine_gamma_vectorized(fx_values, snapped_out: np.ndarray, alpha, sigma, bitbuf, gamma_a=0.0, gamma_b=0.0, start_index=0, mass_threshold=0.99):
    fx_values = np.asarray(fx_values, dtype=np.float64)
    n = fx_values.shape[0]

    # snapped = np.empty(n, dtype=np.float64)

    distribution_scale = alpha / sigma
    inv_alpha = 1.0 / alpha

    # Vectorized part starts here
    indices = start_index + np.arange(n, dtype=np.float64)
    gammas = gamma_a * indices + gamma_b
    scaled_fx_values = fx_values * inv_alpha - gammas
    m_values = np.floor(scaled_fx_values + 0.5)
    r_values = scaled_fx_values - m_values

    m_view = memoryview(m_values)
    r_view = memoryview(r_values)
    gamma_view = memoryview(gammas)
    snapped_view = memoryview(snapped_out)

    # Now loop over the points, but we have precomputed all the r values and m values and gammas
    for i in range(n):
        m = m_view[i]
        r = r_view[i]
        gamma = gamma_view[i]

        cache_key = get_symmetric_cache_key(r)
        outcomes, rows_by_col, k_max = get_symmetric_sampling_table(r=r, cache_key=cache_key, distribution_scale=distribution_scale, mass_threshold=mass_threshold)
        idx = knuth_yao_redraw_fast_inlined(bitbuf, rows_by_col)
        sampled_k = outcomes[idx]

        if sampled_k != math.inf and sampled_k != -math.inf:
            snapped_view[i] = (m + sampled_k + gamma) * alpha
        else:
            direction = DIRECTION_POS if sampled_k > 0 else DIRECTION_NEG

            snapped_view[i] = finish_snapped_point_from_tail(
                m=m,
                gamma=gamma,
                alpha=alpha,
                r=r,
                distribution_scale=distribution_scale,
                mass_threshold=mass_threshold,
                start_direction=direction,
                start_k=k_max + 1,
                bitbuf=bitbuf,
            )

    return snapped_out



class SnappedSampler:
    def __init__(self, n, alpha, sigma, bitbuf, mass_threshold=0.99):
        self.alpha = alpha
        self.inv_alpha = 1.0 / alpha
        self.distribution_scale = alpha / sigma
        self.bitbuf = bitbuf
        self.mass_threshold = mass_threshold

        # Pre-allocate all working arrays once
        self.snapped_out = np.empty(n, dtype=np.float64)
        self.indices = np.empty(n, dtype=np.float64)
        self.gammas = np.empty(n, dtype=np.float64)
        self.scaled_fx = np.empty(n, dtype=np.float64)
        self.m_values = np.empty(n, dtype=np.float64)
        self.r_values = np.empty(n, dtype=np.float64)

    def sample(self, fx_values, gamma_a=0.0, gamma_b=0.0, start_index=0):
        n = fx_values.shape[0]

        # Write into pre-allocated arrays instead of creating new ones
        np.add(start_index, np.arange(n, dtype=np.float64), out=self.indices)
        np.multiply(gamma_a, self.indices, out=self.gammas)
        np.add(self.gammas, gamma_b, out=self.gammas)
        np.multiply(fx_values, self.inv_alpha, out=self.scaled_fx)
        np.subtract(self.scaled_fx, self.gammas, out=self.scaled_fx)
        np.add(self.scaled_fx, 0.5, out=self.m_values)
        np.floor(self.m_values, out=self.m_values)
        np.subtract(self.scaled_fx, self.m_values, out=self.r_values)

        m_view = memoryview(self.m_values)
        r_view = memoryview(self.r_values)
        gamma_view = memoryview(self.gammas)
        snapped_view = memoryview(self.snapped_out)

        alpha_local = self.alpha
        bitbuf_local = self.bitbuf
        distribution_scale_local = self.distribution_scale
        mass_threshold_local = self.mass_threshold
        symmetric_cache_local = symmetric_cache
        R_GRID_local = R_GRID


        for i in range(n):
            m = m_view[i]
            r = r_view[i]
            gamma = gamma_view[i]

            # outcomes, rows_by_col, k_max = get_symmetric_sampling_table(
            #     r=r, distribution_scale=self.distribution_scale, mass_threshold=self.mass_threshold
            # )

            # Avoid calling the cache key function
            cache_key = int(r * R_GRID_local + 0.5) + R_GRID_local
            if cache_key < 0: cache_key = 0
            elif cache_key > 2 * R_GRID_local: cache_key = 2 * R_GRID_local
            cached = symmetric_cache_local[cache_key]
            
            if cached is None: # Cache miss, need to build the table
                r_quantized = (cache_key - R_GRID_local) / R_GRID_local # Not needed but just to be clear about what r value corresponds to this cache key
                # cached = get_symmetric_sampling_table(r_quantized, cache_key, self.distribution_scale, self.mass_threshold)

                # Cache miss, need to build the table
                outcomes, probabilities, k_max = build_discrete_gaussian_symmetrical(
                    r=r_quantized,
                    start_k=0,
                    direction=DIRECTION_BOTH,
                    distribution_scale=distribution_scale_local,
                    mass_threshold=mass_threshold_local
                )

                P_matrix_nonzero = get_rows_by_col(probabilities)
                cached = (outcomes, P_matrix_nonzero, k_max)
                symmetric_cache_local[cache_key] = cached


            # Now we can sample
            outcomes, rows_by_col, k_max = cached
            idx = knuth_yao_redraw_fast_inlined(bitbuf_local, rows_by_col)
            sampled_k = outcomes[idx]

            if sampled_k != math.inf and sampled_k != -math.inf:
                snapped_view[i] = (m + sampled_k + gamma) * alpha_local
            else:
                direction = DIRECTION_POS if sampled_k > 0 else DIRECTION_NEG
                snapped_view[i] = finish_snapped_point_from_tail(
                    m=m, gamma=gamma, alpha=alpha_local, r=r,
                    distribution_scale=distribution_scale_local,
                    mass_threshold=mass_threshold_local,
                    start_direction=direction,
                    start_k=k_max + 1,
                    bitbuf=bitbuf_local,
                )

        return self.snapped_out







def test_sample_snapped_points_speed():
    N = 10_000  # outer repetitions
    n = 512   # number of fx values per call

    alpha = 2.0
    sigma = 2.0
    gamma_a = 92379847
    gamma_b = 93847872
    start_index = 0
    mass_threshold = 0.99

    fx_values = np.random.randn(n).astype(np.float64)
    seed = 42

    generator_A = csprng.create_mt19937_generator(seed)
    bitbuf_A = UnpackedBitBuffer(generator_A, 1<<20)  # replace with however you construct this 

    generator_B = csprng.create_mt19937_generator(seed)
    bitbuf_B = UnpackedBitBuffer(generator_B, 1<<20)  # replace with however you construct this

    time_original = 0
    time_vectorized = 0

    snappedSampler = SnappedSampler(n=n, alpha=alpha, sigma=sigma, bitbuf=bitbuf_B, mass_threshold=mass_threshold)

    # warmup
    # sample_snapped_points_affine_gamma(fx_values, alpha, sigma, bitbuf_A, gamma_a, gamma_b, start_index, mass_threshold)
    snappedSampler.sample(fx_values, gamma_a, gamma_b, start_index)

    for _ in range(N):
        # start = time.perf_counter()
        # r1 = sample_snapped_points_affine_gamma(fx_values, alpha, sigma, bitbuf_A, gamma_a, gamma_b, start_index, mass_threshold)
        # time_original += time.perf_counter() - start

        start = time.perf_counter()
        r2 = snappedSampler.sample(fx_values, gamma_a, gamma_b, start_index)
        time_vectorized += time.perf_counter() - start

    # time_original /= N
    # time_vectorized /= N
    
    print("Completed n = {} samples per call over N = {} calls.".format(n, N))
    # print(f"Time original:    {time_original:.6f} seconds")
    print(f"Time vectorized:  {time_vectorized:.6f} seconds")
    # print(f"Speedup vectorized over original: {time_original / time_vectorized:.2f}x")



if __name__ == "__main__":
    test_sample_snapped_points_speed()