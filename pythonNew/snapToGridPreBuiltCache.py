from pythonNew.buildDiscreteGaussian import build_discrete_gaussian_symmetrical, DIRECTION_BOTH, DIRECTION_NEG, DIRECTION_POS, INF
from pythonNew.knuthYao import get_rows_by_col, knuth_yao_redraw_fast_inlined
from pythonNew.BitBuffer import UnpackedBitBuffer

import math
import os
import pickle
import tempfile
from pathlib import Path

import torchcsprng as csprng
import numpy as np
import time

# Constants from buildDiscreteGaussian.py


R_GRID = 1024
R_MIN = -R_GRID // 2   # -512
R_MAX =  R_GRID // 2   #  512

# symmetric_cache = [None] * (2 * R_GRID + 1)
symmetric_cache = [None] * (R_MAX - R_MIN + 1)

_symmetric_cache_params = None

tail_cache = {}
_tail_cache_params = None

def clear_sampling_caches():
    global _symmetric_cache_params, _tail_cache_params

    symmetric_cache[:] = [None] * len(symmetric_cache)
    tail_cache.clear()
    _symmetric_cache_params = None
    _tail_cache_params = None

def get_symmetric_cache_file(cache_dir, distribution_scale, mass_threshold):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    return cache_dir / (
        f"symmetric_cache_"
        f"R{R_GRID}_"
        f"scale{float(distribution_scale):.17g}_"
        f"mass{float(mass_threshold):.17g}.pkl"
    )

def get_tail_cache_file(cache_dir, distribution_scale, mass_threshold, max_tail_layers):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    return cache_dir / (
        f"tail_cache_"
        f"R{R_GRID}_"
        f"scale{float(distribution_scale):.17g}_"
        f"mass{float(mass_threshold):.17g}_"
        f"layers{int(max_tail_layers)}.pkl"
    )


def build_full_symmetric_cache(distribution_scale, mass_threshold):
    """
    Build all symmetric sampling tables for all quantized r values.
    """
    full_cache = [None] * (R_MAX - R_MIN + 1)

    for r_idx in range(R_MIN, R_MAX + 1):
        r_quantized = r_idx / R_GRID
        cache_key = r_idx - R_MIN

        outcomes, probabilities, k_max = build_discrete_gaussian_symmetrical(
            r=r_quantized,
            start_k=0,
            direction=DIRECTION_BOTH,
            distribution_scale=distribution_scale,
            mass_threshold=mass_threshold,
        )

        rows_by_col = get_rows_by_col(probabilities)
        full_cache[cache_key] = (outcomes, rows_by_col, k_max)

    return full_cache



def build_and_save_symmetric_cache(cache_dir, distribution_scale, mass_threshold):
    global symmetric_cache, _symmetric_cache_params

    params = (float(distribution_scale), float(mass_threshold))

    # If already loaded with the same parameters, no need to build or save
    if _symmetric_cache_params == params:
        return

    path = get_symmetric_cache_file(
        cache_dir=cache_dir,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold,
    )

    if path.exists():
        load_symmetric_cache(cache_dir, distribution_scale, mass_threshold)
        return

    built_cache = build_full_symmetric_cache(
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold,
    )

    payload = {
        "R_GRID": R_GRID,
        "distribution_scale": float(distribution_scale),
        "mass_threshold": float(mass_threshold),
        "symmetric_cache": built_cache,
    }

    atomic_pickle_dump(payload, path)

    symmetric_cache[:] = built_cache
    _symmetric_cache_params = params




def load_symmetric_cache(cache_dir, distribution_scale, mass_threshold):
    global symmetric_cache, _symmetric_cache_params

    params = (float(distribution_scale), float(mass_threshold))

    path = get_symmetric_cache_file(
        cache_dir=cache_dir,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold,
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Symmetric cache file does not exist: {path}. "
            "Build it in the main process before starting workers."
        )

    with open(path, "rb") as f:
        payload = pickle.load(f)

    if payload["R_GRID"] != R_GRID:
        raise RuntimeError(
            f"Cache R_GRID mismatch. File has {payload['R_GRID']}, code has {R_GRID}."
        )

    if payload["distribution_scale"] != float(distribution_scale):
        raise RuntimeError("Cache distribution_scale mismatch.")

    if payload["mass_threshold"] != float(mass_threshold):
        raise RuntimeError("Cache mass_threshold mismatch.")

    symmetric_cache[:] = payload["symmetric_cache"]
    _symmetric_cache_params = params



def atomic_pickle_dump(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )

    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)

        os.replace(tmp_name, path)

    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)




def build_precomputed_tail_cache(distribution_scale, mass_threshold, max_tail_layers=1):
    built_tail_cache = {}

    for cache_key in range(R_MAX - R_MIN + 1):
        r_quantized = (cache_key + R_MIN) / R_GRID

        symmetric_entry = symmetric_cache[cache_key]
        # if symmetric_entry is None:
        #     raise RuntimeError("Symmetric cache must be built before tail cache.")

        _, _, symmetric_k_max = symmetric_entry

        for direction in (DIRECTION_POS, DIRECTION_NEG):
            start_k = symmetric_k_max + 1

            for _ in range(max_tail_layers):
                outcomes, probabilities, k_max = build_discrete_gaussian_symmetrical(
                    r=r_quantized,
                    start_k=start_k,
                    direction=direction,
                    distribution_scale=distribution_scale,
                    mass_threshold=mass_threshold,
                )

                rows_by_col = get_rows_by_col(probabilities)
                built_tail_cache[(cache_key, start_k, direction)] = (
                    outcomes,
                    rows_by_col,
                    k_max,
                )

                start_k = k_max + 1

    return built_tail_cache


def build_and_save_tail_cache(
    cache_dir,
    distribution_scale,
    mass_threshold,
    max_tail_layers=1,
):
    """
    Build the tail cache in the main process and save it for workers.
    """
    global _tail_cache_params

    max_tail_layers = int(max_tail_layers)
    params = (
        float(distribution_scale),
        float(mass_threshold),
        max_tail_layers,
    )

    # If already loaded with the same parameters, no need to build or save
    if _tail_cache_params == params:
        return

    path = get_tail_cache_file(
        cache_dir=cache_dir,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold,
        max_tail_layers=max_tail_layers,
    )

    if path.exists():
        load_tail_cache(
            cache_dir=cache_dir,
            distribution_scale=distribution_scale,
            mass_threshold=mass_threshold,
            max_tail_layers=max_tail_layers,
        )
        return

    built_cache = build_precomputed_tail_cache(
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold,
        max_tail_layers=max_tail_layers,
    )

    payload = {
        "R_GRID": R_GRID,
        "distribution_scale": params[0],
        "mass_threshold": params[1],
        "max_tail_layers": params[2],
        "tail_cache": built_cache,
    }

    atomic_pickle_dump(payload, path)

    tail_cache.clear()
    tail_cache.update(built_cache)
    _tail_cache_params = params


def load_tail_cache(cache_dir, distribution_scale, mass_threshold, max_tail_layers=1):
    """
    Load an already-built tail cache in a worker process.
    """
    global _tail_cache_params

    max_tail_layers = int(max_tail_layers)
    params = (
        float(distribution_scale),
        float(mass_threshold),
        max_tail_layers,
    )

    path = get_tail_cache_file(
        cache_dir=cache_dir,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold,
        max_tail_layers=max_tail_layers,
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Tail cache file does not exist: {path}. "
            "Build it in the main process before starting workers."
        )

    with open(path, "rb") as f:
        payload = pickle.load(f)

    if payload["R_GRID"] != R_GRID:
        raise RuntimeError(
            f"Tail cache R_GRID mismatch. File has {payload['R_GRID']}, code has {R_GRID}."
        )

    if payload["distribution_scale"] != float(distribution_scale):
        raise RuntimeError("Tail cache distribution_scale mismatch.")

    if payload["mass_threshold"] != float(mass_threshold):
        raise RuntimeError("Tail cache mass_threshold mismatch.")

    if payload["max_tail_layers"] != max_tail_layers:
        raise RuntimeError("Tail cache max_tail_layers mismatch.")

    tail_cache.clear()
    tail_cache.update(payload["tail_cache"])
    _tail_cache_params = params



def get_symmetric_cache_key(r):
    r_idx = int(math.floor(r * R_GRID + 0.5))

    if r_idx < R_MIN:
        r_idx = R_MIN
    elif r_idx > R_MAX:
        r_idx = R_MAX

    return r_idx - R_MIN




def get_inward_quantized_r_and_key(fx, r):
    """
    Quantize r so that the effective input
        f_tilde = f + alpha * (r_quantized - r)
    moves toward zero, not away from zero.

    If fx >= 0, choose r_quantized <= r.
    If fx < 0, choose r_quantized >= r.
    """
    x = r * R_GRID

    if fx >= 0:
        r_idx = math.floor(x)
    else:
        r_idx = math.ceil(x)

    if r_idx < R_MIN:
        r_idx = R_MIN
    elif r_idx > R_MAX:
        r_idx = R_MAX

    r_quantized = r_idx / R_GRID
    cache_key = r_idx - R_MIN

    return r_quantized, cache_key


def get_symmetric_sampling_table(r, cache_key, distribution_scale, mass_threshold):
    cached = symmetric_cache[cache_key]
    if cached is not None:
        return cached

    raise RuntimeError(
        f"Missing symmetric cache entry for key={cache_key}. "
        "Call load_or_build_symmetric_cache(...) before sampling."
    )

def get_tail_sampling_table(fx, r, start_k, direction, distribution_scale, mass_threshold):
    r_quantized, symmetric_cache_key = get_inward_quantized_r_and_key(fx, r)
    tail_cache_key = (symmetric_cache_key, start_k, direction)
    cached = tail_cache.get(tail_cache_key)
    if cached is not None:
        return cached
    
    # print(f"Missing tail cache entry for key={tail_cache_key}. ")
    # Cache miss, need to build the table
    outcomes, probabilities, k_max = build_discrete_gaussian_symmetrical(
        r=r_quantized,
        start_k=start_k,
        direction=direction,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold
    )

    P_matrix_nonzero = get_rows_by_col(probabilities)
    result = (outcomes, P_matrix_nonzero, k_max)
    tail_cache[tail_cache_key] = result

    return result


# Now for the snapped functions
def finish_snapped_point_from_tail(fx, m, gamma, alpha, r, distribution_scale, mass_threshold, start_direction, start_k, bitbuf):
    direction = start_direction
    k = start_k

    while True:
        outcomes, rows_by_col, k_max = get_tail_sampling_table(fx=fx, r=r, start_k=k, direction=direction, distribution_scale=distribution_scale, mass_threshold=mass_threshold)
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

    r_quantized, cache_key = get_inward_quantized_r_and_key(fx, r)
    outcomes, rows_by_col, k_max = get_symmetric_sampling_table(
        r=r_quantized,
        cache_key=cache_key,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold
    )
    idx = knuth_yao_redraw_fast_inlined(bitbuf, rows_by_col)
    sampled_k = outcomes[idx]

    if sampled_k != INF and sampled_k != -INF:
        return (m + sampled_k + gamma) * alpha

    if sampled_k > 0:
        direction = DIRECTION_POS
    else:
        direction = DIRECTION_NEG

    return finish_snapped_point_from_tail(
        fx=fx,
        m=m,
        gamma=gamma,
        alpha=alpha,
        r=r_quantized,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold,
        start_direction=direction,
        start_k=k_max + 1,
        bitbuf=bitbuf
    )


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

        fx = float(fx_values[i])
        r_quantized, cache_key = get_inward_quantized_r_and_key(fx, r)
        outcomes, rows_by_col, k_max = get_symmetric_sampling_table(
            r=r_quantized,
            cache_key=cache_key,
            distribution_scale=distribution_scale,
            mass_threshold=mass_threshold
        )
        idx = knuth_yao_redraw_fast_inlined(bitbuf, rows_by_col)
        sampled_k = outcomes[idx]

        if sampled_k != math.inf and sampled_k != -math.inf:
            snapped_view[i] = (m + sampled_k + gamma) * alpha
        else:
            direction = DIRECTION_POS if sampled_k > 0 else DIRECTION_NEG

            snapped_view[i] = finish_snapped_point_from_tail(
                fx=fx,
                m=m,
                gamma=gamma,
                alpha=alpha,
                r=r_quantized,
                distribution_scale=distribution_scale,
                mass_threshold=mass_threshold,
                start_direction=direction,
                start_k=k_max + 1,
                bitbuf=bitbuf,
            )

    return snapped_out



class SnappedSampler:
    def __init__(self, n, alpha, sigma, mass_threshold=0.99):
        self.alpha = alpha
        self.inv_alpha = 1.0 / alpha
        self.distribution_scale = alpha / sigma
        self.mass_threshold = mass_threshold

        # Pre-allocate all working arrays once
        self.snapped_out = np.empty(n, dtype=np.float64)
        self.indices = np.empty(n, dtype=np.float64)
        self.gammas = np.empty(n, dtype=np.float64)
        self.scaled_fx = np.empty(n, dtype=np.float64)
        self.m_values = np.empty(n, dtype=np.float64)
        self.r_values = np.empty(n, dtype=np.float64)

        # Preallocate for the cache keys if we want to compute them all at once
        self.cache_keys = np.empty(n, dtype=np.int64)

    def sample(self, fx_values, gamma_a=0.0, gamma_b=0.0, start_index=0, bitbuffer=None):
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
        bitbuf_local = bitbuffer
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

            # If cached is None, we need to build the table and populate the cache
            fx = fx_values[i]
            x = r * R_GRID_local
            if fx >= 0:
                r_idx = math.floor(x)
            else:
                r_idx = math.ceil(x)

            R_MIN_local = -R_GRID_local // 2
            R_MAX_local = R_GRID_local // 2

            if r_idx < R_MIN_local:
                r_idx = R_MIN_local
            elif r_idx > R_MAX_local:
                r_idx = R_MAX_local

            cache_key = int(r_idx - R_MIN_local)

            r_quantized = r_idx / R_GRID_local
            cached = symmetric_cache_local[cache_key]
            
            if cached is None: # Cache miss, need to build the table
                # r_quantized = (cache_key - R_GRID_local) / R_GRID_local # Not needed but just to be clear about what r value corresponds to this cache key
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
                    fx=fx,
                    m=m,
                    gamma=gamma,
                    alpha=alpha_local,
                    r=r_quantized,
                    distribution_scale=distribution_scale_local,
                    mass_threshold=mass_threshold_local,
                    start_direction=direction,
                    start_k=k_max + 1,
                    bitbuf=bitbuf_local,
                )

        return self.snapped_out
    
    def sample_batch_byR(self, fx_values, gamma_a=0.0, gamma_b=0.0, start_index=0, bitbuffer=None):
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

        # Compute cache keys, reusing scaled_fx as temp buffer
        np.multiply(self.r_values, R_GRID, out=self.scaled_fx)
        positive_mask = fx_values >= 0
        # For positive fx: floor(r * R_GRID)
        # For negative fx: ceil(r * R_GRID)
        self.cache_keys[positive_mask] = np.floor(self.scaled_fx[positive_mask]).astype(np.int64)
        self.cache_keys[~positive_mask] = np.ceil(self.scaled_fx[~positive_mask]).astype(np.int64)

        np.clip(self.cache_keys, R_MIN, R_MAX, out=self.cache_keys)
        np.subtract(self.cache_keys, R_MIN, out=self.cache_keys)

        alpha_local = self.alpha
        bitbuf_local = bitbuffer
        distribution_scale_local = self.distribution_scale
        mass_threshold_local = self.mass_threshold
        symmetric_cache_local = symmetric_cache

        # Sort indices by cache key so same-key points are contiguous
        sorted_indices = np.argsort(self.cache_keys, kind='stable')

        m_view = memoryview(self.m_values)
        gamma_view = memoryview(self.gammas)
        snapped_view = memoryview(self.snapped_out)
        cache_keys_view = memoryview(self.cache_keys)
        sorted_indices_view = memoryview(sorted_indices)
        fx_values_view = memoryview(fx_values)


        current_key = -1
        outcomes = None
        rows_by_col = None
        k_max = None

        for j in range(n):
            i = sorted_indices_view[j]
            key = cache_keys_view[i]

            if key != current_key:
                current_key = key
                r_quantized = (key + R_MIN) / R_GRID
                cached = symmetric_cache_local[key]
                if cached is None:
                    outcomes_new, probabilities, k_max_new = build_discrete_gaussian_symmetrical(
                        r=r_quantized,
                        start_k=0,
                        direction=DIRECTION_BOTH,
                        distribution_scale=distribution_scale_local,
                        mass_threshold=mass_threshold_local
                    )
                    cached = (outcomes_new, get_rows_by_col(probabilities), k_max_new)
                    symmetric_cache_local[key] = cached
                outcomes, rows_by_col, k_max = cached

            m = m_view[i]
            gamma = gamma_view[i]
            idx = knuth_yao_redraw_fast_inlined(bitbuf_local, rows_by_col)
            sampled_k = outcomes[idx]

            if sampled_k != math.inf and sampled_k != -math.inf:
                snapped_view[i] = (m + sampled_k + gamma) * alpha_local
            else:
                direction = DIRECTION_POS if sampled_k > 0 else DIRECTION_NEG
                snapped_view[i] = finish_snapped_point_from_tail(
                    fx=fx_values_view[i], m=m, gamma=gamma, alpha=alpha_local, r=(r_quantized),
                    distribution_scale=distribution_scale_local,
                    mass_threshold=mass_threshold_local,
                    start_direction=direction,
                    start_k=k_max + 1,
                    bitbuf=bitbuf_local,
                )

        return self.snapped_out

    def sample_batch_byR_prebuiltCache(self, fx_values, gamma_a=0.0, gamma_b=0.0, start_index=0, bitbuffer=None):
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

        # Compute cache keys, reusing scaled_fx as temp buffer
        np.multiply(self.r_values, R_GRID, out=self.scaled_fx)
        positive_mask = fx_values >= 0
        # For positive fx: floor(r * R_GRID)
        # For negative fx: ceil(r * R_GRID)
        self.cache_keys[positive_mask] = np.floor(self.scaled_fx[positive_mask]).astype(np.int64)
        self.cache_keys[~positive_mask] = np.ceil(self.scaled_fx[~positive_mask]).astype(np.int64)

        np.clip(self.cache_keys, R_MIN, R_MAX, out=self.cache_keys)
        np.subtract(self.cache_keys, R_MIN, out=self.cache_keys)

        alpha_local = self.alpha
        bitbuf_local = bitbuffer
        distribution_scale_local = self.distribution_scale
        mass_threshold_local = self.mass_threshold
        symmetric_cache_local = symmetric_cache

        # Sort indices by cache key so same-key points are contiguous
        sorted_indices = np.argsort(self.cache_keys, kind='stable')

        m_view = memoryview(self.m_values)
        gamma_view = memoryview(self.gammas)
        snapped_view = memoryview(self.snapped_out)
        cache_keys_view = memoryview(self.cache_keys)
        sorted_indices_view = memoryview(sorted_indices)
        fx_values_view = memoryview(fx_values)

        current_key = -1
        outcomes = None
        rows_by_col = None
        k_max = None

        for j in range(n):
            i = sorted_indices_view[j]
            key = cache_keys_view[i]

            if key != current_key:
                current_key = key
                r_quantized = (key + R_MIN) / R_GRID
                cached = symmetric_cache_local[key]

                # if cached is None:
                #     raise RuntimeError(
                #         f"Missing symmetric cache entry for key={key}. "
                #         "Call load_or_build_symmetric_cache(...) before sampling."
                #     )

                outcomes, rows_by_col, k_max = cached

            m = m_view[i]
            gamma = gamma_view[i]
            idx = knuth_yao_redraw_fast_inlined(bitbuf_local, rows_by_col)
            sampled_k = outcomes[idx]

            if sampled_k != math.inf and sampled_k != -math.inf:
                snapped_view[i] = (m + sampled_k + gamma) * alpha_local
            else:
                direction = DIRECTION_POS if sampled_k > 0 else DIRECTION_NEG
                snapped_view[i] = finish_snapped_point_from_tail(
                    fx_values_view[i], m=m, gamma=gamma, alpha=alpha_local, r=(r_quantized),
                    distribution_scale=distribution_scale_local,
                    mass_threshold=mass_threshold_local,
                    start_direction=direction,
                    start_k=k_max + 1,
                    bitbuf=bitbuf_local,
                )

        return self.snapped_out
    
    def sample_prebuiltCache(self, fx_values, gamma_a=0.0, gamma_b=0.0, start_index=0, bitbuffer=None):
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

        # Compute cache keys, reusing scaled_fx as temp buffer
        np.multiply(self.r_values, R_GRID, out=self.scaled_fx)

        positive_mask = fx_values >= 0

        # For positive fx: floor(r * R_GRID)
        # For negative fx: ceil(r * R_GRID)
        self.cache_keys[positive_mask] = np.floor(
            self.scaled_fx[positive_mask]
        ).astype(np.int64)

        self.cache_keys[~positive_mask] = np.ceil(
            self.scaled_fx[~positive_mask]
        ).astype(np.int64)

        np.clip(self.cache_keys, R_MIN, R_MAX, out=self.cache_keys)
        np.subtract(self.cache_keys, R_MIN, out=self.cache_keys)

        m_view = memoryview(self.m_values)
        gamma_view = memoryview(self.gammas)
        snapped_view = memoryview(self.snapped_out)
        cache_keys_view = memoryview(self.cache_keys)
        fx_values_view = memoryview(fx_values)

        alpha_local = self.alpha
        bitbuf_local = bitbuffer
        distribution_scale_local = self.distribution_scale
        mass_threshold_local = self.mass_threshold
        symmetric_cache_local = symmetric_cache
        R_GRID_local = R_GRID

        for i in range(n):
            key = cache_keys_view[i]
            cached = symmetric_cache_local[key]

            # Since this version assumes the cache is prebuilt,
            # a miss should be treated as an error.
            # if cached is None:
            #     raise RuntimeError(
            #         f"Missing symmetric cache entry for key={key}. "
            #         "Call build/load symmetric cache before sampling."
            #     )

            r_quantized = (key + R_MIN) / R_GRID_local

            outcomes, rows_by_col, k_max = cached

            m = m_view[i]
            gamma = gamma_view[i]

            idx = knuth_yao_redraw_fast_inlined(bitbuf_local, rows_by_col)
            sampled_k = outcomes[idx]

            if sampled_k != math.inf and sampled_k != -math.inf:
                snapped_view[i] = (m + sampled_k + gamma) * alpha_local
            else:
                direction = DIRECTION_POS if sampled_k > 0 else DIRECTION_NEG

                snapped_view[i] = finish_snapped_point_from_tail(
                    fx_values_view[i],
                    m=m,
                    gamma=gamma,
                    alpha=alpha_local,
                    r=r_quantized,
                    distribution_scale=distribution_scale_local,
                    mass_threshold=mass_threshold_local,
                    start_direction=direction,
                    start_k=k_max + 1,
                    bitbuf=bitbuf_local,
                )

        return self.snapped_out





def test_sample_snapped_points_speed():
    N = 10  # outer repetitions
    n = 100_000   # number of fx values per call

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

    time_Batch = 0
    time_nonBatch = 0

    snappedSampler = SnappedSampler(n=n, alpha=alpha, sigma=sigma, bitbuf=bitbuf_A, mass_threshold=mass_threshold)
    snappedSamplerBatchByR = SnappedSampler(n=n, alpha=alpha, sigma=sigma, bitbuf=bitbuf_B, mass_threshold=mass_threshold)

    # warmup
    snappedSampler.sample(fx_values, gamma_a, gamma_b, start_index)
    snappedSamplerBatchByR.sample_batch_byR(fx_values, gamma_a, gamma_b, start_index)

    for _ in range(N):
        start = time.perf_counter()
        r1 = snappedSampler.sample(fx_values, gamma_a, gamma_b, start_index)
        time_nonBatch += time.perf_counter() - start

        start = time.perf_counter()
        r2 = snappedSamplerBatchByR.sample_batch_byR(fx_values, gamma_a, gamma_b, start_index)
        time_Batch += time.perf_counter() - start

    # time_Batch /= N
    # time_nonBatch /= N
    
    print("Completed n = {} samples per call over N = {} calls.".format(n, N))
    print(f"Time batch:    {time_Batch:.6f} seconds")
    print(f"Time non-batch:  {time_nonBatch:.6f} seconds")
    print(f"Speedup batch over non-batch: {time_nonBatch / time_Batch:.2f}x")



if __name__ == "__main__":
    test_sample_snapped_points_speed()