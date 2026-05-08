from pythonTorch.buildDiscreteGaussian import build_discrete_gaussian_symmetrical
from pythonTorch.knuthYao import build_probability_matrix, knuth_yao_redraw
import torch
import math
import time

R_GRID = 1024
cache_outcomes = []
cache_probs = []
cache_k_max = []
cache_tail = {}


def _new_timings():
    return {
        "total_time": 0.0,
        "scale_round_time": 0.0,
        "symmetric_cache_lookup_time": 0.0,
        "symmetric_build_time": 0.0,
        "symmetric_matrix_time": 0.0,
        "symmetric_draw_time": 0.0,
        "tail_cache_lookup_time": 0.0,
        "tail_build_time": 0.0,
        "tail_matrix_time": 0.0,
        "tail_draw_time": 0.0,
        "points": 0,
        "symmetric_cache_hits": 0,
        "symmetric_cache_misses": 0,
        "tail_cache_hits": 0,
        "tail_cache_misses": 0,
        "tail_iterations": 0,
    }


def _add_timing(timings, key, elapsed):
    if timings is not None:
        timings[key] += elapsed


def _inc_timing(timings, key, amount=1):
    if timings is not None:
        timings[key] += amount


def print_timing_report(timings):
    seconds_keys = [
        "total_time",
        "scale_round_time",
        "symmetric_cache_lookup_time",
        "symmetric_build_time",
        "symmetric_matrix_time",
        "symmetric_draw_time",
        "tail_cache_lookup_time",
        "tail_build_time",
        "tail_matrix_time",
        "tail_draw_time",
    ]
    total_time = timings.get("total_time", 0.0)

    print("snapToGrid timings")
    print("==================")
    for key in seconds_keys:
        value = timings.get(key, 0.0)
        percent = (value / total_time * 100.0) if total_time > 0 else 0.0
        print(f"{key:32s}: {value:10.6f}s  {percent:6.2f}%")

    print(f"{'points':32s}: {timings.get('points', 0)}")
    print(f"{'symmetric_cache_hits':32s}: {timings.get('symmetric_cache_hits', 0)}")
    print(f"{'symmetric_cache_misses':32s}: {timings.get('symmetric_cache_misses', 0)}")
    print(f"{'tail_cache_hits':32s}: {timings.get('tail_cache_hits', 0)}")
    print(f"{'tail_cache_misses':32s}: {timings.get('tail_cache_misses', 0)}")
    print(f"{'tail_iterations':32s}: {timings.get('tail_iterations', 0)}")


def get_r_cache_index(r):
    r_idx = math.floor(r * R_GRID + 0.5)    
    if r_idx < -R_GRID:
        r_idx = -R_GRID
    elif r_idx > R_GRID:
        r_idx = R_GRID
    return r_idx + R_GRID


def get_tail_cache_key(
    r,
    start_k,
    direction
):
    return (get_r_cache_index(r), start_k, direction)


def get_symmetric_sampling_table(r, distribution_scale, mass_threshold, timings=None):
    cachedIndex = get_r_cache_index(r)
    k_max = 0
    outcomes_obj = None
    probabilities_obj = None
    matrix_obj = None

    start_time = time.perf_counter()
    try:
        cached_outcomes = cache_outcomes[cachedIndex]
        cached_probs = cache_probs[cachedIndex]
        cached_k_max = cache_k_max[cachedIndex]
    except IndexError:
        cached_outcomes = None
        cached_probs = None
        cached_k_max = None
    _add_timing(timings, "symmetric_cache_lookup_time", time.perf_counter() - start_time)

    if cached_outcomes is not None and cached_probs is not None and cached_k_max is not None:
        _inc_timing(timings, "symmetric_cache_hits")
        outcomes_obj = cached_outcomes
        probabilities_obj = cached_probs
        k_max = cached_k_max
    else:
        _inc_timing(timings, "symmetric_cache_misses")
        start_time = time.perf_counter()
        outcomes_obj, probabilities_obj, k_max = build_discrete_gaussian_symmetrical(
            r=r,
            start_k=0,
            direction="both",
            distribution_scale=distribution_scale,
            mass_threshold=mass_threshold
        )
        _add_timing(timings, "symmetric_build_time", time.perf_counter() - start_time)

        start_time = time.perf_counter()
        matrix_obj = build_probability_matrix(
            probabilities_obj
        )
        _add_timing(timings, "symmetric_matrix_time", time.perf_counter() - start_time)

        cache_outcomes.append(outcomes_obj)
        cache_probs.append(matrix_obj)
        cache_k_max.append(k_max)

        cached_outcomes = outcomes_obj
        cached_probs = matrix_obj
        cached_k_max = k_max

    return (cached_outcomes, cached_probs, cached_k_max)

def get_tail_sampling_table(r, start_k, direction, distribution_scale, mass_threshold, timings=None):
    cachedIndex = get_tail_cache_key(r, start_k, direction)
    k_max = 0
    outcomes_obj = None
    probabilities_obj = None
    matrix_obj = None

    start_time = time.perf_counter()
    try:
        cached_tail = cache_tail[cachedIndex]
        cached_outcomes = cached_tail[0]
        cached_probs = cached_tail[1]
        cached_k_max = cached_tail[2]
    except KeyError:
        cached_outcomes = None
        cached_probs = None
        cached_k_max = None
    _add_timing(timings, "tail_cache_lookup_time", time.perf_counter() - start_time)

    if cached_outcomes is not None and cached_probs is not None and cached_k_max is not None:
        _inc_timing(timings, "tail_cache_hits")
        outcomes_obj = cached_outcomes
        probabilities_obj = cached_probs
        k_max = cached_k_max
    else:
        _inc_timing(timings, "tail_cache_misses")
        start_time = time.perf_counter()
        outcomes_obj, probabilities_obj, k_max = build_discrete_gaussian_symmetrical(
            r=r,
            start_k=start_k,
            direction=direction,
            distribution_scale=distribution_scale,
            mass_threshold=mass_threshold
        )
        _add_timing(timings, "tail_build_time", time.perf_counter() - start_time)

        start_time = time.perf_counter()
        matrix_obj = build_probability_matrix(
            probabilities_obj
        )
        _add_timing(timings, "tail_matrix_time", time.perf_counter() - start_time)

        cache_tail[cachedIndex] = (outcomes_obj, matrix_obj, k_max)
        cached_outcomes = outcomes_obj
        cached_probs = matrix_obj
        cached_k_max = k_max

    return (cached_outcomes, cached_probs, cached_k_max)


def finish_snapped_point_from_tail(m, gamma, alpha, r, distribution_scale, mass_threshold, start_direction, start_k, bitbuf, timings=None):
    while True:
        _inc_timing(timings, "tail_iterations")
        tail_outcomes, tail_probs, tail_k_max = get_tail_sampling_table(
            r=r,
            start_k=start_k,
            direction=start_direction,
            distribution_scale=distribution_scale,
            mass_threshold=mass_threshold,
            timings=timings
        )
        outcomes = tail_outcomes
        P = tail_probs
        start_time = time.perf_counter()
        idx = knuth_yao_redraw(bitbuf, P)
        _add_timing(timings, "tail_draw_time", time.perf_counter() - start_time)
        sampled_k = outcomes[idx]

        if not torch.isinf(sampled_k):
            return (m + sampled_k + gamma) * alpha

        if sampled_k > 0:
            direction = "pos"
        else:
            direction = "neg"

        start_direction = direction
        start_k = tail_k_max + 1


def sample_snapped_point_core(fx, alpha, inv_alpha, gamma, distribution_scale, mass_threshold, bitbuf, timings=None):
    start_time = time.perf_counter()
    scaled_fx = fx * inv_alpha - gamma
    m = math.floor(scaled_fx + 0.5)
    r = scaled_fx - m
    _add_timing(timings, "scale_round_time", time.perf_counter() - start_time)

    cached_outcomes, cached_probs, cached_k_max = get_symmetric_sampling_table(
        r=r,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold,
        timings=timings
    )
    outcomes = cached_outcomes
    P = cached_probs
    k_max = cached_k_max
    start_time = time.perf_counter()
    idx = knuth_yao_redraw(bitbuf, P)
    _add_timing(timings, "symmetric_draw_time", time.perf_counter() - start_time)
    sampled_k = outcomes[idx]

    if not torch.isinf(sampled_k):
        return (m + sampled_k + gamma) * alpha

    return finish_snapped_point_from_tail(
        m=m,
        gamma=gamma,
        alpha=alpha,
        r=r,
        distribution_scale=distribution_scale,
        mass_threshold=mass_threshold,
        start_direction="pos" if sampled_k > 0 else "neg",
        start_k=k_max + 1,
        bitbuf=bitbuf,
        timings=timings
    )

def sample_snapped_points_affine_gamma(fx_values, alpha, sigma, bitbuf, gamma_a=0.0, gamma_b=0.0, start_index=0, timings=False):
    n = fx_values.shape[0]
    snapped = torch.empty(n, dtype=torch.float64)
    timings_obj = _new_timings() if timings else None
    total_start_time = time.perf_counter()

    distribution_scale = alpha / sigma
    inv_alpha = 1.0 / alpha

    gamma_i = gamma_a * start_index + gamma_b
    for i in range(n):
        snapped[i] = sample_snapped_point_core(
            fx=fx_values[i],
            alpha=alpha,
            inv_alpha=inv_alpha,
            gamma=gamma_i,
            distribution_scale=distribution_scale,
            mass_threshold=0.99,
            bitbuf=bitbuf,
            timings=timings_obj
        )
        gamma_i += gamma_a

    if timings_obj is not None:
        timings_obj["total_time"] = time.perf_counter() - total_start_time
        timings_obj["points"] = n
        return snapped, timings_obj

    return snapped

