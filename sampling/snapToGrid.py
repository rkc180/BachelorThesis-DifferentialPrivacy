import time

import numpy as np
import math
from knuthYao_cy import cached_build_probability_matrix, knuth_yao_redraw
from buildDiscreteGaussian_cy import cached_build_discrete_gaussian_symmetrical

def _sample_snapped_point_core(fx, alpha, gamma, sigma, bitbuf):
    m = math.floor(fx / alpha - gamma + 0.5)
    r = (fx / alpha - gamma) - m
    distribution_scale = alpha / sigma

    start_k = 0
    direction = "both"
    mass_threshold = 0.95

    buildTime = 0
    buildMatrixTime = 0
    drawTime = 0

    while True:
        k_max = 0
        # Build appropriate distribution slice
        startTime = time.perf_counter()
        if direction == "both" and start_k == 0:
            outcomes, probabilities, k_max = cached_build_discrete_gaussian_symmetrical(
                r=r,
                start_k=start_k,
                direction=direction,
                distribution_scale=distribution_scale,
                mass_threshold=0.95
            )
        else:
            outcomes, probabilities, k_max = cached_build_discrete_gaussian_symmetrical(
                r=r,
                start_k=start_k,
                direction=direction,
                mass_threshold=mass_threshold,
                distribution_scale=distribution_scale
            )
        buildTime += time.perf_counter() - startTime

        startTime = time.perf_counter()
        P = cached_build_probability_matrix(probabilities, max_bits=64, distribution_scale=distribution_scale, r=r, mass_threshold=mass_threshold, start_k=start_k, direction=direction)
        buildMatrixTime += time.perf_counter() - startTime

        startTime = time.perf_counter()
        idx = knuth_yao_redraw(bitbuf, P)
        drawTime += time.perf_counter() - startTime
        sampled_k = outcomes[idx]

        # If finite done
        if np.isfinite(sampled_k):
            break

        # Otherwise we hit tail update slice and repeat
        if np.isposinf(sampled_k):
            direction = "pos"
            start_k = k_max + 1

        elif np.isneginf(sampled_k):
            direction = "neg"
            start_k = k_max + 1

    snapped_point = (m + sampled_k + gamma) * alpha

    return snapped_point, buildTime, buildMatrixTime, drawTime


def sample_snapped_point(fx, alpha, gamma, sigma, bitbuf, symmetric=False, verbose=False, timings=False):
    if not symmetric:
        raise ValueError("Asymmetrical snapped sampling is no longer supported")

    snapped_point, buildTime, buildMatrixTime, drawTime = _sample_snapped_point_core(
        fx=fx,
        alpha=alpha,
        gamma=gamma,
        sigma=sigma,
        bitbuf=bitbuf,
    )

    if verbose:
        m = math.floor(fx / alpha - gamma + 0.5)
        r = (fx / alpha - gamma) - m
        print(f"fx: {fx}, m: {m}, r: {r:.4f}, snapped_point: {snapped_point:.4f}")

    if timings:
        return snapped_point, buildTime, buildMatrixTime, drawTime
    return snapped_point


def sample_snapped_points_affine_gamma(
    fx_values,
    alpha,
    sigma,
    bitbuf,
    gamma_a=0.0,
    gamma_b=0.0,
    start_index=0,
    symmetric=False,
):
    if not symmetric:
        raise ValueError("Asymmetrical snapped sampling is no longer supported")

    snapped = np.empty(len(fx_values), dtype=np.float64)
    for i, fx in enumerate(fx_values):
        gamma_i = gamma_a * (start_index + i) + gamma_b
        snapped[i] = sample_snapped_point(
            fx=float(fx),
            alpha=alpha,
            gamma=gamma_i,
            sigma=sigma,
            bitbuf=bitbuf,
            symmetric=True,
            timings=False,
        )
    return snapped


def fill_snapped_points_affine_gamma(
    fx_values,
    snapped_out,
    alpha,
    sigma,
    bitbuf,
    gamma_a=0.0,
    gamma_b=0.0,
    start_index=0,
    symmetric=False,
):
    if not symmetric:
        raise ValueError("Asymmetrical snapped sampling is no longer supported")

    for i, fx in enumerate(fx_values):
        gamma_i = gamma_a * (start_index + i) + gamma_b
        snapped_out[i] = sample_snapped_point(
            fx=float(fx),
            alpha=alpha,
            gamma=gamma_i,
            sigma=sigma,
            bitbuf=bitbuf,
            symmetric=True,
            timings=False,
        )
