import time

import numpy as np
import math
import torchcsprng as csprng
from knuthYao_cy import cached_build_probability_matrix, knuth_yao_redraw
from buildDiscreteGaussian_cy import build_discrete_gaussian_asymmetrical, cached_build_discrete_gaussian_symmetrical

def sample_snapped_point(fx, alpha, gamma, sigma, bitbuf, symmetric=False, verbose=False, timings=False):
    m = math.floor(fx / alpha - gamma + 0.5)
    r = (fx / alpha - gamma) - m
    distribution_scale = alpha / sigma

    start_k = 0
    neg_k = 0
    pos_k = 0
    direction = "both"
    mass_threshold = 0.95

    buildTime = 0
    buildMatrixTime = 0
    drawTime = 0

    while True:
        neg_k_max, pos_k_max, k_max = 0, 0, 0
        # Build appropriate distribution slice
        startTime = time.perf_counter()
        if symmetric:
            outcomes, probabilities, k_max = cached_build_discrete_gaussian_symmetrical(
                r=r,
                start_k=start_k,
                direction=direction,
                distribution_scale=distribution_scale,
                mass_threshold=0.95
            )
        else:
            outcomes, probabilities, neg_k_max, pos_k_max = build_discrete_gaussian_asymmetrical(
                r=r,
                pos_k = pos_k,
                neg_k = neg_k,
                direction=direction,
                mass_threshold=mass_threshold,
                distribution_scale=distribution_scale
            )
        buildTime += time.perf_counter() - startTime

        if verbose:
            print("Outcomes and probabilities")
            print(f"{'k':>10} | {'p':>14}")
            print("-" * 27)
            for o, p in zip(outcomes, probabilities):
                print(f"{str(o):>10} | {p:14.8f}")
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
            if verbose:
                print("Hit positive tail")
            direction = "pos"
            start_k = k_max + 1
            pos_k = pos_k_max + 1

        elif np.isneginf(sampled_k):
            if verbose:
                print("Hit negative tail")
            direction = "neg"
            start_k = k_max + 1
            neg_k = neg_k_max + 1

    snapped_point = (m + sampled_k + gamma) * alpha

    if verbose:
        print(f"fx: {fx}, m: {m}, r: {r:.4f}, sampled_k: {sampled_k}, snapped_point: {snapped_point:.4f}")

    if timings:
        return snapped_point, buildTime, buildMatrixTime, drawTime
    else:
        return snapped_point