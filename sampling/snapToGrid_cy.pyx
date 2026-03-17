import numpy as np
import time
cimport numpy as cnp
from libc.math cimport floor, isfinite
from libc.stdint cimport int64_t

from knuthYao_cy cimport knuth_yao_redraw
from buildDiscreteGaussian_cy cimport (
    build_discrete_gaussian_asymmetrical,
    cached_build_discrete_gaussian_symmetrical,
    build_discrete_gaussian_symmetrical
)
from knuthYao_cy import cached_build_probability_matrix


def sample_snapped_point(
    double fx,
    double alpha,
    double gamma,
    double sigma,
    object bitbuf,
    bint symmetric=False,
    bint verbose=False,
    bint timings=False
):
    cdef:
        double m, r, distribution_scale
        int start_k = 0
        int neg_k = 0
        int pos_k = 0
        int neg_k_max, pos_k_max, k_max
        double mass_threshold = 0.95

        double buildTime = 0.0
        double buildMatrixTime = 0.0
        double drawTime = 0.0

        object outcomes, probabilities
        object P
        int idx
        double sampled_k
        double snapped_point

        double startTime

    # compute m and r
    m = floor(fx / alpha - gamma + 0.5)
    r = (fx / alpha - gamma) - m
    distribution_scale = alpha / sigma

    cdef object direction = "both"

    while True:
        neg_k_max = 0
        pos_k_max = 0
        k_max = 0

        startTime = time.perf_counter()

        if symmetric:
            outcomes, probabilities, k_max = cached_build_discrete_gaussian_symmetrical(
                r=r,
                start_k=start_k,
                direction=direction,
                distribution_scale=distribution_scale,
                mass_threshold=mass_threshold
            )
        else:
            outcomes, probabilities, neg_k_max, pos_k_max = build_discrete_gaussian_asymmetrical(
                r=r,
                pos_k=pos_k,
                neg_k=neg_k,
                direction=direction,
                mass_threshold=mass_threshold,
                distribution_scale=distribution_scale
            )

        buildTime += time.perf_counter() - startTime

        startTime = time.perf_counter()

        P = cached_build_probability_matrix(
            probabilities,
            max_bits=64,
            distribution_scale=distribution_scale,
            r=r,
            mass_threshold=mass_threshold,
            start_k=start_k,
            direction=direction
        )

        buildMatrixTime += time.perf_counter() - startTime

        startTime = time.perf_counter()

        idx = knuth_yao_redraw(bitbuf, P)
        drawTime += time.perf_counter() - startTime

        sampled_k = outcomes[idx]

        if isfinite(sampled_k):
            break

        if sampled_k > 0:  # +inf
            direction = "pos"
            start_k = k_max + 1
            pos_k = pos_k_max + 1

        else:  # -inf
            direction = "neg"
            start_k = k_max + 1
            neg_k = neg_k_max + 1

    snapped_point = (m + sampled_k + gamma) * alpha

    if timings:
        return snapped_point, buildTime, buildMatrixTime, drawTime
    else:
        return snapped_point