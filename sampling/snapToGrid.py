import time

import numpy as np
import torchcsprng as csprng
from BitStream import GPUBitBuffer
from knuthYao_cy import build_probability_matrix, knuth_yao_redraw
from buildDiscreteGaussian_cy import build_discrete_gaussian_asymmetrical, build_discrete_gaussian_symmetrical

gen = csprng.create_random_device_generator("/dev/random")
bitbuf = GPUBitBuffer(gen, words_per_batch=1 << 16)

def sample_snapped_point(fx, alpha, gamma, sigma, symmetric=False, verbose=False):
    m = np.floor(fx / alpha - gamma + 0.5)
    r = (fx / alpha - gamma) - m
    distribution_scale = alpha / sigma

    start_k = 0
    neg_k = 0
    pos_k = 0
    direction = "both"

    while True:
        neg_k_max, pos_k_max, k_max = 0, 0, 0
        # Build appropriate distribution slice
        if symmetric:
            outcomes, probabilities, k_max = build_discrete_gaussian_symmetrical(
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
                mass_threshold=0.95,
                distribution_scale=distribution_scale
            )

        if verbose:
            print("Outcomes and probabilities")
            print(f"{'k':>10} | {'p':>14}")
            print("-" * 27)
            for o, p in zip(outcomes, probabilities):
                print(f"{str(o):>10} | {p:14.8f}")

        P = build_probability_matrix(probabilities, max_bits=64)
        idx = knuth_yao_redraw(bitbuf, P)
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

    return snapped_point

#sample_snapped_point(fx=10.0, alpha=4, gamma=0.3, sensitivity=1.5, symmetric=True, verbose=True)
start_time = time.perf_counter()
n = 50000
a = np.random.rand()
b = np.random.rand()
epsilon = 1
delta = 1e-5
sensitivity = 1
sigma = (np.sqrt(2 * np.log(1.25 / delta)) * sensitivity) / epsilon
for i in range(n):
    gamma = (a * i + b) # % 1 can be left out since we both add and subtract it, so it cancels out
    sample_snapped_point(fx=np.random.randint(-20, 20), alpha=2, gamma=gamma, sigma=sigma, symmetric=True)
end_time = time.perf_counter()
print(f"Bits used: {bitbuf.bits_used / n:.2f} bits/sample")
print(f"Time taken: {end_time - start_time:.2f} seconds")