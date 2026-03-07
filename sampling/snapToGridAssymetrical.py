import time

import numpy as np
import torchcsprng as csprng
from BitStream import GPUBitBuffer
from knuthYao import build_probability_matrix, knuth_yao_redraw
from cdfHelpers import p_k, tail_mass_pos, tail_mass_neg

gen = csprng.create_random_device_generator("/dev/random")
bitbuf = GPUBitBuffer(gen, words_per_batch=1 << 16)

def sample_snapped_point(fx, alpha, gamma, sensitivity, verbose=False):
    m = np.floor(fx / alpha - gamma + 0.5)
    r = (fx / alpha - gamma) - m
    distribution_scale = alpha / sensitivity

    direction = "both"
    neg_k = 0
    pos_k = 0

    while True:
        # Build appropriate distribution slice
        outcomes, probabilities, neg_k_max, pos_k_max = build_discrete_gaussian(
            alpha,
            sensitivity,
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
            pos_k = pos_k_max + 1

        elif np.isneginf(sampled_k):
            if verbose:
                print("Hit negative tail")
            direction = "neg"
            neg_k = neg_k_max + 1

    snapped_point = (m + sampled_k + gamma) * alpha

    if verbose:
        print(f"fx: {fx}, m: {m}, r: {r:.4f}, sampled_k: {sampled_k}, snapped_point: {snapped_point:.4f}")

    return snapped_point

def build_discrete_gaussian(alpha, sigma, r=0.0,
                            mass_threshold=0.99,
                            pos_k=0, neg_k=0,
                            direction="both", distribution_scale=None):
    if distribution_scale is None: # Safe default to original scale if not provided
        distribution_scale = alpha / sigma

    outcomes = []
    probabilities = []

    cum_prob = 0.0

    if direction == "both":
        # Always include 0 first
        if pos_k == 0 and neg_k == 0:
            p0 = p_k(distribution_scale, r, 0)
            outcomes.append(0)
            probabilities.append(p0)
            cum_prob += p0
            pos_k = 1
            neg_k = 1
        while cum_prob < mass_threshold:
            p_pos = p_k(distribution_scale, r, pos_k)
            p_neg = p_k(distribution_scale, r, -neg_k)

            if p_pos >= p_neg:
                outcomes.append(pos_k)
                probabilities.append(p_pos)
                cum_prob += p_pos
                pos_k += 1
            else:
                outcomes.append(-neg_k)
                probabilities.append(p_neg)
                cum_prob += p_neg
                neg_k += 1

        outcomes.append(-np.inf)
        probabilities.append(tail_mass_neg(distribution_scale, r, neg_k - 1)) # k - 1 because we post increment k in the loop
        outcomes.append(np.inf)
        probabilities.append(tail_mass_pos(distribution_scale, r, pos_k - 1)) # k - 1 because we post increment k in the loop

    elif direction == "pos":
        # total unconditional tail mass
        total_tail = tail_mass_pos(distribution_scale, r, pos_k - 1)

        if total_tail <= 0:
            raise RuntimeError("Positive tail mass is zero")

        cum_prob = 0.0

        while cum_prob < mass_threshold:
            p = p_k(distribution_scale, r, pos_k)

            if p > 0:
                p_cond = p / total_tail
                outcomes.append(pos_k)
                probabilities.append(p_cond)
                cum_prob += p_cond

            pos_k += 1

        # remaining conditional mass
        remaining = max(0.0, 1.0 - cum_prob)
        outcomes.append(np.inf)
        probabilities.append(remaining)
        

    elif direction == "neg":
        total_tail = tail_mass_neg(distribution_scale, r, neg_k - 1)

        if total_tail <= 0:
            raise RuntimeError("Negative tail mass is zero")

        cum_prob = 0.0

        while cum_prob < mass_threshold:
            p = p_k(distribution_scale, r, -neg_k)

            if p > 0:
                p_cond = p / total_tail
                outcomes.append(-neg_k)
                probabilities.append(p_cond)
                cum_prob += p_cond

            neg_k += 1

        remaining = max(0.0, 1.0 - cum_prob)
        outcomes.append(-np.inf)
        probabilities.append(remaining)

    probabilities = np.array(probabilities, dtype=float)
    probabilities /= probabilities.sum()

    return outcomes, probabilities, neg_k - 1, pos_k - 1

sample_snapped_point(fx=10.0, alpha=4, gamma=0.3, sensitivity=1.5, verbose=True)
start_time = time.perf_counter()
n = 100000
for _ in range(n):
    sample_snapped_point(fx=np.random.randint(-20, 20), alpha=4, gamma=0.3, sensitivity=2)
end_time = time.perf_counter()
print(f"Bits used: {bitbuf.bits_used / n:.2f} bits/sample")
print(f"Time taken: {end_time - start_time:.2f} seconds")