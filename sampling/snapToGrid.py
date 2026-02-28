import numpy as np
import torchcsprng as csprng
from BitStream import GPUBitBuffer
import scipy.stats as stats
from knuthYao import build_probability_matrix, knuth_yao_redraw

gen = csprng.create_random_device_generator("/dev/random")
bitbuf = GPUBitBuffer(gen, words_per_batch=1 << 16)

def sample_snapped_point(fx, alpha, gamma, sensitivity):
    m = np.floor(fx / alpha - gamma + 0.5)
    r = (fx / alpha - gamma) - m

    start_k = 0
    direction = "both"

    while True:
        # Build appropriate distribution slice
        outcomes, probabilities, k_max = build_discrete_gaussian(
            alpha,
            sensitivity,
            r=r,
            start_k=start_k,
            direction=direction
        )

        P = build_probability_matrix(probabilities, max_bits=64)
        idx = knuth_yao_redraw(bitbuf, P)
        sampled_k = outcomes[idx]

        # If finite done
        if np.isfinite(sampled_k):
            break

        # Otherwise we hit tail update slice and repeat
        if np.isposinf(sampled_k):
            print("Hit positive tail")
            direction = "pos"
            start_k = k_max + 1

        elif np.isneginf(sampled_k):
            print("Hit negative tail")
            direction = "neg"
            start_k = k_max + 1

    snapped_point = (m + sampled_k + gamma) * alpha

    print(f"fx: {fx}, m: {m}, r: {r:.4f}, sampled_k: {sampled_k}, snapped_point: {snapped_point:.4f}")

    return snapped_point

def p_k(alpha, sigma, r, k):
    return stats.norm.cdf((k - r + 0.5) * alpha, scale=sigma) - stats.norm.cdf((k - r - 0.5) * alpha, scale=sigma)

def tail_mass_pos(alpha, sigma, r, K):
    return 1.0 - stats.norm.cdf((K + 0.5 - r) * alpha, scale=sigma)

def tail_mass_neg(alpha, sigma, r, K):
    return stats.norm.cdf((-(K + 0.5) - r) * alpha, scale=sigma)

# def build_discrete_gaussian(alpha, sigma, r=0.0, mass_threshold=0.99):
#     outcomes = []
#     probabilities = []

#     cum_prob = 0.0
#     k = 0

#     while cum_prob < mass_threshold:
#         # Positive side
#         p_pos = p_k(alpha, sigma, r, k)

#         if p_pos > 0:
#             outcomes.append(k)
#             probabilities.append(p_pos)
#             cum_prob += p_pos

#         # Negative side (skip 0 because already added)
#         if k != 0:
#             p_neg = p_k(alpha, sigma, r, -k)

#             if p_neg > 0:
#                 outcomes.append(-k)
#                 probabilities.append(p_neg)
#                 cum_prob += p_neg

#         k += 1
    
#     outcomes.append(-np.inf)
#     probabilities.append(tail_mass_neg(alpha, sigma, r, k - 1))
#     cum_prob += probabilities[-1]
#     outcomes.append(np.inf)
#     probabilities.append(tail_mass_pos(alpha, sigma, r, k - 1))

#     probabilities = np.array(probabilities)
#     probabilities /= probabilities.sum()

#     cum = 0
#     for o, p in zip(outcomes, probabilities):
#         cum += p
#         print(f"Outcome: {o:>6}, Probability: {p:.6f}, Cumulative: {cum:.6f}")

#     return outcomes, probabilities
def build_discrete_gaussian(alpha, sigma, r=0.0,
                            mass_threshold=0.99,
                            start_k=0,
                            direction="both"):

    outcomes = []
    probabilities = []

    cum_prob = 0.0
    k = start_k

    if direction == "both":
        # symmetric expansion around 0
        k = 0
        while cum_prob < mass_threshold:
            p_pos = p_k(alpha, sigma, r, k)
            if p_pos > 0:
                outcomes.append(k)
                probabilities.append(p_pos)
                cum_prob += p_pos

            if k != 0:
                p_neg = p_k(alpha, sigma, r, -k)
                if p_neg > 0:
                    outcomes.append(-k)
                    probabilities.append(p_neg)
                    cum_prob += p_neg

            k += 1

        K = k - 1
        outcomes.append(-np.inf)
        probabilities.append(tail_mass_neg(alpha, sigma, r, K))
        outcomes.append(np.inf)
        probabilities.append(tail_mass_pos(alpha, sigma, r, K))

    elif direction == "pos":
        # total unconditional tail mass
        total_tail = tail_mass_pos(alpha, sigma, r, start_k - 1)

        if total_tail <= 0:
            raise RuntimeError("Positive tail mass is zero")

        cum_prob = 0.0
        k = start_k

        while cum_prob < mass_threshold:
            p = p_k(alpha, sigma, r, k) # P(A given Tail) = (P(A and Tail)) / P(tail) ?

            if p > 0:
                # CONDITION HERE
                p_cond = p / total_tail
                outcomes.append(k)
                probabilities.append(p_cond)
                cum_prob += p_cond

            k += 1

        K = k - 1

        # remaining conditional mass
        remaining = max(0.0, 1.0 - cum_prob)
        outcomes.append(np.inf)
        probabilities.append(remaining)

    elif direction == "neg":
        total_tail = tail_mass_neg(alpha, sigma, r, start_k - 1)

        if total_tail <= 0:
            raise RuntimeError("Negative tail mass is zero")

        cum_prob = 0.0
        k = start_k

        while cum_prob < mass_threshold:
            p = p_k(alpha, sigma, r, -k) # P(A given Tail) = (P(A and Tail)) / P(tail) ?

            if p > 0:
                p_cond = p / total_tail
                outcomes.append(-k)
                probabilities.append(p_cond)
                cum_prob += p_cond

            k += 1

        K = k - 1

        remaining = max(0.0, 1.0 - cum_prob)
        outcomes.append(-np.inf)
        probabilities.append(remaining)

    probabilities = np.array(probabilities, dtype=float)
    probabilities /= probabilities.sum()

    return outcomes, probabilities, k

sample_snapped_point(fx=10.0, alpha=1.0, gamma=0.3, sensitivity=1.0)