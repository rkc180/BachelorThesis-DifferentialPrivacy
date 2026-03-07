import torchcsprng as csprng
from BitStream import GPUBitBuffer
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

# gen = csprng.create_random_device_generator("/dev/random")
# bitbuf = GPUBitBuffer(gen, words_per_batch=1 << 16)

def knuth_yao_redraw(bitbuf, probability_matrix):
    rows, cols = probability_matrix.shape

    while True:  # retry loop
        d = 0

        for col in range(cols):
            r = bitbuf.next_bit()
            d = 2 * d + r

            for row in reversed(range(rows)): # From max to min
                d -= probability_matrix[row, col]
                if d < 0:
                    return row
        # If we exhaust all bits without returning, we need to redraw
        print("Redrawing due to insufficient bits")

def build_probability_matrix(probabilities, max_bits=32):
    # probs = np.array(probabilities, dtype=float)

    # # Safety check
    # if not np.isclose(probs.sum(), 1.0):
    #     raise ValueError("Probabilities must sum to 1. Summed to {}".format(probs.sum()))

    # n = len(probs)
    # matrix = np.zeros((n, max_bits), dtype=int)

    # # Copy probabilities so we can subtract bits iteratively
    # remaining = probs.copy()

    # for col in range(max_bits):
    #     # Multiply by 2 (shift left in binary)
    #     remaining *= 2

    #     # Extract integer part (0 or 1)
    #     bits = np.floor(remaining).astype(int)

    #     matrix[:, col] = bits

    #     # Remove integer part (keep fractional remainder)
    #     remaining -= bits

    # return matrix    
    probs = np.asarray(probabilities, dtype=np.float64)

    total = probs.sum()
    if not np.isclose(total, 1.0):
        raise ValueError(f"Probabilities must sum to 1. Summed to {total}")

    powers = 2.0 ** np.arange(1, max_bits + 1)

    # Broadcast multiply -> shape (n, max_bits)
    scaled = probs[:, None] * powers

    # Extract bits
    #matrix = (np.floor(scaled) % 2).astype(np.int8)
    matrix = (scaled.astype(np.uint64) & 1).astype(np.int8)

    return matrix

# probs = [0.5, 0.25, 0.25]

# P = build_probability_matrix(probs, max_bits=64)

# print(P)

# samples = []

# for _ in range(1000000):
#     sample = knuth_yao_redraw(bitbuf, P)
#     samples.append(sample)

# print(f"Sampling completed. Total samples: {len(samples):,.0f}")
# print(np.bincount(samples) / len(samples))
# print(f"{bitbuf.bits_used:,.0f} bits used")
# print("Average bits per sample:", bitbuf.bits_used / len(samples))
# print("Theoretical entropy:", -np.sum(probs * np.log2(probs)))