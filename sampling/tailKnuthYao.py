
import torchcsprng as csprng
from BitStream import GPUBitBuffer
from knuthYao import build_probability_matrix, knuth_yao_redraw
from collections import Counter
import numpy as np

N = 100

gen = csprng.create_random_device_generator("/dev/random")
bitbuf = GPUBitBuffer(gen, words_per_batch=1 << 16)
 
outcomes = ["-t", -1, 0, 1, "+t"]
probabilities = [0.05, 0.25, 0.4, 0.25, 0.05]

P = build_probability_matrix(probabilities, max_bits=64)

def tail_knuth_yao(bitbuf, probability_matrix, num_samples):
    samples = []
    for _ in range(num_samples):
        idx = knuth_yao_redraw(bitbuf, probability_matrix)
        samples.append(outcomes[idx])
    return samples

samples = tail_knuth_yao(bitbuf, P, num_samples=N)
freq = Counter(samples)
print("\nOutcome    Observed    Expected    Diff")
print("---------------------------------------------")

for i, outcome in enumerate(outcomes):
    observed = freq[outcome] / N
    expected = probabilities[i]
    diff = observed - expected

    print(f"{str(outcome):<8}  "
          f"{observed:>8.4f}  "
          f"{expected:>8.4f}  "
          f"{diff:>+8.4f}")