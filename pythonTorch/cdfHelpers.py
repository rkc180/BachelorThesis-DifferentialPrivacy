import torch
from torch.distributions.normal import Normal
from scipy.special import ndtr, erfc, erf # Maybe use vectorized versions of these for speedup later
import numpy as np
import math
import time


# Torch implementation
normal = Normal(0, 1)
def p_k(scale, r, k):
    a = (k - r + 0.5) * scale
    b = (k - r - 0.5) * scale
    return (normal.cdf(torch.tensor(a)) - normal.cdf(torch.tensor(b)))

def tail_mass_pos(scale, r, K):
    return (1.0 - normal.cdf(torch.tensor((K + 0.5 - r) * scale)))

def tail_mass_neg(scale, r, K):
    return normal.cdf(torch.tensor((- (K + 0.5) - r) * scale))



# 
SQRT2 = math.sqrt(2.0)
# def normal_sf_fast(x):
#     # Survival function: 1 - CDF(x)
#     # More stable than 1.0 - normal_cdf(x) for large positive x
#     return 0.5 * math.erfc(x / SQRT2)

# def normal_cdf_fast(x):
#     return 0.5 * (1.0 + math.erf(x / SQRT2))

# def p_k_fast(scale, r, k):
#     a = (k - r + 0.5) * scale
#     b = (k - r - 0.5) * scale
#     return normal_cdf_fast(a) - normal_cdf_fast(b)

def p_k_fast_inlined(scale, r, k):
    a = (k - r + 0.5) * scale
    b = (k - r - 0.5) * scale
    return 0.5 * ((math.erf(a / SQRT2)) - (math.erf(b / SQRT2))) # Dont use 1s as they cancel out



# # using erf
# def tail_mass_neg_fast(scale, r, K):
#     x = (-(K + 0.5) - r) * scale
#     return 0.5 * (1.0 + math.erf(x / SQRT2)) # normal_cdf_fast(x)

# using erfc
def tail_mass_pos_fast_simple(scale, r, K):
    x = (K + 0.5 - r) * scale
    return 0.5 * math.erfc(x / SQRT2)

def tail_mass_neg_fast_simple(scale, r, K):
    x = (K + 0.5 + r) * scale
    return 0.5 * math.erfc(x / SQRT2)




# Vectorized versions for arrays of k values
def vectorized_pk_ndtr(scale, r, k_values):
    a = (k_values - r + 0.5) * scale
    b = (k_values - r - 0.5) * scale
    return ndtr(a) - ndtr(b)

def test_cdf_implementations():
    N = 1000

    time_torch = 0
    time_fast = 0
    time_scipy = 0
    time_vectorized = 0

    x_values = [0.1 * i for i in range(-4, 4)]

    for _ in range(N):
        start = time.perf_counter()
        for x in x_values:
            cdf1 = normal.cdf(torch.tensor(x))
        time_torch += time.perf_counter() - start

        start = time.perf_counter()
        for x in x_values:
            cdf2 = 0.5 * (1.0 + math.erf(x / SQRT2)) # Math
        time_fast += time.perf_counter() - start

        start = time.perf_counter()
        for x in x_values:
            cdf3 = (erf(x / SQRT2) + 1.0)* 0.5 # Scipy
        time_scipy += time.perf_counter() - start

        start = time.perf_counter()
        cdf_vectorized = ndtr(x_values)
        time_vectorized += time.perf_counter() - start

    time_torch /= N
    time_fast /= N
    time_scipy /= N
    time_vectorized /= N

    assert abs(float(cdf1) - cdf2) < 1e-5 and abs(cdf2 - cdf3) < 1e-5 and abs(float(cdf1) - cdf3) < 1e-5, "CDF implementations do not match!"

    print(f"Time taken for torch: {time_torch:.6f} seconds")
    print(f"Time taken for fast:  {time_fast:.6f} seconds")
    print(f"Time taken for scipy: {time_scipy:.6f} seconds")
    print(f"Time taken for vectorized: {time_vectorized:.6f} seconds")

    print("Speedup fast over torch:", time_torch / time_fast)
    print("Speedup scipy over torch:", time_torch / time_scipy)
    print("Speedup vectorized over torch:", time_torch / time_vectorized) # We need to use vectorized versions!!! Implement this in building the gaussians

def test_p_k_implementations():
    N = 1_000

    time_torch = 0
    time_fast = 0
    time_fast_inlined = 0
    time_vectorized_ndtr = 0

    scale = 1.0
    r = 0.5

    k_values = [0.1 * i for i in range(-4,4)]
    k_values_np = np.array(k_values)

    # warp up   
    for k in k_values:
        p_k_fast(scale, r, k)

    for _ in range(N):


        start_old = time.perf_counter()
        for k in k_values:
            p1 = p_k(scale, r, k)
        time_torch += time.perf_counter() - start_old

        start_fast = time.perf_counter()
        for k in k_values:
            p2 = p_k_fast(scale, r, k)
        time_fast += time.perf_counter() - start_fast

        start_fast_inlined = time.perf_counter()
        for k in k_values:
            p3 = p_k_fast_inlined(scale, r, k)
        time_fast_inlined += time.perf_counter() - start_fast_inlined


        start_vectorized_ndtr = time.perf_counter()
        p5 = vectorized_pk_ndtr(scale, r, k_values_np)
        time_vectorized_ndtr += time.perf_counter() - start_vectorized_ndtr

        assert abs(float(p1) - p2) < 1e-5 and abs(float(p1) - p3) < 1e-5, f"p_k implementations do not match for k={k}!"

    time_torch /= N
    time_fast /= N
    time_fast_inlined /= N
    time_vectorized_ndtr /= N

    print(f"Time taken for torch: {time_torch:.6f} seconds")
    print(f"Time taken for fast:  {time_fast:.6f} seconds")
    print(f"Time taken for fast inlined: {time_fast_inlined:.6f} seconds")
    print(f"Time taken for vectorized ndtr: {time_vectorized_ndtr:.6f} seconds")

    print("Speedup fast over torch:", time_torch / time_fast)
    print("Speedup fast inlined over torch:", time_torch / time_fast_inlined)
    print("Speedup vectorized ndtr over torch:", time_torch / time_vectorized_ndtr)

def test_tail_mass_implementations():
    # Test for correctness first
    scale = 1.0
    r = 0.5
    K_values = [0.1 * i for i in range(-4, 4)]

    for K in K_values:
        tail_neg_fast = tail_mass_neg_fast(scale, r, K)
        tail_neg_fast_simple = tail_mass_neg_fast_simple(scale, r, K)
        assert abs(tail_neg_fast - tail_neg_fast_simple) < 1e-5, f"Tail mass neg implementations do not match for K={K}!"

    # Now test for speed
    N = 1_000
    time_tail_neg_fast = 0
    time_tail_pos_fast_simple = 0
    time_tail_neg_fast_simple = 0

    for _ in range(N):

        start1 = time.perf_counter()
        for K in K_values:
            tail_mass_neg_fast(scale, r, K)
        time_tail_neg_fast += time.perf_counter() - start1

        start2 = time.perf_counter()
        for K in K_values:
            tail_mass_pos_fast_simple(scale, r, K)
        time_tail_pos_fast_simple += time.perf_counter() - start2

        start3 = time.perf_counter()
        for K in K_values:
            tail_mass_neg_fast_simple(scale, r, K)
        time_tail_neg_fast_simple += time.perf_counter() - start3

    time_tail_neg_fast /= N
    time_tail_pos_fast_simple /= N
    time_tail_neg_fast_simple /= N

    print(f"Time taken for tail_mass_neg_fast: {time_tail_neg_fast:.6f} seconds")
    print(f"Time taken for tail_mass_pos_fast_simple: {time_tail_pos_fast_simple:.6f} seconds")
    print(f"Time taken for tail_mass_neg_fast_simple: {time_tail_neg_fast_simple:.6f} seconds")

    print("Speedup tail_mass_neg_fast_simple over tail_mass_neg_fast:", time_tail_neg_fast / time_tail_neg_fast_simple)


if __name__ == "__main__":
    # Speed test for normal CDF implementations
    # test_cdf_implementations()

    # Compare p_k implementations
    # test_p_k_implementations()

    # Compare tail mass implementations
    test_tail_mass_implementations()






