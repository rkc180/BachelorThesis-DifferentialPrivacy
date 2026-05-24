from pythonNew.cdfHelpers import p_k_fast_inlined, tail_mass_pos_fast_simple, tail_mass_neg_fast_simple
import math
import time

DIRECTION_BOTH = 0
DIRECTION_POS = 1
DIRECTION_NEG = 2
SQRT2 = math.sqrt(2.0)
INV_SQRT2 = 1.0 / math.sqrt(2.0)
INF = math.inf

def build_discrete_gaussian_symmetrical(r, mass_threshold=0.99, start_k=0, direction=DIRECTION_BOTH, distribution_scale=0.0):
    if direction == DIRECTION_BOTH:
        outcomes, probs, last_k = expand_two_sided_symmetric(
            distribution_scale, r, mass_threshold
        )
    else:
        outcomes, probs, last_k = expand_one_sided(
            distribution_scale, r, start_k, direction, mass_threshold
        )

    return outcomes, probs, last_k


def expand_two_sided_adaptive(scale, r, mass_threshold):
    outcomes = []
    probabilities = []

    cum_prob = 0.0

    # Always include k = 0 first.
    # This is the center bucket and, for your setup, the natural starting point.
    a = (0 - r + 0.5) * scale
    b = (0 - r - 0.5) * scale
    p0 = 0.5 * (math.erf(a / SQRT2) - math.erf(b / SQRT2))

    outcomes.append(0)
    probabilities.append(p0)
    cum_prob += p0

    next_pos_k = 1
    next_neg_abs_k = 1

    last_pos_k = 0
    last_neg_k = 0

    while cum_prob < mass_threshold:
        # Candidate on the positive side: +next_pos_k
        a = (next_pos_k - r + 0.5) * scale
        b = (next_pos_k - r - 0.5) * scale
        p_pos = 0.5 * (math.erf(a / SQRT2) - math.erf(b / SQRT2))

        # Candidate on the negative side: -next_neg_abs_k
        neg_k = -next_neg_abs_k
        c = (neg_k - r + 0.5) * scale
        d = (neg_k - r - 0.5) * scale
        p_neg = 0.5 * (math.erf(c / SQRT2) - math.erf(d / SQRT2))

        if p_pos >= p_neg:
            outcomes.append(next_pos_k)
            probabilities.append(p_pos)
            cum_prob += p_pos

            last_pos_k = next_pos_k
            next_pos_k += 1

        else:
            outcomes.append(neg_k)
            probabilities.append(p_neg)
            cum_prob += p_neg

            last_neg_k = next_neg_abs_k
            next_neg_abs_k += 1

    neg_tail = tail_mass_neg_fast_simple(scale, r, last_neg_k)
    pos_tail = tail_mass_pos_fast_simple(scale, r, last_pos_k)

    outcomes.append(-INF)
    probabilities.append(neg_tail)

    outcomes.append(INF)
    probabilities.append(pos_tail)

    # Check that probabilities sum to 1 (within some tolerance lower than 1 since we cannot allow bigger than 1)
    total_prob = sum(probabilities)
    if total_prob > 1.0:
        raise RuntimeError(f"Total probability exceeds 1: {total_prob:.6f}")

    return outcomes, probabilities, last_neg_k, last_pos_k

def expand_two_sided_symmetric(scale, r, mass_threshold):
    # print(f"Expanding two-sided symmetric with scale={scale}, r={r}, mass_threshold={mass_threshold}")
    outcomes = []
    probabilities = []

    cum_prob = 0.0
    k = 0 # Vi starter altid ved 0 og udvider så i begge retninger, make sure to explain why in report. = is the most likely with formel guarentee
    while cum_prob < mass_threshold: # evt. som standard tilføj 5 elementer og så tjek mass_threshold og så evt. fortsæt så kan vi vectorize selve vectorize mange kald.
        # p_pos = p_k_fast_inlined(scale, r, k)
        # Compute p_pos inlined for speed
        a = (k - r + 0.5) * scale
        b = (k - r - 0.5) * scale
        p_pos = 0.5 * ((math.erf(a * INV_SQRT2)) - (math.erf(b * INV_SQRT2)))

        # if p_pos > 0.0:
        outcomes.append(k)
        probabilities.append(p_pos)
        cum_prob += p_pos

        if k != 0:
            # if r==0: # Optimization: only valid when r == 0
            #     p_neg = p_pos
            # else:
            #     p_neg = p_k(scale, r, -k)

            # p_neg = p_k_fast_inlined(scale, r, -k)
            # Compute p_neg inlined for speed
            neg_k = -k
            c = (neg_k - r + 0.5) * scale
            d = (neg_k - r - 0.5) * scale
            p_neg = 0.5 * ((math.erf(c * INV_SQRT2)) - (math.erf(d * INV_SQRT2)))

            # if p_neg > 0:
            outcomes.append(neg_k)
            probabilities.append(p_neg)
            cum_prob += p_neg

        k += 1

    last_k = k - 1

    # neg_tail = tail_mass_neg_fast_simple(scale, r, last_k)
    # pos_tail = tail_mass_pos_fast_simple(scale, r, last_k)

    # outcomes.append(-INF)
    # probabilities.append(neg_tail)

    # outcomes.append(INF)
    # probabilities.append(pos_tail)

    neg_tail = tail_mass_neg_fast_simple(scale, r, last_k)
    outcomes.append(-INF)
    probabilities.append(neg_tail)

    pos_tail = 1 - sum(probabilities)
    outcomes.append(INF)
    probabilities.append(pos_tail)

    # print(outcomes)

    return outcomes, probabilities, last_k

  
def expand_one_sided(scale, r, start_k, direction, mass_threshold):
    if direction == DIRECTION_POS:
        tail_mass = tail_mass_pos_fast_simple(scale, r, start_k - 1) # Evt. inline disse for speed
        sign = 1
        tail_outcome = INF
    else:
        tail_mass = tail_mass_neg_fast_simple(scale, r, start_k - 1)
        sign = -1
        tail_outcome = -INF
        
    # if tail_mass < 0:
    #     raise RuntimeError(f"Tail mass is negative: {tail_mass:.6f}")

    outcomes = []
    probabilities = []

    cum_prob = 0.0
    k = start_k
    inv_tail_mass = 1.0 / tail_mass
    while cum_prob < mass_threshold:
        # p = p_k_fast_inlined(scale, r, sign * k)
        sign_k = sign * k
        a = (sign_k - r + 0.5) * scale
        b = (sign_k - r - 0.5) * scale
        p = 0.5 * ((math.erf(a * INV_SQRT2)) - (math.erf(b * INV_SQRT2)))
        # if p > 0.0:
        p_cond = p * inv_tail_mass # tail_mass # Conditional probability given that we are in the tail
        outcomes.append(sign * k)
        probabilities.append(p_cond)
        cum_prob += p_cond

        k += 1

    remaining = 1.0 - cum_prob
    # if remaining < 0:
        # remaining = 0.0

    outcomes.append(tail_outcome)
    probabilities.append(remaining)

    # for prob, outcome in zip(probabilities, outcomes):
    #     print(f"Outcome: {outcome}, Probability: {prob:.20f}")

    return outcomes, probabilities, k - 1

def expand_two_sided_symmetric_noOPT(scale, r, mass_threshold):
    outcomes = []
    probabilities = []

    # Local bindings are slightly faster inside loops
    # p_k = p_k_fast_inlined
    # outcome_append = outcomes.append
    # probs_append = probabilities.append

    cum_prob = 0.0
    k = 0 # Vi starter altid ved 0 og udvider så i begge retninger, make sure to explain why in report. = is the most likely with formel guarentee
    while cum_prob < mass_threshold: # evt. som standard tilføj 5 elementer og så tjek mass_threshold og så evt. fortsæt så kan vi vectorize selve vectorize mange kald.
        p_pos = p_k_fast_inlined(scale, r, k)

        # if p_pos > 0.0:
        outcomes.append(k)
        probabilities.append(p_pos)
        cum_prob += p_pos

        if k != 0:
            # if r==0: # Optimization: only valid when r == 0
            #     p_neg = p_pos
            # else:
            #     p_neg = p_k(scale, r, -k)

            p_neg = p_k_fast_inlined(scale, r, -k)

            # if p_neg > 0:
            outcomes.append(-k)
            probabilities.append(p_neg)
            cum_prob += p_neg

        k += 1

    last_k = k - 1

    # Add tails
    neg_tail = tail_mass_neg_fast_simple(scale, r, last_k)
    pos_tail = tail_mass_pos_fast_simple(scale, r, last_k)

    outcomes.append(-INF)
    probabilities.append(neg_tail)

    outcomes.append(INF)
    probabilities.append(pos_tail)

    # # Add tail
    # outcomes, probabilities = append_tail(outcomes, probabilities, scale, r, k - 1, k - 1)

    return outcomes, probabilities, last_k

def expand_one_sided_noOPT(scale, r, start_k, direction, mass_threshold):
    # tail_mass = 0.0
    # sign = 0
    # cum_prob = 0.0
    # k = start_k
    # p = 0.0
    # p_cond = 0.0
    # remaining = 0.0

    if direction == DIRECTION_POS:
        tail_mass = tail_mass_pos_fast_simple(scale, r, start_k - 1)
        sign = 1
        tail_outcome = INF
    else:
        tail_mass = tail_mass_neg_fast_simple(scale, r, start_k - 1)
        sign = -1
        tail_outcome = -INF
        
    # if tail_mass < 0:
    #     raise RuntimeError(f"Tail mass is negative: {tail_mass:.6f}")

    outcomes = []
    probabilities = []


    cum_prob = 0.0
    k = start_k
    while cum_prob < mass_threshold:
        p = p_k_fast_inlined(scale, r, sign * k)
        if p > 0.0:
            p_cond = p / tail_mass # tail_mass # Conditional probability given that we are in the tail
            outcomes.append(sign * k)
            probabilities.append(p_cond)
            cum_prob += p_cond

        k += 1

    remaining = 1.0 - cum_prob
    if remaining < 0:
        remaining = 0.0

    outcomes.append(tail_outcome)
    probabilities.append(remaining)

    return outcomes, probabilities, k - 1


# def append_tail(outcomes, probabilities, scale, r, neg_k=-1, pos_k=-1):
#     if neg_k != -1:
#         outcomes.append(-math.inf)
#         probabilities.append(tail_mass_neg_fast_simple(scale, r, neg_k))

#     if pos_k != -1:
#         outcomes.append(math.inf)
#         probabilities.append(tail_mass_pos_fast_simple(scale, r, pos_k))
#     return outcomes, probabilities


# torch.set_printoptions(sci_mode=False)
# outcomes, probs, last_k = build_discrete_gaussian_symmetrical(r=1.0, mass_threshold=0.99, start_k=0, direction="both", distribution_scale=2.0)
# print("Outcomes:", outcomes)
# print("Probabilities:", probs)
# print("Sum of probabilities:", probs.sum().item())
# print("Last k:", last_k)

def test_one_sided_speed():
    scale = 2.0
    r = 0.256
    start_k = 0
    mass_threshold = 0.99
    N = 10_000_000

    # Warmup
    expand_one_sided(scale, r, start_k, DIRECTION_POS, mass_threshold)
    expand_one_sided(scale, r, start_k, DIRECTION_NEG, mass_threshold)
    expand_one_sided_noOPT(scale, r, start_k, DIRECTION_POS, mass_threshold)
    expand_one_sided_noOPT(scale, r, start_k, DIRECTION_NEG, mass_threshold)

    # Correctness check
    opt_pos = expand_one_sided(scale, r, start_k, DIRECTION_POS, mass_threshold)
    old_pos = expand_one_sided_noOPT(scale, r, start_k, DIRECTION_POS, mass_threshold)
    opt_neg = expand_one_sided(scale, r, start_k, DIRECTION_NEG, mass_threshold)
    old_neg = expand_one_sided_noOPT(scale, r, start_k, DIRECTION_NEG, mass_threshold)

    print("Same pos outcomes:", opt_pos[0] == old_pos[0])
    print("Same neg outcomes:", opt_neg[0] == old_neg[0])

    # Optimized positive
    start = time.perf_counter()
    for _ in range(N):
        expand_one_sided(scale, r, start_k, DIRECTION_POS, mass_threshold)
    time_pos = time.perf_counter() - start

    # Non-optimized positive
    start = time.perf_counter()
    for _ in range(N): 
        expand_one_sided_noOPT(scale, r, start_k, DIRECTION_POS, mass_threshold)
    time_pos_noOPT = time.perf_counter() - start

    # Optimized negative
    start = time.perf_counter()
    for _ in range(N):
        expand_one_sided(scale, r, start_k, DIRECTION_NEG, mass_threshold)
    time_neg = time.perf_counter() - start

    # Non-optimized negative
    start = time.perf_counter()
    for _ in range(N):
        expand_one_sided_noOPT(scale, r, start_k, DIRECTION_NEG, mass_threshold)
    time_neg_noOPT = time.perf_counter() - start

    print(f"{'Method':<32} {'Total time':>12} {'Avg time':>12}")
    print("-" * 60)
    print(f"{'one-sided positive OPT':<32} {time_pos:>12.6f}s {time_pos / N:>12.9f}s")
    print(f"{'one-sided positive no OPT':<32} {time_pos_noOPT:>12.6f}s {time_pos_noOPT / N:>12.9f}s")
    print(f"{'one-sided negative OPT':<32} {time_neg:>12.6f}s {time_neg / N:>12.9f}s")
    print(f"{'one-sided negative no OPT':<32} {time_neg_noOPT:>12.6f}s {time_neg_noOPT / N:>12.9f}s")

    print()
    print("Speedup positive:", time_pos_noOPT / time_pos)
    print("Speedup negative:", time_neg_noOPT / time_neg)

def test_two_sided_speed():
    scale = 2.0
    r = 0.256
    start_k = 0
    mass_threshold = 0.99
    N = 1_000_000

    # Warmup
    expand_two_sided_symmetric(scale, r, mass_threshold)
    expand_two_sided_symmetric_noOPT(scale, r, mass_threshold)

    # Correctness check
    opt = expand_two_sided_symmetric(scale, r, mass_threshold)
    old = expand_two_sided_symmetric_noOPT(scale, r, mass_threshold)

    print("Same outcomes:", opt[0] == old[0])
    print("Same probabilities:", opt[1] == old[1])

    # Non-optimized
    start = time.perf_counter()
    for _ in range(N):
        expand_two_sided_symmetric_noOPT(scale, r, mass_threshold)
    time_noOPT = time.perf_counter() - start

    # Optimized
    start = time.perf_counter()
    for _ in range(N):
        expand_two_sided_symmetric(scale, r, mass_threshold)
    time_opt = time.perf_counter() - start


    print(f"{'Method':<32} {'Total time':>12} {'Avg time':>12}")
    print("-" * 60)
    print(f"{'two-sided symmetric OPT':<32} {time_opt:>12.6f}s {time_opt / N:>12.9f}s")
    print(f"{'two-sided symmetric no OPT':<32} {time_noOPT:>12.6f}s {time_noOPT / N:>12.9f}s")

    print("Speedup of two-sided symmetric OPT over no OPT:", time_noOPT / time_opt)

if __name__ == "__main__":
    # test_one_sided_speed()
    test_two_sided_speed()