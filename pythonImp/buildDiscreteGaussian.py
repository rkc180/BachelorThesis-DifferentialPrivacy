from pythonImp.cdfHelpers import tail_mass_pos_fast_simple, tail_mass_neg_fast_simple
import math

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


def build_discrete_gaussian_asymmetrical(r, mass_threshold=0.99, start_k=0, direction=DIRECTION_BOTH, distribution_scale=0.0):
    if direction == DIRECTION_BOTH:
        outcomes, probs, last_k = expand_two_sided_greedy(
            distribution_scale, r, mass_threshold
        )
    else:
        outcomes, probs, last_k = expand_one_sided(
            distribution_scale, r, start_k, direction, mass_threshold
        )

    return outcomes, probs, last_k


def _p_k(scale, r, k):
    hi = (k - r + 0.5) * scale
    lo = (k - r - 0.5) * scale
    inv_sqrt2 = INV_SQRT2

    if lo >= 0.0:
        p = 0.5 * (math.erfc(lo * inv_sqrt2) - math.erfc(hi * inv_sqrt2))
    elif hi <= 0.0:
        p = 0.5 * (math.erfc(-hi * inv_sqrt2) - math.erfc(-lo * inv_sqrt2))
    else:
        p = 0.5 * (math.erf(hi * inv_sqrt2) - math.erf(lo * inv_sqrt2))

    return max(0.0, p)


def expand_two_sided_greedy(scale, r, mass_threshold):
    outcomes = []
    probabilities = []

    mode_k = math.floor(r + 0.5)
    left_k = mode_k - 1
    right_k = mode_k + 1
    min_k = mode_k
    max_k = mode_k

    p = _p_k(scale, r, mode_k)
    outcomes.append(mode_k)
    probabilities.append(p)
    cum_prob = p

    while cum_prob < mass_threshold:
        p_left = _p_k(scale, r, left_k)
        p_right = _p_k(scale, r, right_k)

        if p_left >= p_right:
            outcomes.append(left_k)
            probabilities.append(p_left)
            cum_prob += p_left
            min_k = left_k
            left_k -= 1
        else:
            outcomes.append(right_k)
            probabilities.append(p_right)
            cum_prob += p_right
            max_k = right_k
            right_k += 1

    neg_tail = tail_mass_neg_fast_simple(scale, r, -min_k)
    outcomes.append(-INF)
    probabilities.append(neg_tail)

    pos_tail = max(0.0, 1.0 - sum(probabilities))
    outcomes.append(INF)
    probabilities.append(pos_tail)

    return outcomes, probabilities, max(abs(min_k), abs(max_k))



def expand_two_sided_symmetric(scale, r, mass_threshold):
    outcomes = []
    probabilities = []
    erf = math.erf
    erfc = math.erfc
    inv_sqrt2 = INV_SQRT2

    cum_prob = 0.0
    k = 0 # Always start at 0 since it is the most likely outcome
    while cum_prob < mass_threshold:
        hi = (k - r + 0.5) * scale
        lo = (k - r - 0.5) * scale

        if lo >= 0.0:
            p_pos = 0.5 * (erfc(lo * inv_sqrt2) - erfc(hi * inv_sqrt2))
        elif hi <= 0.0:
            p_pos = 0.5 * (erfc(-hi * inv_sqrt2) - erfc(-lo * inv_sqrt2))
        else:
            p_pos = 0.5 * (erf(hi * inv_sqrt2) - erf(lo * inv_sqrt2))
        if p_pos < 0.0:
            p_pos = 0.0

        # if p_pos > 0.0:
        outcomes.append(k)
        probabilities.append(p_pos)
        cum_prob += p_pos

        if k != 0:
            neg_k = -k
            hi = (neg_k - r + 0.5) * scale
            lo = (neg_k - r - 0.5) * scale

            if lo >= 0.0:
                p_neg = 0.5 * (erfc(lo * inv_sqrt2) - erfc(hi * inv_sqrt2))
            elif hi <= 0.0:
                p_neg = 0.5 * (erfc(-hi * inv_sqrt2) - erfc(-lo * inv_sqrt2))
            else:
                p_neg = 0.5 * (erf(hi * inv_sqrt2) - erf(lo * inv_sqrt2))

            if p_neg < 0.0:
                p_neg = 0.0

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

    pos_tail = max(0.0, 1.0 - sum(probabilities))
    outcomes.append(INF)
    probabilities.append(pos_tail)

    return outcomes, probabilities, last_k

  
def expand_one_sided(scale, r, start_k, direction, mass_threshold):
    if direction == DIRECTION_POS:
        tail_mass = tail_mass_pos_fast_simple(scale, r, start_k - 1)
        sign = 1
        tail_outcome = INF
    else:
        tail_mass = tail_mass_neg_fast_simple(scale, r, start_k - 1)
        sign = -1
        tail_outcome = -INF


    outcomes = []
    probabilities = []
    erf = math.erf
    erfc = math.erfc
    inv_sqrt2 = INV_SQRT2

    cum_prob = 0.0
    k = start_k
    inv_tail_mass = 1.0 / tail_mass
    while cum_prob < mass_threshold:
        sign_k = sign * k
        hi = (sign_k - r + 0.5) * scale
        lo = (sign_k - r - 0.5) * scale

        if lo >= 0.0:
            p = 0.5 * (erfc(lo * inv_sqrt2) - erfc(hi * inv_sqrt2))
        elif hi <= 0.0:
            p = 0.5 * (erfc(-hi * inv_sqrt2) - erfc(-lo * inv_sqrt2))
        else:
            p = 0.5 * (erf(hi * inv_sqrt2) - erf(lo * inv_sqrt2))

        if p < 0.0:
            p = 0.0

        p_cond = p * inv_tail_mass # tail_mass # Conditional probability given that we are in the tail
        remaining_mass = 1.0 - cum_prob
        if p_cond < 0.0:
            p_cond = 0.0
        elif p_cond > remaining_mass:
            p_cond = remaining_mass
        outcomes.append(sign_k)
        probabilities.append(p_cond)
        cum_prob += p_cond

        k += 1

    remaining = max(0.0, 1.0 - cum_prob)
    outcomes.append(tail_outcome)
    probabilities.append(remaining)

    return outcomes, probabilities, k - 1
