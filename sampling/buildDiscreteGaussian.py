from cdfHelpers import p_k, tail_mass_pos, tail_mass_neg
import numpy as np

def build_discrete_gaussian_symmetrical(
    r=0.0,
    mass_threshold=0.99,
    start_k=0,
    direction="both",
    distribution_scale=None,
):
    if direction == "both":
        outcomes, probs, last_k = _expand_two_sided_symmetric(
            distribution_scale, r, mass_threshold
        )
        return outcomes, np.array(probs, float), last_k

    else:
        outcomes, probs, last_k = _expand_one_sided(
            distribution_scale, r, start_k, direction, mass_threshold
        )
        return outcomes, np.array(probs, float), last_k


def build_discrete_gaussian_asymmetrical(
    r=0.0,
    mass_threshold=0.99,
    pos_k=0,
    neg_k=0,
    direction="both",
    distribution_scale=None,
):
    if direction == "both":
        outcomes, probs, neg_last, pos_last = _expand_two_sided_asymmetric(
            distribution_scale, r, mass_threshold, pos_k, neg_k
        )
        return outcomes, np.array(probs, float), neg_last, pos_last

    else:
        start_k = pos_k if direction == "pos" else neg_k
        outcomes, probs, last_k = _expand_one_sided(
            distribution_scale, r, start_k, direction, mass_threshold
        )

        if direction == "pos":
            return outcomes, np.array(probs, float), neg_k - 1, last_k
        else:
            return outcomes, np.array(probs, float), last_k, pos_k - 1


def _append_tail(outcomes, probabilities, scale, r, neg_k=None, pos_k=None):
    if neg_k is not None:
        outcomes.append(-np.inf)
        probabilities.append(tail_mass_neg(scale, r, neg_k))

    if pos_k is not None:
        outcomes.append(np.inf)
        probabilities.append(tail_mass_pos(scale, r, pos_k))


def _expand_one_sided(scale, r, start_k, direction, mass_threshold):
    """
    Expands either positive or negative side conditionally.
    Returns:
        outcomes, probabilities, last_k
    """

    if direction == "pos":
        tail_mass = tail_mass_pos(scale, r, start_k - 1)
        sign = +1
    else:
        tail_mass = tail_mass_neg(scale, r, start_k - 1)
        sign = -1

    if tail_mass < 0:
        raise RuntimeError(f"{direction.capitalize()} tail mass is negative: {tail_mass:.6f}")

    outcomes = []
    probabilities = []

    cum_prob = 0.0
    k = start_k

    while cum_prob < mass_threshold:
        p = p_k(scale, r, sign * k)

        if p > 0:
            p_cond = p / tail_mass
            outcomes.append(sign * k)
            probabilities.append(p_cond)
            cum_prob += p_cond

        k += 1

    # Remaining conditional mass
    remaining = max(0.0, 1.0 - cum_prob)
    outcomes.append(np.inf if direction == "pos" else -np.inf)
    probabilities.append(remaining)

    return outcomes, probabilities, k - 1


def _expand_two_sided_symmetric(scale, r, mass_threshold):
    """
    Symmetric expansion around zero.
    """
    outcomes = []
    probabilities = []

    cum_prob = 0.0
    k = 0

    while cum_prob < mass_threshold:
        p_pos = p_k(scale, r, k)
        if p_pos > 0:
            outcomes.append(k)
            probabilities.append(p_pos)
            cum_prob += p_pos

        if k != 0:
            p_neg = p_k(scale, r, -k)
            if p_neg > 0:
                outcomes.append(-k)
                probabilities.append(p_neg)
                cum_prob += p_neg

        k += 1

    _append_tail(outcomes, probabilities, scale, r, k - 1, k - 1)

    return outcomes, probabilities, k - 1


def _expand_two_sided_asymmetric(scale, r, mass_threshold, pos_k, neg_k):
    """
    Expands whichever side has larger next probability.
    """
    outcomes = []
    probabilities = []

    cum_prob = 0.0

    # Include zero if starting fresh
    if pos_k == 0 and neg_k == 0:
        p0 = p_k(scale, r, 0)
        outcomes.append(0)
        probabilities.append(p0)
        cum_prob += p0
        pos_k = 1
        neg_k = 1

    while cum_prob < mass_threshold:
        p_pos = p_k(scale, r, pos_k)
        p_neg = p_k(scale, r, -neg_k)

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

    _append_tail(outcomes, probabilities, scale, r,
                 neg_k - 1, pos_k - 1)

    return outcomes, probabilities, neg_k - 1, pos_k - 1