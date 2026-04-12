from sampling.cdfHelpers_cy cimport p_k, tail_mass_pos, tail_mass_neg
import numpy as np
cimport numpy as cnp
from libcpp.vector cimport vector
from libc.math cimport INFINITY
from sampling.dirToInt_cy cimport _direction_to_int


cdef inline cnp.ndarray[cnp.float64_t, ndim=1] _vector_to_ndarray(
    const vector[double]& values
):
    cdef Py_ssize_t n = values.size()
    cdef cnp.ndarray[cnp.float64_t, ndim=1] arr = np.empty(n, dtype=np.float64)
    cdef Py_ssize_t i

    for i in range(n):
        arr[i] = values[i]

    return arr

def build_discrete_gaussian_symmetrical(
    double r=0.0,
    double mass_threshold=0.99,
    int start_k=0,
    object direction="both",
    double distribution_scale=0.0
):
    return _build_discrete_gaussian_symmetrical(
        r=r,
        mass_threshold=mass_threshold,
        start_k=start_k,
        direction=_direction_to_int(direction),
        distribution_scale=distribution_scale
    )

cdef tuple _build_discrete_gaussian_symmetrical(
    double r=0.0,
    double mass_threshold=0.99,
    int start_k=0,
    int direction=DIR_BOTH,
    double distribution_scale=0.0
):
    cdef cnp.ndarray[cnp.float64_t, ndim=1] outcomes_np
    cdef cnp.ndarray[cnp.float64_t, ndim=1] probs_np
    cdef vector[double] outcomes
    cdef vector[double] probs

    if direction == DIR_BOTH:
        outcomes, probs, last_k = _expand_two_sided_symmetric(
            distribution_scale, r, mass_threshold
        )
    else:
        outcomes, probs, last_k = _expand_one_sided(
            distribution_scale, r, start_k, direction, mass_threshold
        )

    outcomes_np = _vector_to_ndarray(outcomes)
    probs_np = _vector_to_ndarray(probs)

    return outcomes_np, probs_np, last_k

def build_discrete_gaussian_asymmetrical(
    double r=0.0,
    double mass_threshold=0.99,
    int pos_k=0,
    int neg_k=0,
    object direction="both",
    double distribution_scale=0.0
):
    return _build_discrete_gaussian_asymmetrical(
        r=r,
        mass_threshold=mass_threshold,
        pos_k=pos_k,
        neg_k=neg_k,
        direction=_direction_to_int(direction),
        distribution_scale=distribution_scale
    )

cdef tuple _build_discrete_gaussian_asymmetrical(
    double r=0.0,
    double mass_threshold=0.99,
    int pos_k=0,
    int neg_k=0,
    int direction=DIR_BOTH,
    double distribution_scale=0.0
):
    cdef int start_k
    cdef cnp.ndarray[cnp.float64_t, ndim=1] outcomes_np
    cdef cnp.ndarray[cnp.float64_t, ndim=1] probs_np
    cdef vector[double] outcomes
    cdef vector[double] probs
    if direction == DIR_BOTH:
        outcomes, probs, neg_last, pos_last = _expand_two_sided_asymmetric(
            distribution_scale, r, mass_threshold, pos_k, neg_k
        )
        outcomes_np = _vector_to_ndarray(outcomes)
        probs_np = _vector_to_ndarray(probs)
        return outcomes_np, probs_np, neg_last, pos_last
    else:
        start_k = pos_k if direction == DIR_POS else neg_k

        outcomes, probs, last_k = _expand_one_sided(
            distribution_scale, r, start_k, direction, mass_threshold
        )
        outcomes_np = _vector_to_ndarray(outcomes)
        probs_np = _vector_to_ndarray(probs)

        if direction == DIR_POS:
            return outcomes_np, probs_np, neg_k - 1, last_k
        else:
            return outcomes_np, probs_np, last_k, pos_k - 1


cdef void _append_tail(vector[double]& outcomes,
                       vector[double]& probabilities,
                       double scale,
                       double r,
                       int neg_k=-1,
                       int pos_k=-1):

    if neg_k != -1:
        outcomes.push_back(-INFINITY)
        probabilities.push_back(tail_mass_neg(scale, r, neg_k))

    if pos_k != -1:
        outcomes.push_back(INFINITY)
        probabilities.push_back(tail_mass_pos(scale, r, pos_k))



cdef tuple _expand_one_sided(double scale,
                             double r,
                             int start_k,
                             int direction,
                             double mass_threshold):

    cdef double tail_mass
    cdef int sign
    cdef vector[double] outcomes
    cdef vector[double] probabilities
    cdef double cum_prob = 0.0
    cdef int k = start_k
    cdef double p, p_cond, remaining

    if direction == DIR_POS:
        tail_mass = tail_mass_pos(scale, r, start_k - 1)
        sign = 1
    else:
        tail_mass = tail_mass_neg(scale, r, start_k - 1)
        sign = -1

    if tail_mass < 0:
        raise RuntimeError(f"Tail mass is negative: {tail_mass:.6f}")

    while cum_prob < mass_threshold:

        p = p_k(scale, r, sign * k)

        if p > 0:
            p_cond = p / tail_mass
            outcomes.push_back(sign * k)
            probabilities.push_back(p_cond)
            cum_prob += p_cond

        k += 1

    remaining = 1.0 - cum_prob
    if remaining < 0:
        remaining = 0.0

    if direction == DIR_POS:
        outcomes.push_back(INFINITY)
    else:
        outcomes.push_back(-INFINITY)

    probabilities.push_back(remaining)

    return outcomes, probabilities, k - 1


cdef tuple _expand_two_sided_symmetric(double scale,
                                       double r,
                                       double mass_threshold):

    cdef vector[double] outcomes
    cdef vector[double] probabilities

    cdef double cum_prob = 0.0
    cdef int k = 0
    cdef double p_pos, p_neg

    while cum_prob < mass_threshold:

        p_pos = p_k(scale, r, k)

        if p_pos > 0:
            outcomes.push_back(k)
            probabilities.push_back(p_pos)
            cum_prob += p_pos

        if k != 0:

            p_neg = p_k(scale, r, -k)

            if p_neg > 0:
                outcomes.push_back(-k)
                probabilities.push_back(p_neg)
                cum_prob += p_neg

        k += 1

    _append_tail(outcomes, probabilities, scale, r, k - 1, k - 1)

    return outcomes, probabilities, k - 1


cdef tuple _expand_two_sided_asymmetric(double scale,
                                        double r,
                                        double mass_threshold,
                                        int pos_k,
                                        int neg_k):

    cdef vector[double] outcomes
    cdef vector[double] probabilities

    cdef double cum_prob = 0.0
    cdef double p_pos, p_neg, p0

    if pos_k == 0 and neg_k == 0:
        p0 = p_k(scale, r, 0)
        outcomes.push_back(0.0)
        probabilities.push_back(p0)
        cum_prob += p0
        pos_k = 1
        neg_k = 1

    while cum_prob < mass_threshold:

        p_pos = p_k(scale, r, pos_k)
        p_neg = p_k(scale, r, -neg_k)

        if p_pos >= p_neg:
            outcomes.push_back(pos_k)
            probabilities.push_back(p_pos)
            cum_prob += p_pos
            pos_k += 1
        else:
            outcomes.push_back(-neg_k)
            probabilities.push_back(p_neg)
            cum_prob += p_neg
            neg_k += 1

    _append_tail(outcomes, probabilities, scale, r,
                 neg_k - 1, pos_k - 1)

    return outcomes, probabilities, neg_k - 1, pos_k - 1
