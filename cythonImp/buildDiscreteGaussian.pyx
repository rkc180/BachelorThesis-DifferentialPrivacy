cimport numpy as cnp
import numpy as np
from libcpp.vector cimport vector
from libc.math cimport INFINITY, erf, erfc, floor, sqrt

cdef enum:
    DIR_BOTH = 0
    DIR_POS = 1
    DIR_NEG = 2

cdef double INV_SQRT2 = 1.0 / sqrt(2.0)

# Convert C++ vector to np array
cdef inline cnp.ndarray[cnp.float64_t, ndim=1] _vector_to_ndarray(
    const vector[double]& values
):
    cdef Py_ssize_t n = values.size()
    cdef cnp.ndarray[cnp.float64_t, ndim=1] arr = np.empty(n, dtype=np.float64)
    cdef Py_ssize_t i

    for i in range(n):
        arr[i] = values[i]

    return arr

cpdef build_discrete_gaussian_symmetrical(
    double r=0.0,
    double mass_threshold=0.99,
    int start_k=0,
    int direction=DIR_BOTH,
    double distribution_scale=0.0
):
    return _build_discrete_gaussian_symmetrical(
        r, mass_threshold, start_k, direction, distribution_scale
    )


cpdef build_discrete_gaussian_asymmetrical(
    double r=0.0,
    double mass_threshold=0.99,
    int start_k=0,
    int direction=DIR_BOTH,
    double distribution_scale=0.0
):
    return _build_discrete_gaussian_asymmetrical(
        r, mass_threshold, start_k, direction, distribution_scale
    )


cdef tuple _build_discrete_gaussian_asymmetrical(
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
    cdef int last_k

    if direction == DIR_BOTH:
        last_k = _expand_two_sided_greedy(
            distribution_scale, r, mass_threshold, outcomes, probs
        )
    else:
        last_k = _expand_one_sided(
            distribution_scale, r, start_k, direction, mass_threshold, outcomes, probs
        )

    outcomes_np = _vector_to_ndarray(outcomes)
    probs_np = _vector_to_ndarray(probs)

    return outcomes_np, probs_np, last_k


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
    cdef int last_k

    if direction == DIR_BOTH:
        last_k = _expand_two_sided_symmetric(
            distribution_scale, r, mass_threshold, outcomes, probs
        )
    else:
        last_k = _expand_one_sided(
            distribution_scale, r, start_k, direction, mass_threshold, outcomes, probs
        )

    outcomes_np = _vector_to_ndarray(outcomes)
    probs_np = _vector_to_ndarray(probs)

    return outcomes_np, probs_np, last_k



cdef inline void _append_tail(vector[double]& outcomes,
                       vector[double]& probabilities,
                       double scale,
                       double r,
                       int k):

    outcomes.push_back(-INFINITY)
    probabilities.push_back(tail_mass_neg(scale, r, k - 1))

    outcomes.push_back(INFINITY)
    probabilities.push_back(tail_mass_pos(scale, r, k - 1))



cdef int _expand_one_sided(
    double scale,
    double r,
    int start_k,
    int direction,
    double mass_threshold,
    vector[double]& outcomes,
    vector[double]& probabilities
):
    cdef double tail_mass
    cdef int sign
    cdef double cum_prob = 0.0
    cdef int k = start_k
    cdef double p, p_cond, remaining, inverse_tail_mass, tail_outcome

    outcomes.clear()
    probabilities.clear()
    outcomes.reserve(64)
    probabilities.reserve(64)

    if direction == DIR_POS:
        tail_mass = tail_mass_pos(scale, r, start_k - 1)
        sign = 1
        tail_outcome = INFINITY
    else:
        tail_mass = tail_mass_neg(scale, r, start_k - 1)
        sign = -1
        tail_outcome = -INFINITY

    inverse_tail_mass = 1.0 / tail_mass

    while cum_prob < mass_threshold:
        p = p_k(scale, r, sign * k)
        p_cond = p * inverse_tail_mass

        outcomes.push_back(sign * k)
        probabilities.push_back(p_cond)
        cum_prob += p_cond

        k += 1

    remaining = 1.0 - cum_prob
    outcomes.push_back(tail_outcome)
    probabilities.push_back(remaining)

    return k - 1

cdef int _expand_two_sided_symmetric(
    double scale,
    double r,
    double mass_threshold,
    vector[double]& outcomes,
    vector[double]& probabilities
):
    cdef double cum_prob = 0.0
    cdef int k = 0
    cdef double p_pos, p_neg

    outcomes.clear()
    probabilities.clear()
    outcomes.reserve(128)
    probabilities.reserve(128)

    while cum_prob < mass_threshold:
        p_pos = p_k(scale, r, k)

        outcomes.push_back(k)
        probabilities.push_back(p_pos)
        cum_prob += p_pos

        if k != 0:
            p_neg = p_k(scale, r, -k)

            outcomes.push_back(-k)
            probabilities.push_back(p_neg)
            cum_prob += p_neg

        k += 1

    _append_tail(outcomes, probabilities, scale, r, k)

    return k - 1


cdef int _expand_two_sided_greedy(
    double scale,
    double r,
    double mass_threshold,
    vector[double]& outcomes,
    vector[double]& probabilities
):
    cdef:
        double cum_prob = 0.0
        double p, p_left, p_right, neg_tail, pos_tail
        int mode_k = <int>floor(r + 0.5)
        int left_k = mode_k - 1
        int right_k = mode_k + 1
        int min_k = mode_k
        int max_k = mode_k

    outcomes.clear()
    probabilities.clear()
    outcomes.reserve(128)
    probabilities.reserve(128)

    p = p_k(scale, r, mode_k)
    outcomes.push_back(mode_k)
    probabilities.push_back(p)
    cum_prob = p

    while cum_prob < mass_threshold:
        p_left = p_k(scale, r, left_k)
        p_right = p_k(scale, r, right_k)

        if p_left >= p_right:
            outcomes.push_back(left_k)
            probabilities.push_back(p_left)
            cum_prob += p_left
            min_k = left_k
            left_k -= 1
        else:
            outcomes.push_back(right_k)
            probabilities.push_back(p_right)
            cum_prob += p_right
            max_k = right_k
            right_k += 1

    neg_tail = tail_mass_neg(scale, r, -min_k)
    outcomes.push_back(-INFINITY)
    probabilities.push_back(neg_tail)

    pos_tail = 1.0 - (cum_prob + neg_tail)
    if pos_tail < 0.0:
        pos_tail = 0.0

    outcomes.push_back(INFINITY)
    probabilities.push_back(pos_tail)

    if -min_k > max_k:
        return -min_k
    return max_k


cdef inline double p_k(double scale, double r, int k) noexcept nogil:
    cdef double hi, lo, p
    hi = (k - r + 0.5) * scale
    lo = (k - r - 0.5) * scale

    if lo >= 0.0:
        p = 0.5 * (erfc(lo * INV_SQRT2) - erfc(hi * INV_SQRT2))
    elif hi <= 0.0:
        p = 0.5 * (erfc(-hi * INV_SQRT2) - erfc(-lo * INV_SQRT2))
    else:
        p = 0.5 * (erf(hi * INV_SQRT2) - erf(lo * INV_SQRT2))

    if p < 0.0:
        return 0.0
    return p


cdef inline double tail_mass_pos(double scale, double r, int K) noexcept nogil:
    cdef double x
    x = (K + 0.5 - r) * scale
    return 0.5 * erfc(x * INV_SQRT2)


cdef inline double tail_mass_neg(double scale, double r, int K) noexcept nogil:
    cdef double x
    x = (K + 0.5 + r) * scale
    return 0.5 * erfc(x * INV_SQRT2)
