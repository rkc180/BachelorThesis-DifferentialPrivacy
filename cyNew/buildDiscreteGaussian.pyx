cimport numpy as cnp
import numpy as np
from libcpp.vector cimport vector
from libc.math cimport INFINITY, erf, erfc, sqrt
from cy.dirToInt cimport _direction_to_int

DIRECTION_BOTH = 0  
DIRECTION_POS = 1
DIRECTION_NEG = 2
INV_SQRT2 = 1.0 / sqrt(2.0)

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

def build_discrete_gaussian_symmetrical( # Python wrapper
    double r=0.0,
    double mass_threshold=0.99,
    int start_k=0,
    object direction=DIRECTION_BOTH,
    double distribution_scale=0.0
):
    return _build_discrete_gaussian_symmetrical(
        r=r,
        mass_threshold=mass_threshold,
        start_k=start_k,
        direction=direction,
        distribution_scale=distribution_scale
    )

cdef tuple _build_discrete_gaussian_symmetrical(
    double r=0.0,
    double mass_threshold=0.99,
    int start_k=0,
    int direction=DIRECTION_BOTH,
    double distribution_scale=0.0
):
    cdef cnp.ndarray[cnp.float64_t, ndim=1] outcomes_np
    cdef cnp.ndarray[cnp.float64_t, ndim=1] probs_np
    cdef vector[double] outcomes
    cdef vector[double] probs

    if direction == DIRECTION_BOTH:
        outcomes, probs, last_k = _expand_two_sided_symmetric(
            distribution_scale, r, mass_threshold
        )
    else:
        outcomes, probs, last_k = _expand_one_sided(
            distribution_scale, r, start_k, direction, mass_threshold
        )

    outcomes_np = _vector_to_ndarray(outcomes) # Check to see if we can avoid the copy here.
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
    cdef double p, p_cond, remaining, inverse_tail_mass, tail_outcome

    if direction == DIRECTION_POS:
        tail_mass = tail_mass_pos(scale, r, start_k - 1)
        sign = 1
        tail_outcome = INFINITY
    else:
        tail_mass = tail_mass_neg(scale, r, start_k - 1)
        sign = -1
        tail_outcome = -INFINITY

    # if tail_mass < 0:
    #     raise RuntimeError(f"Tail mass is negative: {tail_mass:.6f}")

    inverse_tail_mass = 1.0 / tail_mass
    while cum_prob < mass_threshold:
        p = p_k(scale, r, sign * k)

        p_cond = p * inverse_tail_mass
        outcomes.push_back(sign * k)
        probabilities.push_back(p_cond)
        cum_prob += p_cond

        k += 1

    remaining = 1.0 - cum_prob
    # if remaining < 0:
    #     remaining = 0.0

    outcomes.push_back(tail_outcome)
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

    return outcomes, probabilities, k - 1

cdef inline double p_k(double scale, double r, int k):
    cdef double a, b
    a = (k - r + 0.5) * scale
    b = (k - r - 0.5) * scale
    return 0.5 * ((erf(a * INV_SQRT2)) - (erf(b * INV_SQRT2)))

cdef inline double tail_mass_pos(double scale, double r, int K):
    cdef double x
    x = (K + 0.5 - r) * scale
    return 0.5 * erfc(x * INV_SQRT2)

cdef inline double tail_mass_neg(double scale, double r, int K):
    cdef double x
    x = (K + 0.5 + r) * scale
    return 0.5 * erfc(x * INV_SQRT2)