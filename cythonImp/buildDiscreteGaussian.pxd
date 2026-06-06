cimport numpy as cnp
from libcpp.vector cimport vector

cdef int _expand_one_sided(
    double scale,
    double r,
    int start_k,
    int direction,
    double mass_threshold,
    vector[double]& outcomes,
    vector[double]& probabilities
)

cdef int _expand_two_sided_symmetric(
    double scale,
    double r,
    double mass_threshold,
    vector[double]& outcomes,
    vector[double]& probabilities
)

cdef int _expand_two_sided_greedy(
    double scale,
    double r,
    double mass_threshold,
    vector[double]& outcomes,
    vector[double]& probabilities
)

cdef tuple _build_discrete_gaussian_symmetrical(
    double r=*,
    double mass_threshold=*,
    int start_k=*,
    int direction=*,
    double distribution_scale=*
)

cdef tuple _build_discrete_gaussian_asymmetrical(
    double r=*,
    double mass_threshold=*,
    int start_k=*,
    int direction=*,
    double distribution_scale=*
)
