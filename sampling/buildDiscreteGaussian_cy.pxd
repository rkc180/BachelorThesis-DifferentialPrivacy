cpdef enum Direction:
    DIR_BOTH = 0
    DIR_POS = 1
    DIR_NEG = 2

cdef tuple _build_discrete_gaussian_symmetrical(
    double r=*,
    double mass_threshold=*,
    int start_k=*,
    int direction=*,
    double distribution_scale=*
)

cdef tuple _cached_build_discrete_gaussian_symmetrical(
    double r=*,
    double mass_threshold=*,
    int start_k=*,
    int direction=*,
    double distribution_scale=*
)

cdef tuple _build_discrete_gaussian_asymmetrical(
    double r=*,
    double mass_threshold=*,
    int pos_k=*,
    int neg_k=*,
    int direction=*,
    double distribution_scale=*
)

cpdef tuple build_discrete_gaussian_symmetrical(
    double r=*,
    double mass_threshold=*,
    int start_k=*,
    object direction=*,
    double distribution_scale=*
)

cpdef tuple cached_build_discrete_gaussian_symmetrical(
    double r=*,
    double mass_threshold=*,
    int start_k=*,
    object direction=*,
    double distribution_scale=*
)

cpdef tuple build_discrete_gaussian_asymmetrical(
    double r=*,
    double mass_threshold=*,
    int pos_k=*,
    int neg_k=*,
    object direction=*,
    double distribution_scale=*
)
