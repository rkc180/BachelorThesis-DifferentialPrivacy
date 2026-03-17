from libc.stdint cimport int8_t
from BitStream_cy cimport BitBuffer

cdef int knuth_yao_redraw(BitBuffer bitbuf, int8_t[:, :] probability_matrix)

cpdef object build_probability_matrix(object probabilities, int max_bits=*)

cpdef object cached_build_probability_matrix(
    object probabilities,
    int max_bits=*,
    double r=*,
    double mass_threshold=*,
    int start_k=*,
    str direction=*,
    double distribution_scale=*
)
