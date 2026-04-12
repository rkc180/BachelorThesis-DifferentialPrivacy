from libc.stdint cimport int8_t
from sampling.BitStream_cy cimport BitBuffer

cdef int knuth_yao_redraw(BitBuffer bitbuf, int8_t[:, :] probability_matrix)

cdef int8_t[:, :] _build_probability_matrix_from_view(
    double[:] probs,
    int max_bits,
    bint validate
)
