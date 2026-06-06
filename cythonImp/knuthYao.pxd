cimport numpy as cnp
from libc.stdint cimport int8_t
from libcpp.vector cimport vector
from cythonImp.BitStream cimport BitBuffer

cdef int _knuth_yao_redraw_fast(
    BitBuffer bitbuf,
    vector[vector[int]]& rows_by_col
) noexcept nogil

cdef int _knuth_yao_redraw(
    BitBuffer bitbuf,
    int8_t[:, :] probability_matrix
) noexcept nogil

cdef cnp.ndarray[cnp.int8_t, ndim=2] _build_probability_matrix(
    double[:] probs,
    int max_bits
)

cdef vector[vector[int]] _get_rows_by_col(double[:] probs,int max_bits)
