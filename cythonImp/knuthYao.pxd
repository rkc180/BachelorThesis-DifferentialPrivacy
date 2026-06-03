from libc.stdint cimport int8_t
from libcpp.vector cimport vector
from cythonImp.BitStream cimport BitBuffer

cdef int _knuth_yao_redraw_fast(
    BitBuffer bitbuf,
    vector[vector[int]]& rows_by_col
) noexcept nogil

cdef vector[vector[int]] _get_rows_by_col(double[:] probs,int max_bits)

