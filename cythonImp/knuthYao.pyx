from libc.stdint cimport uint64_t, int8_t
from libc.math cimport fabs
cimport cython
cimport numpy as cnp
from cythonImp.BitStream cimport BitBuffer

from libcpp.vector cimport vector

cdef int _knuth_yao_redraw_fast(
    BitBuffer bitbuf,
    vector[vector[int]]& rows_by_col
) noexcept nogil:
    cdef:
        int num_cols = <int>rows_by_col.size()
        int col
        uint64_t col_size
        uint64_t d

    while True:
        d = 0
        for col in range(num_cols):
            d = (d << 1) | bitbuf.next_bit()

            col_size = <uint64_t>rows_by_col[col].size()

            if d < col_size:
                return rows_by_col[col][d]

            d -= col_size
def get_rows_by_col(
    cnp.ndarray[cnp.float64_t, ndim=1] probs,
    int max_bits
):
    return _get_rows_by_col(probs, max_bits)

def knuth_yao_redraw_fast(
    BitBuffer bitbuf,
    vector[vector[int]] rows_by_col
):
    return _knuth_yao_redraw_fast(bitbuf, rows_by_col)

cdef vector[vector[int]] _get_rows_by_col(
    double[:] probs,
    int max_bits
):
    cdef:
        Py_ssize_t n = probs.shape[0]
        Py_ssize_t i
        int col
        vector[vector[int]] rows_by_col
        vector[int] rows
        double[:] p = probs.copy()

    rows_by_col.reserve(max_bits)

    for col in range(max_bits):
        rows.clear()

        # reversed order directly: largest row first
        for i in range(n - 1, -1, -1):
            p[i] *= 2.0

            if p[i] >= 1.0:
                p[i] -= 1.0
                rows.push_back(<int>i)

        rows_by_col.push_back(rows)

    return rows_by_col
