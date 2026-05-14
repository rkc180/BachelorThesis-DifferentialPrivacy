from libc.stdint cimport uint64_t, int8_t
from libc.math cimport fabs
cimport cython
import numpy as np
cimport numpy as cnp
from cyNew.BitStream cimport BitBuffer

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


cpdef debug_get_rows_by_col(double[:] probs, int max_bits=64):
    cdef:
        vector[vector[int]] rows_by_col = _get_rows_by_col(probs, max_bits)
        Py_ssize_t col
        Py_ssize_t row
        list result = []
        list current

    for col in range(rows_by_col.size()):
        current = []
        for row in range(rows_by_col[col].size()):
            current.append(rows_by_col[col][row])
        result.append(tuple(current))

    return tuple(result)


cpdef debug_redraw_many(BitBuffer bitbuf, double[:] probs, int draws, int max_bits=64):
    cdef:
        vector[vector[int]] rows_by_col = _get_rows_by_col(probs, max_bits)
        int i
        list result = []

    for i in range(draws):
        result.append(_knuth_yao_redraw_fast(bitbuf, rows_by_col))

    return result
