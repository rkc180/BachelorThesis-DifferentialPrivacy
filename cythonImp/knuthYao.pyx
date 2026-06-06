from libc.stdint cimport uint64_t, int8_t
from libc.math cimport fabs
cimport cython
cimport numpy as cnp
import numpy as np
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

cdef int _knuth_yao_redraw(
    BitBuffer bitbuf,
    int8_t[:, :] probability_matrix
) noexcept nogil:
    cdef:
        Py_ssize_t cols = probability_matrix.shape[0]
        Py_ssize_t rows = probability_matrix.shape[1]
        Py_ssize_t col
        Py_ssize_t row
        uint64_t d

    while True:
        d = 0

        for col in range(cols):
            d = (d << 1) | bitbuf.next_bit()

            for row in range(rows - 1, -1, -1):
                if probability_matrix[col, row] != 0:
                    if d == 0:
                        return <int>row
                    d -= 1

def get_rows_by_col(
    cnp.ndarray[cnp.float64_t, ndim=1] probs,
    int max_bits
):
    return _get_rows_by_col(probs, max_bits)

def build_probability_matrix(
    cnp.ndarray[cnp.float64_t, ndim=1] probs,
    int max_bits=64
):
    return _build_probability_matrix(probs, max_bits)

def knuth_yao_redraw_fast(
    BitBuffer bitbuf,
    vector[vector[int]] rows_by_col
):
    return _knuth_yao_redraw_fast(bitbuf, rows_by_col)

def knuth_yao_redraw(
    BitBuffer bitbuf,
    cnp.ndarray[cnp.int8_t, ndim=2] probability_matrix
):
    return _knuth_yao_redraw(bitbuf, probability_matrix)

def knuth_yao_redraw_fast_many(
    BitBuffer bitbuf,
    vector[vector[int]] rows_by_col,
    Py_ssize_t n_samples
):
    cdef:
        Py_ssize_t i
        long long total = 0

    for i in range(n_samples):
        total += _knuth_yao_redraw_fast(bitbuf, rows_by_col)

    return total

def knuth_yao_redraw_many(
    BitBuffer bitbuf,
    cnp.ndarray[cnp.int8_t, ndim=2] probability_matrix,
    Py_ssize_t n_samples
):
    cdef:
        Py_ssize_t i
        long long total = 0

    for i in range(n_samples):
        total += _knuth_yao_redraw(bitbuf, probability_matrix)

    return total

cdef cnp.ndarray[cnp.int8_t, ndim=2] _build_probability_matrix(
    double[:] probs,
    int max_bits
):
    cdef:
        Py_ssize_t n = probs.shape[0]
        Py_ssize_t i
        int col
        cnp.ndarray[cnp.int8_t, ndim=2] matrix = np.zeros(
            (max_bits, n),
            dtype=np.int8
        )
        int8_t[:, :] matrix_view = matrix
        double[:] p = probs.copy()

    for col in range(max_bits):
        for i in range(n):
            p[i] *= 2.0

            if p[i] >= 1.0:
                matrix_view[col, i] = 1
                p[i] -= 1.0

    return matrix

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
