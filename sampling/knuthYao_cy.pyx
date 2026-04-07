from libc.stdint cimport uint64_t, int8_t
from libc.math cimport fabs
cimport cython
import numpy as np
cimport numpy as cnp
from BitStream_cy cimport BitBuffer

cache = {}

cdef int R_GRID = 2048

cdef int knuth_yao_redraw(BitBuffer bitbuf, int8_t[:, :] probability_matrix):
    cdef:
        Py_ssize_t rows = probability_matrix.shape[0]
        Py_ssize_t cols = probability_matrix.shape[1]
        Py_ssize_t row, col
        long d
        int r

    while True:
        d = 0

        for col in range(cols):
            r = bitbuf.next_bit()
            d = 2 * d + r

            for row in range(rows - 1, -1, -1):
                d -= probability_matrix[row, col]
                if d < 0:
                    return row


def knuth_yao_draw(BitBuffer bitbuf, int8_t[:, :] probability_matrix):
    return knuth_yao_redraw(bitbuf, probability_matrix)

cdef int8_t[:, :] _build_probability_matrix_from_view(
    double[:] probs,
    int max_bits,
    bint validate
):
    cdef:
        Py_ssize_t n = probs.shape[0]
        Py_ssize_t i, j
        double total = 0.0
        double p = 0.0
        int8_t[:, :] matrix = cython.view.array(
            shape=(n, max_bits),
            itemsize=cython.sizeof(int8_t),
            format="b",
            mode="c"
        )

    if validate:
        for i in range(n):
            total += probs[i]

        if fabs(total - 1.0) > 1e-12:
            raise ValueError(f"Probabilities must sum to 1. Summed to {total}")

    for i in range(n):
        p = probs[i]

        for j in range(max_bits):
            p *= 2
            matrix[i, j] = <int8_t>p
            p -= <int>p

    return matrix


def build_probability_matrix(
    object probabilities,
    int max_bits=64,
    bint validate=True
):
    cdef double[:] probs = np.asarray(probabilities, dtype=np.float64)
    return _build_probability_matrix_from_view(
        probs=probs,
        max_bits=max_bits,
        validate=validate
    )
