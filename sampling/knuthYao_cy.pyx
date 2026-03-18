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


cpdef object build_probability_matrix(object probabilities, int max_bits=32):
    cdef cnp.ndarray[cnp.float64_t, ndim=1] probs_arr = np.asarray(
        probabilities,
        dtype=np.float64
    )

    return _build_probability_matrix_from_view(probs_arr, max_bits, True)

cpdef object cached_build_probability_matrix(
        object probabilities,
        int max_bits=32, 
        double r=0.0,
        double mass_threshold=0.99,
        int start_k=0,
        object direction="both",
        double distribution_scale=0.0):
    cdef int direction_int
    if direction == "both" or direction == 0:
        direction_int = 0
    elif direction == "pos" or direction == 1:
        direction_int = 1
    elif direction == "neg" or direction == 2:
        direction_int = 2
    else:
        raise ValueError(f"Unsupported direction: {direction!r}")

    return _cached_build_probability_matrix(
        probabilities=probabilities,
        max_bits=max_bits,
        r=r,
        mass_threshold=mass_threshold,
        start_k=start_k,
        direction=direction_int,
        distribution_scale=distribution_scale
    )

cdef object _cached_build_probability_matrix(
        object probabilities,
        int max_bits=32, 
        double r=0.0,
        double mass_threshold=0.99,
        int start_k=0,
        int direction=0,
        double distribution_scale=0.0):
    cdef double[:] probs = probabilities

    if direction != 0 or start_k != 0:
        return _build_probability_matrix_from_view(probs, max_bits, False)

    cdef int r_idx = <int>(r * R_GRID + 0.5)

    key = (r_idx, distribution_scale, max_bits, mass_threshold)

    if key in cache:
        return cache[key]
    
    matrix = _build_probability_matrix_from_view(probs, max_bits, False)
    cache[key] = matrix
    return matrix
