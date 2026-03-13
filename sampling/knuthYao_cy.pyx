from libc.stdint cimport uint64_t, int8_t
from libc.math cimport fabs
cimport cython

def knuth_yao_redraw(bitbuf, int8_t[:, :] probability_matrix):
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

        print("Redrawing due to insufficient bits")

def build_probability_matrix(probabilities, int max_bits=32):
    cdef:
        Py_ssize_t n = len(probabilities)
        Py_ssize_t i, j
        double total = 0.0
        double p
        uint64_t scaled
        int8_t[:, :] matrix = cython.view.array(
            shape=(n, max_bits),
            itemsize=cython.sizeof(int8_t),
            format="b",
            mode="c"
        )

    for i in range(n):
        total += probabilities[i]

    if fabs(total - 1.0) > 1e-12:
        raise ValueError(f"Probabilities must sum to 1. Summed to {total}")

    for i in range(n):
        p = probabilities[i]

        for j in range(max_bits):
            scaled = <uint64_t>(p * (1 << (j + 1)))
            matrix[i, j] = <int8_t>(scaled & 1)

    return matrix