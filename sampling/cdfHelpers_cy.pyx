from scipy.special.cython_special cimport ndtr

cdef double p_k(double scale, double r, int k):
    cdef double a, b
    a = (k - r + 0.5) * scale
    b = (k - r - 0.5) * scale
    return ndtr(a) - ndtr(b)

cdef double tail_mass_pos(double scale, double r, int K):
    return 1.0 - ndtr((K + 0.5 - r) * scale)

cdef double tail_mass_neg(double scale, double r, int K):
    return ndtr((-(K + 0.5) - r) * scale)