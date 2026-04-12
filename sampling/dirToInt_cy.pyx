from sampling.buildDiscreteGaussian_cy cimport (
    DIR_BOTH,
    DIR_NEG,
    DIR_POS
)

cdef int _direction_to_int(object direction):
    if direction == "both" or direction == DIR_BOTH:
        return DIR_BOTH
    if direction == "pos" or direction == DIR_POS:
        return DIR_POS
    if direction == "neg" or direction == DIR_NEG:
        return DIR_NEG
    raise ValueError(f"Unsupported direction: {direction!r}")
