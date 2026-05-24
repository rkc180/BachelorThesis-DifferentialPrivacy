# from libc.stdint cimport uint64_t
# cimport numpy as cnp

# cdef class BitBuffer:
#     cdef:
#         object gen
#         bint use_gpu
#         public Py_ssize_t words_per_batch

#         object cpu_words_owner
#         uint64_t* words_ptr         # raw C pointer into NumPy array

#         Py_ssize_t word_idx
#         uint64_t current_word
#         int bits_left
#         public unsigned long bits_used
#         object device
#         int refill_count

#     cdef void _refill(self)
#     cdef int next_bit(self) noexcept nogil

from libc.stdint cimport uint8_t
cimport numpy as cnp

cdef class BitBuffer:
    cdef:
        object gen
        bint use_gpu
        public Py_ssize_t words_per_batch

        object numpy_bits          # owns unpacked bit array
        uint8_t* bits_ptr          # raw pointer into numpy_bits

        Py_ssize_t bit_idx
        Py_ssize_t num_bits

        public unsigned long bits_used
        object device

    cdef void _refill(self)
    cdef inline int next_bit(self) noexcept nogil