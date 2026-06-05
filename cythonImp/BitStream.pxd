from libc.stdint cimport uint64_t
cimport numpy as cnp

cdef class BitBuffer:
    cdef:
        object gen
        bint use_gpu
        public Py_ssize_t words_per_batch

        object cpu_words_owner
        uint64_t* words_ptr         # raw C pointer into NumPy array

        Py_ssize_t word_idx
        uint64_t current_word
        int bits_left
        public unsigned long long bits_used
        object device
        int refill_count

    cdef void _refill(self)
    cdef int next_bit(self) noexcept nogil

    cpdef get_bits_used(self)
