from libc.stdint cimport uint64_t, uint8_t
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


cdef class UnpackedBitBuffer:
    cdef:
        object gen
        public bint use_gpu
        public Py_ssize_t words_per_batch

        public object numpy_bits
        public object bits
        uint8_t* bits_ptr

        public Py_ssize_t bit_idx
        public Py_ssize_t num_bits
        public unsigned long long bits_used
        public object device

    cpdef void _refill(self)
    cdef int next_bit(self) noexcept nogil

    cpdef get_bits_used(self)
