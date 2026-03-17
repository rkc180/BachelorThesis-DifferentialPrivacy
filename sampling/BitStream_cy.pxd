from libc.stdint cimport uint64_t
cimport numpy as cnp

cdef class BitBuffer:
    cdef:
        object gen
        bint use_gpu
        public bint track_timings
        public Py_ssize_t words_per_batch
        cnp.int64_t[:] cpu_words
        Py_ssize_t word_idx
        uint64_t current_word
        int bits_left
        public unsigned long bits_used
        public unsigned long refill_count
        public unsigned long long refill_time_ns

    cdef void _refill(self)
    cdef int next_bit(self)
    cdef uint64_t next_word(self)
    cpdef void reset_stats(self)
