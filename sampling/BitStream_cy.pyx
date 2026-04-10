from libc.stdint cimport uint64_t
cimport numpy as cnp
from posix.time cimport timespec, clock_gettime, CLOCK_MONOTONIC
import torch


cdef inline uint64_t monotonic_ns():
    cdef timespec ts
    clock_gettime(CLOCK_MONOTONIC, &ts)
    return <uint64_t>ts.tv_sec * 1000000000 + <uint64_t>ts.tv_nsec

cdef class BitBuffer:
    def __init__(
        self,
        generator,
        bint use_gpu=False,
        Py_ssize_t words_per_batch=1 << 16,
        bint track_timings=False
    ):
        self.gen = generator
        self.use_gpu = use_gpu
        self.track_timings = track_timings
        self.words_per_batch = words_per_batch
        self.bits_used = 0
        self.refill_count = 0
        self.refill_time_ns = 0
        self._refill()

    cdef void _refill(self):
        cdef object arr
        cdef uint64_t t0 = 0

        if self.track_timings:
            t0 = monotonic_ns()

        if self.use_gpu:
            arr = torch.randint(
                low=-2**63,
                high=2**63 - 1,
                size=(self.words_per_batch,),
                device="cuda",
                dtype=torch.int64,
                generator=self.gen
            ).cpu()   # move to CPU for fast access when sampling (since knuth yao is on CPU)

        else:
            arr = torch.randint(
                low=-2**63,
                high=2**63 - 1,
                size=(self.words_per_batch,),
                device="cpu",
                dtype=torch.int64,
                generator=self.gen
            )

        self.cpu_words = arr.numpy()
        self.word_idx = 0
        self.bits_left = 0

        if self.track_timings:
            self.refill_time_ns += monotonic_ns() - t0
            self.refill_count += 1

    cdef inline int next_bit(self):
        if self.bits_left == 0:

            if self.word_idx >= self.words_per_batch:
                self._refill()

            self.current_word = <uint64_t>self.cpu_words[self.word_idx]
            self.word_idx += 1
            self.bits_left = 64

        cdef int bit = self.current_word & 1
        self.current_word >>= 1
        self.bits_left -= 1
        self.bits_used += 1

        return bit

    cdef inline uint64_t next_word(self):

        if self.word_idx >= self.words_per_batch:
            self._refill()

        cdef uint64_t word = <uint64_t>self.cpu_words[self.word_idx]
        self.word_idx += 1
        self.bits_used += 64

        return word

    cpdef void reset_stats(self):
        self.bits_used = 0
        self.refill_count = 0
        self.refill_time_ns = 0

    @property
    def refill_time_seconds(self):
        return self.refill_time_ns / 1e9
