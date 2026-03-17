from libc.stdint cimport uint64_t
cimport numpy as cnp
import torch
import time

cdef class BitBuffer:
    def __init__(self, generator, bint use_gpu=False, Py_ssize_t words_per_batch=1 << 16):
        self.gen = generator
        self.use_gpu = use_gpu
        self.words_per_batch = words_per_batch
        self.bits_used = 0
        self._refill()

    cdef void _refill(self):
        cdef object arr
        cdef double t0, t1

        t0 = time.perf_counter()

        if self.use_gpu:
            arr = torch.randint(
                low=-2**63,
                high=2**63 - 1,
                size=(self.words_per_batch,),
                device="cuda",
                dtype=torch.int64,
                generator=self.gen
            ).cpu()   # move to CPU for fast access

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

        t1 = time.perf_counter()
        print(f"_refill refilled {self.words_per_batch * 64:,} bits in {(t1 - t0) * 1000:.2f} ms")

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