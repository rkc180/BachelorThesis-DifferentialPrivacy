from libc.stdint cimport uint64_t
cimport numpy as cnp
import torch

cdef class BitBuffer:
    def __init__(
        self,
        generator,
        bint use_gpu=False,
        Py_ssize_t words_per_batch=1 << 16
    ):
        self.gen = generator
        self.use_gpu = use_gpu
        self.words_per_batch = words_per_batch
        self.bits_used = 0
        self._refill()

    cdef void _refill(self):
        cdef object arr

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
