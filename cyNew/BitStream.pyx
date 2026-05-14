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

        # Metrics
        self.bits_used = 0
        self.refill_count = 0

        self.device = "cuda" if self.use_gpu else "cpu"

        self._refill() # Initialize the buffer immediately to avoid first-call overhead in benchmarks

    cdef void _refill(self):
        cdef object words

        words = torch.empty(
            self.words_per_batch,
            dtype=torch.int64,
            device=self.device,
        )
        words.random_(generator=self.gen)

        if self.use_gpu:
            words = words.cpu()

        self.cpu_words = words.numpy()
        self.word_idx = 0
        self.bits_left = 0

        self.word_idx = 0
        self.bits_left = 0

        # Metrics
        self.refill_count += 1

    cdef inline int next_bit(self) noexcept nogil:
        if self.bits_left == 0:
            if self.word_idx >= self.words_per_batch:
                with gil:
                    self._refill()

            self.current_word = <uint64_t>self.cpu_words[self.word_idx]
            self.word_idx += 1
            self.bits_left = 63

        cdef int bit = self.current_word & 1
        self.current_word >>= 1
        self.bits_left -= 1
        self.bits_used += 1

        return bit
