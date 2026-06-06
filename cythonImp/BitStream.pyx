from libc.stdint cimport uint64_t, uint8_t
cimport numpy as cnp
import numpy as np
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

        self.device = "cuda" if self.use_gpu else "cpu"

        self._refill() # Initialize the buffer immediately to avoid first-call overhead in benchmarks

    cdef void _refill(self):
        cdef: 
            object words
            object arr

        words = torch.empty(
            self.words_per_batch,
            dtype=torch.int64,
            device=self.device,
        )
        # words.random_(generator=self.gen)
        words.random_(torch.iinfo(torch.int64).min, to=None, generator=self.gen)

        if self.use_gpu:
            words = words.cpu()

        arr = words.numpy()

        if arr is None:
            raise RuntimeError("words.numpy() returned None")
        
        self.cpu_words_owner = arr
        self.words_ptr = <uint64_t*>cnp.PyArray_DATA(<cnp.ndarray>arr)

        self.word_idx = 0
        self.bits_left = 0

    def py_refill(self):
        self._refill()

    cdef inline int next_bit(self) noexcept nogil:
        if self.bits_left == 0:
            if self.word_idx >= self.words_per_batch:
                with gil:
                    self._refill()

            self.current_word = self.words_ptr[self.word_idx]
            self.word_idx += 1
            self.bits_left = 63

        cdef int bit = self.current_word & 1
        self.current_word >>= 1
        self.bits_left -= 1
        self.bits_used += 1

        return bit

    def py_next_bit(self):
        return self.next_bit()

    cpdef get_bits_used(self):
        return self.bits_used


cdef class UnpackedBitBuffer:
    def __init__(
        self,
        generator,
        Py_ssize_t words_per_batch=1 << 20,
        bint use_gpu=False
    ):
        self.gen = generator
        self.words_per_batch = words_per_batch
        self.use_gpu = use_gpu

        self.bit_idx = 0
        self.num_bits = 0
        self.bits_used = 0
        self.device = "cuda" if self.use_gpu else "cpu"

        self._refill()

    cpdef void _refill(self):
        cdef:
            object words
            object byte_array
            object bits64
            object arr

        words = torch.empty(
            self.words_per_batch,
            dtype=torch.int64,
            device=self.device,
        )
        words.random_(torch.iinfo(torch.int64).min, to=None, generator=self.gen)

        if self.use_gpu:
            words = words.cpu()

        byte_array = words.numpy().view(np.uint8)
        bits64 = np.unpackbits(byte_array, bitorder="little").reshape(-1, 64)
        arr = bits64.reshape(-1)

        self.numpy_bits = arr
        self.bits = memoryview(arr)
        self.bits_ptr = <uint8_t*>cnp.PyArray_DATA(<cnp.ndarray>arr)

        self.bit_idx = 0
        self.num_bits = self.words_per_batch * 64

    def py_refill(self):
        self._refill()

    cdef inline int next_bit(self) noexcept nogil:
        if self.bit_idx >= self.num_bits:
            with gil:
                self._refill()

        cdef int bit = self.bits_ptr[self.bit_idx]
        self.bit_idx += 1
        self.bits_used += 1

        return bit

    def py_next_bit(self):
        return self.next_bit()     
    cpdef get_bits_used(self):
        return self.bits_used

