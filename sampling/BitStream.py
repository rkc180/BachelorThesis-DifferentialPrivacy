import time

import torch

class GPUBitBuffer:
    def __init__(self, generator, words_per_batch=1 << 24):
        """
        words_per_batch:
            number of int64 words per refill
            1<<24 ≈ 16M words ≈ 64MB
        """
        self.gen = generator
        self.words_per_batch = words_per_batch

        self.cpu_words = None
        self.word_idx = 0
        self.bit_idx = 0

        self.bits_used = 0

        self._refill()

    def _refill(self):
        start = time.perf_counter()
        gpu_words = torch.randint(
            low=-2**63,
            high=2**63 - 1,
            size=(self.words_per_batch,),
            device="cuda",
            dtype=torch.int64,
            generator=self.gen
        )

        self.cpu_words = gpu_words.cpu()

        self.word_idx = 0
        self.bit_idx = 0
        end = time.perf_counter()

        elapsed = end - start
        print(f"Refilled {self.words_per_batch:,} words ({self.words_per_batch*64:,} bits) in {elapsed:.4f} seconds")

    def next_bit(self):
        if self.word_idx >= self.words_per_batch:
            self._refill()

        if self.cpu_words is None:
            raise RuntimeError("cpu_words was not initialized")
        
        word = int(self.cpu_words[self.word_idx])

        bit = (word >> self.bit_idx) & 1

        self.bit_idx += 1
        self.bits_used += 1
        if self.bit_idx == 64:
            self.bit_idx = 0
            self.word_idx += 1

        return bit
    
class CPUBitBuffer:
    def __init__(self, generator, words_per_batch=1 << 24):
        """
        words_per_batch:
            number of int64 words per refill
            1<<24 ≈ 16M words ≈ 64MB
        """
        self.gen = generator
        self.words_per_batch = words_per_batch

        self.cpu_words = None
        self.word_idx = 0
        self.bit_idx = 0

        self.bits_used = 0

        self._refill()

    def _refill(self):
        start = time.perf_counter()
        self.cpu_words = torch.randint(
            low=-2**63,
            high=2**63 - 1,
            size=(self.words_per_batch,),
            device="cpu",
            dtype=torch.int64,
            generator=self.gen
        )

        self.word_idx = 0
        self.bit_idx = 0
        end = time.perf_counter()

        elapsed = end - start
        print(f"Refilled {self.words_per_batch:,} words ({self.words_per_batch*64:,} bits) in {elapsed:.4f} seconds")

    def next_bit(self):
        if self.word_idx >= self.words_per_batch:
            self._refill()

        if self.cpu_words is None:
            raise RuntimeError("cpu_words was not initialized")
        
        word = int(self.cpu_words[self.word_idx])

        bit = (word >> self.bit_idx) & 1

        self.bit_idx += 1
        self.bits_used += 1
        if self.bit_idx == 64:
            self.bit_idx = 0
            self.word_idx += 1

        return bit