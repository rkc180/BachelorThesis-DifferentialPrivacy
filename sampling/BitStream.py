import time

import torch
import numpy as np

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
        self.bits_left = 0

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

        self.cpu_words = gpu_words.cpu().numpy()

        self.word_idx = 0
        self.bits_left = 0
        end = time.perf_counter()

        elapsed = end - start
        print(f"Refilled {self.words_per_batch:,} words ({self.words_per_batch*64:,} bits) in {elapsed:.4f} seconds")

    def next_bit(self):
        if self.bits_left == 0:
            if self.word_idx >= self.words_per_batch:
                self._refill()

            if self.cpu_words is None:
                raise RuntimeError("cpu_words was not initialized")
            
            self.current_word = int(self.cpu_words[self.word_idx])
            self.word_idx += 1
            self.bits_left = 64
        bit = self.current_word & 1
        self.current_word >>= 1
        self.bits_left -= 1
        self.bits_used += 1
        return bit
    
    def next_word(self):
        if self.word_idx >= self.words_per_batch:
            self._refill()

        if self.cpu_words is None:
            raise RuntimeError("cpu_words was not initialized")
        
        word = int(self.cpu_words[self.word_idx])
        self.word_idx += 1
        self.bits_used += 64
        return word
    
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
        self.bits_left = 0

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
        self.bits_left = 0
        end = time.perf_counter()

        elapsed = end - start
        print(f"Refilled {self.words_per_batch:,} words ({self.words_per_batch*64:,} bits) in {elapsed:.4f} seconds")

    def next_bit(self):
        if self.bits_left == 0:
            if self.word_idx >= self.words_per_batch:
                self._refill()

            if self.cpu_words is None:
                raise RuntimeError("cpu_words was not initialized")
            
            self.current_word = int(self.cpu_words[self.word_idx])
            self.word_idx += 1
            self.bits_left = 64
        bit = self.current_word & 1
        self.current_word >>= 1
        self.bits_left -= 1
        self.bits_used += 1
        return bit

    def next_word(self):
        if self.word_idx >= self.words_per_batch:
            self._refill()

        if self.cpu_words is None:
            raise RuntimeError("cpu_words was not initialized")
        
        word = int(self.cpu_words[self.word_idx])
        self.word_idx += 1
        self.bits_used += 64
        return word