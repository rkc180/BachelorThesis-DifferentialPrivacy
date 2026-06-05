import torch
import time
import torchcsprng as csprng
import numpy as np

class BitBuffer:
    def __init__(self, generator, use_gpu=False, words_per_batch=1 << 20, trace=False):
        self.gen = generator
        self.use_gpu = use_gpu
        self.words_per_batch = words_per_batch
        self.trace = trace
        self.device = "cuda" if use_gpu else "cpu"

        # Metrics
        self.bits_used = 0
        self.refill_count = 0
        self.next_bit_count = 0

        self._refill() # Initialize the buffer immediately to avoid first-call overhead in benchmarks


    def _refill(self):
        arr = []
        t0 = 0

        if self.trace:
            t0 = time.perf_counter_ns()

        if self.use_gpu:
            arr = torch.randint(
                low=-2**63,
                high=2**63 - 1,
                size=(self.words_per_batch,),
                device="cuda",
                dtype=torch.int64,
                generator=self.gen
            ).cpu() # move to CPU for fast access when sampling (since knuth yao is on CPU)
        else:
            arr = torch.randint(
                low=-2**63,
                high=2**63 - 1,
                size=(self.words_per_batch,),
                device="cpu",
                dtype=torch.int64,
                generator=self.gen
            )

        self.cpu_words = arr
        self.word_idx = 0
        self.bits_left = 0

        # Metrics
        self.refill_count += 1

        if self.trace:
            self.refill_time_ns += time.perf_counter_ns() - t0
            self.refill_count += 1

    def next_bit(self):
        if self.bits_left == 0:
            if self.word_idx >= self.words_per_batch:
                self._refill()

            self.current_word = int(self.cpu_words[self.word_idx]) 
            # Explain why the below is not needed, since torch.randint with int64 will produce numbers in the range [-2^63, 2^63-1], which means that the sign bit is just as likely to be 0 as it is to be 1, so we will get an even distribution of bits regardless of whether we treat the number as signed or unsigned. Additionally, since we are only interested in the least significant bit when calling next_bit(), the sign bit does not affect our ability to extract random bits from the number. Therefore, we can safely treat the number as signed without any issues.
            # & 0xFFFFFFFFFFFFFFFF # ensure it's treated as unsigned, maybe problem with the sign bit? no becuase there are the same number of positive and negative numbers, but just to be safe
            self.word_idx += 1
            self.bits_left = 64

        bit = self.current_word & 1
        self.current_word >>= 1
        self.bits_left -= 1
        self.bits_used += 1

        # Metrics
        self.next_bit_count += 1
        return bit

    @property
    def refill_time_seconds(self):
        return self.refill_time_ns / 1e9
    

    


class UnpackedBitBuffer:
    def __init__(self, generator, words_per_batch=1 << 20, use_gpu=False):
        self.gen = generator
        self.words_per_batch = words_per_batch
        self.bit_idx = 0
        self.num_bits = 0
        self.use_gpu = use_gpu
        self.device = "cuda" if use_gpu else "cpu"
        # print(f"Initialized UnpackedBitBuffer with use_gpu={self.use_gpu}, device={self.device}, words_per_batch={self.words_per_batch}")
        
        self.bits_used = 0

        self._refill()

    def _refill(self):
        words = torch.empty(
            self.words_per_batch,
            dtype=torch.int64,
            device=self.device,
        )
        # words.random_(generator=self.gen)
        words.random_(torch.iinfo(torch.int64).min, to=None, generator=self.gen)

        if self.use_gpu:
            words = words.cpu()

        # View as bytes, unpack to bits
        byte_array = words.numpy().view(np.uint8)
        bits64 = np.unpackbits(byte_array, bitorder="little",).reshape(-1, 64)

        # # Drop top/sign bit, because random_ only gives 63 random bits
        # self.numpy_bits = bits64[:, :63].reshape(-1)

        # self.bits = memoryview(self.numpy_bits)
        # # self.bits = self.numpy_bits
        # self.bit_idx = 0
        # self.num_bits = self.words_per_batch * 63

        # Use all 64 bits. With from=int64_min and to=None, the sign bit is unbiased
        self.numpy_bits = bits64.reshape(-1)

        self.bits = memoryview(self.numpy_bits)
        self.bit_idx = 0
        self.num_bits = self.words_per_batch * 64

    def next_bit(self):
        if self.bit_idx >= self.num_bits:
            self._refill()

        bit = self.bits[self.bit_idx]
        self.bit_idx += 1
        return bit
    
    def get_bits_used(self):
        return self.bits_used


class ByteUnpackedBitBuffer:
    def __init__(self, generator, bytes_per_batch=(1 << 20)):
        self.gen = generator
        self.bytes_per_batch = bytes_per_batch * 8

        self.bit_idx = 0
        self.num_bits = 0

        self._refill()

    def _refill(self):
        arr = torch.empty(self.bytes_per_batch, dtype=torch.uint8, device="cpu",)
        arr.random_(0, 256, generator=self.gen)

        self.numpy_bits = np.unpackbits(arr.numpy(), bitorder="little",)

        self.bits = memoryview(self.numpy_bits)
        self.bit_idx = 0
        self.num_bits = self.bytes_per_batch * 8

    def next_bit(self):
        if self.bit_idx >= self.num_bits:
            self._refill()

        bit = self.bits[self.bit_idx]
        self.bit_idx += 1
        return bit
    
