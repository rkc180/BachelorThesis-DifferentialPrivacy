import trace

import torch
import time
from statistics import mean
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
    


# class UnpackedBitBuffer:
#     def __init__(self, generator, use_gpu=False, words_per_batch=1 << 20):
#         self.gen = generator
#         self.words_per_batch = words_per_batch
#         self.device = "cuda" if use_gpu else "cpu"

#         self.bit_idx = 0
#         self.num_bits = 0
#         # self.bits_used = 0

#         self._refill()

#     def _refill(self):
#         words = torch.empty(self.words_per_batch, dtype=torch.int64, device=self.device)
#         words.random_(generator=self.gen)

#         if self.use_gpu:
#             arr = arr.cpu()

#         # Convert words into bits in CPU using NumPy
#         byte_array = words.numpy().view(np.uint8)
#         bits64 = np.unpackbits(byte_array, bitorder="little",).reshape(-1, 64)
#         # Drop top/sign bit, because random_ only gives 63 unbiased random bits
#         self.numpy_bits = bits64[:, :63].reshape(-1)

#         # memoryview avoids NumPy scalar overhead
#         self.bits = memoryview(self.numpy_bits)

#         self.bit_idx = 0
#         self.num_bits = self.words_per_batch * 63

#     def next_bit(self):
#         if self.bit_idx >= self.num_bits:
#             self._refill()

#         bit = self.bits[self.bit_idx]
#         self.bit_idx += 1
#         # self.bits_used += 1
#         return bit
    


class UnpackedBitBuffer:
    def __init__(self, generator, words_per_batch=1 << 20, use_gpu=False):
        self.gen = generator
        self.words_per_batch = words_per_batch
        self.bit_idx = 0
        self.num_bits = 0
        self.use_gpu = use_gpu
        self.device = "cuda" if use_gpu else "cpu"
        # print(f"Initialized UnpackedBitBuffer with use_gpu={self.use_gpu}, device={self.device}, words_per_batch={self.words_per_batch}")

        self._refill()

    def _refill(self):
        words = torch.empty(
            self.words_per_batch,
            dtype=torch.int64,
            device=self.device,
        )
        words.random_(generator=self.gen)

        if self.use_gpu:
            words = words.cpu()

        # View as bytes, unpack to bits
        byte_array = words.numpy().view(np.uint8)
        bits64 = np.unpackbits(byte_array, bitorder="little",).reshape(-1, 64)

        # Drop top/sign bit, because random_ only gives 63 random bits
        self.numpy_bits = bits64[:, :63].reshape(-1)

        self.bits = memoryview(self.numpy_bits)
        # self.bits = self.numpy_bits
        self.bit_idx = 0
        self.num_bits = self.words_per_batch * 63

    def next_bit(self):
        if self.bit_idx >= self.num_bits:
            self._refill()

        bit = self.bits[self.bit_idx]
        self.bit_idx += 1
        return bit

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

if __name__ == "__main__":
    gen1 = csprng.create_mt19937_generator(42)
    gen2 = csprng.create_mt19937_generator(42)
    gen3 = csprng.create_mt19937_generator(42)

    refills = 100
    n_bits = refills * (1 << 20) * 64
    # Benchmark UnpackedBitBuffer
    buf_unpacked = UnpackedBitBuffer(generator=gen1, words_per_batch=1 << 20, use_gpu=False)
    start = time.perf_counter()
    for _ in range(refills):
        buf_unpacked._refill() # Call refill directly to isolate the time taken by the unpacking process, since next_bit() includes some overhead from bit indexing and checking when to refill
    unpacked_time = time.perf_counter() - start
    
    
    # Benchmark ByteUnpackedBitBuffer
    buf_byte = ByteUnpackedBitBuffer(generator=gen2, bytes_per_batch=1 << 20)
    start = time.perf_counter()
    for _ in range(refills):
        buf_byte._refill() # Call refill directly to isolate the time taken by the unpacking process, since next_bit() includes some overhead from bit indexing and checking when to refill
    byte_time = time.perf_counter() - start

    
    # Benchmark ByteUnpackedBitBuffer
    buf_original = BitBuffer(generator=gen3, use_gpu=True, words_per_batch=1 << 20)
    start = time.perf_counter()
    for _ in range(refills):
        buf_original._refill() # Call refill directly to isolate the time taken by the unpacking process, since next_bit() includes some overhead from bit indexing and checking when to refill
    original_time = time.perf_counter() - start
    
    print(f"\n--- Performance Comparison (Using {refills:,} refills generated {n_bits:,} bits) ---")
    print(f"  UnpackedBitBuffer:     {unpacked_time:.4f}s ({n_bits/unpacked_time/1e6:.2f}M bits/s) using device={buf_unpacked.device}")
    print(f"  ByteUnpackedBitBuffer: {byte_time:.4f}s ({n_bits/byte_time/1e6:.2f}M bits/s) using device=cpu")
    print(f"  Original BitBuffer:    {original_time:.4f}s ({n_bits/original_time/1e6:.2f}M bits/s) using device={buf_original.device}")
    print(f"  Speedup: {unpacked_time/byte_time:.2f}x ({('faster' if byte_time < unpacked_time else 'slower')})")

    
    # Now for testing the next_bit() method in speed:

    n_bits = 10_000_000
    # Benchmark UnpackedBitBuffer next_bit()
    start = time.perf_counter()
    for _ in range(n_bits):
        buf_unpacked.next_bit()
    unpacked_time = time.perf_counter() - start

    # Benchmark ByteUnpackedBitBuffer next_bit()
    start = time.perf_counter()
    for _ in range(n_bits):
        buf_byte.next_bit()
    byte_time = time.perf_counter() - start

    # Benchmark Original BitBuffer next_bit()
    start = time.perf_counter()
    for _ in range(n_bits):
        buf_original.next_bit()
    original_time = time.perf_counter() - start
    print(f"\n--- next_bit() Performance Comparison (Generating {n_bits:,} bits) ---")
    print(f"  UnpackedBitBuffer:     {unpacked_time:.4f}s ({n_bits/unpacked_time/1e6:.2f}M bits/s)")
    print(f"  ByteUnpackedBitBuffer: {byte_time:.4f}s ({n_bits/byte_time/1e6:.2f}M bits/s)")
    print(f"  Original BitBuffer:    {original_time:.4f}s ({n_bits/original_time/1e6:.2f}M bits/s)")
    print(f"  Speedup: {unpacked_time/byte_time:.2f}x ({('faster' if byte_time < unpacked_time else 'slower')})")
    
