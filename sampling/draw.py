import time
import torchcsprng as csprng
from BitStream import GPUBitBuffer, GPUBitBufferPRNG

N = 10_000_000

gen = csprng.create_random_device_generator("/dev/urandom")
buf = GPUBitBuffer(gen)
bufPRNG = GPUBitBufferPRNG()

# Warmup
for _ in range(1000):
    buf.next_bit()

start = time.perf_counter()

for _ in range(N):
    buf.next_bit()

end = time.perf_counter()

# Warmup
for _ in range(1000):
    bufPRNG.next_bit()

start2 = time.perf_counter()

for _ in range(N):
    bufPRNG.next_bit()

end2 = time.perf_counter()

elapsed = end - start
elapsed2 = end2 - start2

print(f"Generated {N:,} bits")
print(f"Time: {elapsed:.4f} seconds")
print(f"Time PRNG: {elapsed2:.4f} seconds")
print(f"Bits/sec: {N/elapsed:,.0f}")
print(f"Bits/sec PRNG: {N/elapsed2:,.0f}")