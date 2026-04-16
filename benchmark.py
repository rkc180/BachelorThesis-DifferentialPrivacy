import time

from sampling.snapToGrid_cy import sample_snapped_point, sample_snapped_points_affine_gamma
import numpy as np
import torchcsprng as csprng
from sampling.BitStream_cy import BitBuffer
import torch


use_gpu = torch.cuda.is_available()

#sample_snapped_point(fx=10.0, alpha=4, gamma=0.3, sensitivity=1.5, symmetric=True, verbose=True)
n = 1_000_000
fx_values = np.random.randint(-20, 20, size=n).astype(np.float64) # Dataset

start_time = time.perf_counter()
a = np.random.rand()
b = np.random.rand()
epsilon = 1
delta = 1e-5
sensitivity = 1
sigma = (np.sqrt(2 * np.log(1.25 / delta)) * sensitivity) / epsilon

scalar_gen = csprng.create_random_device_generator("/dev/random")
scalar_bitbuf = BitBuffer(scalar_gen, words_per_batch=1 << 16, use_gpu=use_gpu, track_timings=True)

scalar_bitbuf.reset_stats()

start_time_snapped = time.perf_counter()
for i in range(n):
    gamma = (a * i + b) # % 1 can be left out since we both add and subtract it, so it cancels out
    sample_snapped_point(
        fx=fx_values[i],
        alpha=2,
        gamma=gamma,
        sigma=sigma,
        bitbuf=scalar_bitbuf,
        symmetric=True,
    )
end_time_snapped = time.perf_counter()

bulk_gen = csprng.create_random_device_generator("/dev/random")
bulk_bitbuf = BitBuffer(bulk_gen, words_per_batch=1 << 16, use_gpu=use_gpu, track_timings=True)
bulk_bitbuf.reset_stats()

start_time_bulk = time.perf_counter()
sample_snapped_points_affine_gamma(
    fx_values=fx_values,
    alpha=2,
    sigma=sigma,
    bitbuf=bulk_bitbuf,
    gamma_a=a,
    gamma_b=b,
    start_index=0,
    symmetric=True,
)
end_time_bulk = time.perf_counter()
# for i in range(n):
#     noise = torch.randint(
#                 low=-2**63,
#                 high=2**63 - 1,
#                 size=(1,),
#                 device="cuda",
#                 dtype=torch.int64,
#                 generator=gen
#             )
#     result_point = fx_values[i] + noise.item()
# end_time_std = time.perf_counter() 

def printFormattedSeconds(seconds):
    if seconds >= 1.0:
        return (f"{seconds:.6f} seconds")
    elif seconds >= 1e-3:
        return (f"{seconds * 1000:.3f} ms")
    else:
        return (f"{seconds * 1000000:.3f} μs")

# print("Standard sampling:")
# print(f"Bits used: {64:.2f} bits/sample")
# totalTimeStd = end_time_std - end_time_snapped
# print (f"Total time taken: {printFormattedSeconds(totalTimeStd)}")
# print("===================================")
# print("Snapped sampling:")
# print(f"Bits used: {bitbuf.bits_used / n:.2f} bits/sample")

totalTimeSnapped = end_time_snapped - start_time_snapped
totalTimeBulk = end_time_bulk - start_time_bulk

print("Snapped sampling (scalar loop):")
print(f"Total time taken: {printFormattedSeconds(totalTimeSnapped)}")
print(f"Bits used: {scalar_bitbuf.bits_used / n:.2f} bits/sample")
print(f"Bit buffer refill time: {printFormattedSeconds(scalar_bitbuf.refill_time_seconds)}")
print(f"Bit buffer refills: {scalar_bitbuf.refill_count}")
print("===================================")
print("Snapped sampling (bulk affine):")
print(f"Total time taken: {printFormattedSeconds(totalTimeBulk)}")
print(f"Bits used: {bulk_bitbuf.bits_used / n:.2f} bits/sample")
print(f"Bit buffer refill time: {printFormattedSeconds(bulk_bitbuf.refill_time_seconds)}")
print(f"Bit buffer refills: {bulk_bitbuf.refill_count}")
