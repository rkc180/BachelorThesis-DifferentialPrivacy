import time

from snapToGrid_cy import sample_snapped_point
import numpy as np
import torchcsprng as csprng
from BitStream_cy import BitBuffer
import torch


use_gpu = torch.cuda.is_available()
gen = csprng.create_random_device_generator("/dev/random")
bitbuf = BitBuffer(gen, words_per_batch=1 << 16, use_gpu=use_gpu, track_timings=True)

#sample_snapped_point(fx=10.0, alpha=4, gamma=0.3, sensitivity=1.5, symmetric=True, verbose=True)
n = 50000
fx_values = np.random.randint(-20, 20, size=n) # Dataset

start_time = time.perf_counter()
a = np.random.rand()
b = np.random.rand()
epsilon = 1
delta = 1e-5
sensitivity = 1
sigma = (np.sqrt(2 * np.log(1.25 / delta)) * sensitivity) / epsilon

buildTimeFinal = 0
buildMatrixTimeFinal = 0
drawTimeFinal = 0
bitbuf.reset_stats()

for i in range(n):
    gamma = (a * i + b) # % 1 can be left out since we both add and subtract it, so it cancels out
    snapped_point, buildTime, buildMatrixTime, drawTime = sample_snapped_point(fx=fx_values[i], alpha=2, gamma=gamma, sigma=sigma, bitbuf=bitbuf, symmetric=True, timings=True)
    buildTimeFinal += buildTime
    buildMatrixTimeFinal += buildMatrixTime
    drawTimeFinal += drawTime
end_time_snapped = time.perf_counter()
used_bits_per_sample_timed = bitbuf.bits_used / n
bitbuf.reset_stats()
start_time_snapped_no_timings = time.perf_counter()
for i in range(n):
    gamma = (a * i + b) # Recalc for likewise benchmark
    sample_snapped_point(fx=fx_values[i], alpha=2, gamma=gamma, sigma=sigma, bitbuf=bitbuf, symmetric=True, timings=False)
end_time_snapped_no_timings = time.perf_counter()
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

totalTimeSnapped = end_time_snapped - start_time
totalTimeSnappedNoTimings = end_time_snapped_no_timings - start_time_snapped_no_timings
print("Snapped sampling (with timings):")
print(f"Total time taken: {printFormattedSeconds(totalTimeSnapped)}")
print("===================================")
totalOverheadTime = buildTimeFinal + buildMatrixTimeFinal + drawTimeFinal
print(f"Total overhead time (build + build matrix + draw): {printFormattedSeconds(totalOverheadTime)}")
print(f"Build time: {printFormattedSeconds(buildTimeFinal)}")
print(f"Build matrix time: {printFormattedSeconds(buildMatrixTimeFinal)}")
print(f"Draw time: {printFormattedSeconds(drawTimeFinal)}")
print(f"Bits used: {used_bits_per_sample_timed:.2f} bits/sample")
print(f"Bit buffer refill time: {printFormattedSeconds(bitbuf.refill_time_seconds)}")
print(f"Bit buffer refills: {bitbuf.refill_count}")
print("==================================")
print("Snapped sampling (no timings):")
print(f"Total time taken: {printFormattedSeconds(totalTimeSnappedNoTimings)}")
print(f"Bits used: {bitbuf.bits_used / n:.2f} bits/sample")
print(f"Bit buffer refill time: {printFormattedSeconds(bitbuf.refill_time_seconds)}")
print(f"Bit buffer refills: {bitbuf.refill_count}")
