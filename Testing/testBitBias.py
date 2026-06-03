from pythonImp.BitBuffer import UnpackedBitBuffer
import torchcsprng as csprng
gen = csprng.create_random_device_generator("/dev/random")
bitbuf = UnpackedBitBuffer(gen, words_per_batch=1 << 16)

count = 0
N = 10_000_000

for _ in range(N):
    count += bitbuf.next_bit()

print(f"Mean bit ({N:,} sims): {count / N}")