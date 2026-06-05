from pythonImp.BitBuffer import UnpackedBitBuffer as UnpackedBitBufferPy
from cythonImp.BitStream import BitBuffer as BitBufferCy
import torchcsprng as csprng
gen = csprng.create_random_device_generator("/dev/random")
bitbufPy = UnpackedBitBufferPy(gen, words_per_batch=1 << 16)
bitbufCy = BitBufferCy(gen, words_per_batch=1 << 16)


# Returns mean bit
def monte_carlo_bit_sim(bitbuf, n):
    count = 0
    for _ in range(n):
        if bitbuf is bitbufPy:
            count += bitbuf.next_bit()
        else:
            count += bitbuf.py_next_bit()
    return count/n

def test_monte_carlo_bit_sim():
    n = 10_000_000
    mean_bit_py = monte_carlo_bit_sim(bitbufPy, n)
    mean_bit_cy = monte_carlo_bit_sim(bitbufCy, n)
    assert abs(mean_bit_py - 0.5) < 0.01, f"Mean bit from Python implementation is {mean_bit_py}, expected ~0.5"
    assert abs(mean_bit_cy - 0.5) < 0.01, f"Mean bit from Cython implementation is {mean_bit_cy}, expected ~0.5"