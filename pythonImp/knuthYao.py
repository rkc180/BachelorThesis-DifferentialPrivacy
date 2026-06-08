import torch
# from BitBuffer import BitBuffer, UnpackedBitBuffer
import torchcsprng as csprng
import time
import numpy as np

def build_probability_matrix(probs, max_bits=64):
    p = np.asarray(probs, dtype=np.float64).copy()
    n = p.shape[0]
    matrix = np.zeros((max_bits, n), dtype=np.int8)

    for j in range(max_bits):
        p *= 2.0
        bits = (p >= 1.0)
        matrix[j] = bits
        p -= bits.astype(np.float64)

    return matrix

def get_rows_by_col(probabilities, max_bits=64):  
    probs_np = np.asarray(probabilities, dtype=np.float64)
    p = probs_np.copy() # Maybe change later
    rows_by_col = []

    for _ in range(max_bits):
        p *= 2.0
        bits = (p >= 1.0)
        p -= bits.astype(np.float64)

        rows = tuple(np.flatnonzero(bits)[::-1].tolist()) # Rækkerne i denne kolonne hvor bit er 1, i omvendt rækkefølge (så den største række kommer først)
        rows_by_col.append(rows)

    rows_by_col = tuple(rows_by_col)
    return rows_by_col


# This is the original version of knuth_yao_redraw, included for benchmarking against the optimized versions above
def knuth_yao_redraw(bit_buffer, probability_matrix: torch.tensor):
    cols = probability_matrix.shape[0]
    rows = probability_matrix.shape[1]
    r = 0
    d = 0.0

    while True:
        d = 0

        for col in range(cols):
            r = bit_buffer.next_bit()
            d = 2 * d + (1 - r)

            for row in range(rows - 1, -1, -1):
                d -= probability_matrix[col, row]
                if d < 0:
                    return row


def knuth_yao_redraw_fast(bit_buffer, rows_by_col): # Faster than redraw_fast_inlined if called only a few times
    next_bit = bit_buffer.next_bit

    while True:
        d = 0

        for rows in rows_by_col:
            d = (d << 1) | (1-next_bit())

            m = len(rows)
            if d < m:
                return rows[d]

            d -= m



def knuth_yao_redraw_fast_inlined(bit_buffer, rows_by_col): # Faster than redraw_fast if called many times
    bits = bit_buffer.bits
    bit_idx = bit_buffer.bit_idx
    num_bits = bit_buffer.num_bits
    refill = bit_buffer._refill
    bits_used = bit_buffer.bits_used

    while True:
        d = 0

        for row in rows_by_col: 
            if bit_idx >= num_bits:
                refill()
                bits = bit_buffer.bits
                bit_idx = bit_buffer.bit_idx
                num_bits = bit_buffer.num_bits

            bit = bits[bit_idx]
            bit_idx += 1
            bits_used += 1

            d = (d << 1) | (1 - bit)

            m = len(row)
            if d < m:
                bit_buffer.bit_idx = bit_idx
                bit_buffer.bits_used = bits_used
                return row[d]

            d -= m

