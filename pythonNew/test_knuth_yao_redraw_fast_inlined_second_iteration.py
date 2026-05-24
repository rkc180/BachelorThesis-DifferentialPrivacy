"""
Test that knuth_yao_redraw_fast_inlined can restart after one full table scan.

Run from the repo root with:
    python -B pythonNew/test_knuth_yao_redraw_fast_inlined_second_iteration.py
"""

from pathlib import Path
import sys
import types


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# knuthYao imports torchcsprng for benchmark helpers, but this test does not use it.
sys.modules.setdefault("torchcsprng", types.SimpleNamespace())

from pythonNew.knuthYao import get_rows_by_col, knuth_yao_redraw_fast_inlined


class FixedBitBuffer:
    def __init__(self, bits):
        self.bits = memoryview(bytes(bits))
        self.bit_idx = 0
        self.num_bits = len(bits)
        self.refill_count = 0

    def _refill(self):
        self.refill_count += 1
        raise AssertionError("FixedBitBuffer ran out of bits")


def represented_mass(rows_by_col):
    return sum(len(rows) * (0.5 ** (col_idx + 1)) for col_idx, rows in enumerate(rows_by_col))


def accepts_in_one_pass(rows_by_col, bits):
    d = 0
    for rows, bit in zip(rows_by_col, bits):
        d = (d << 1) | bit
        m = len(rows)
        if d < m:
            return True
        d -= m
    return False


def test_redraw_fast_inlined_retries_after_truncated_probability_mass():
    probabilities = [1.0 / 3.0, 2.0 / 3.0]
    rows_by_col = get_rows_by_col(probabilities, max_bits=2)

    assert rows_by_col == ((1,), (0,))
    assert abs(sum(probabilities) - 1.0) < 1e-15

    table_mass = represented_mass(rows_by_col)
    missing_mass = 1.0 - table_mass
    print(f"missing_probability_mass: {missing_mass:.17g}")

    assert abs(table_mass - 0.75) < 1e-15

    first_pass_bits = [1, 1]
    assert not accepts_in_one_pass(rows_by_col, first_pass_bits)

    bitbuf = FixedBitBuffer(first_pass_bits + [0])
    sampled_idx = knuth_yao_redraw_fast_inlined(bitbuf, rows_by_col)

    assert sampled_idx == 1
    assert bitbuf.bit_idx == 3
    assert bitbuf.refill_count == 0


if __name__ == "__main__":
    test_redraw_fast_inlined_retries_after_truncated_probability_mass()
    print("PASS: knuth_yao_redraw_fast_inlined retries after missed truncated mass")
