"""纯 Python 整数算术/range coder 基础原语。

该 coder 是经典的二进（dyadic）算术 coder，在 2**state_bits 个值构成的
整数区间上执行 E1/E2/E3 重缩放。所有概率表都转换为精确的整数累积
频率，因此编码器与解码器位精确，
且不依赖浮点运算或硬件。

正确性说明（已由测试套件中的随机往返验证）：重缩放步骤将 low/high
掩码到状态位宽内，这本身已经完成 E2 的减去 full 调整；
再额外做一次减法会破坏区间。终结阶段只发出一个 1 比特：
退出时区间必定包含 half，
解码器将缺失的比特补 0。
"""
from __future__ import annotations

from typing import Sequence

from .quantization import cumulative_frequencies, quantize_frequencies, TOTAL_FREQUENCY
from .probability import FrequencyTable, ProbabilityError, quantize_probs, conditioned_table


class RangeCodingError(ValueError):
    pass


def _entries_and_total(table):
    return cumulative_frequencies(table)


class RangeEncoder:
    """使用累积频率表进行位精确整数算术编码的编码器。"""

    def __init__(self, state_bits: int = 32):
        if state_bits < 16:
            raise ValueError("state_bits must be >= 16")
        self.state_bits = state_bits
        self.full = 1 << state_bits
        self.half = self.full >> 1
        self.quarter = self.half >> 1
        self.mask = self.full - 1

    def encode(self, symbols: Sequence, tables) -> bytes:
        if isinstance(tables, (dict, FrequencyTable)):
            tables = [tables] * len(symbols)
        else:
            tables = list(tables)
            if len(symbols) != len(tables):
                raise ValueError("symbols/tables length mismatch")
        low, high, underflow = 0, self.full - 1, 0
        bits: list = []

        def write(bit: int) -> None:
            bits.append(1 if bit else 0)

        def shift() -> None:
            nonlocal low, high, underflow
            bit = low >> (self.state_bits - 1)
            write(bit)
            for _ in range(underflow):
                write(bit ^ 1)
            underflow = 0
            low = (low << 1) & self.mask
            high = ((high << 1) | 1) & self.mask

        for symbol, table in zip(symbols, tables):
            entries, total = _entries_and_total(table)
            found = None
            for sym, lo, hi in entries:
                if sym == symbol:
                    found = (lo, hi)
                    break
            if found is None:
                raise RangeCodingError("symbol %r has zero frequency" % (symbol,))
            slo, shi = found
            span = high - low + 1
            high = low + (span * shi) // total - 1
            low = low + (span * slo) // total
            while True:
                if high < self.half:
                    shift()
                elif low >= self.half:
                    shift()
                elif low >= self.quarter and high < 3 * self.quarter:
                    underflow += 1
                    low = (low - self.quarter) << 1
                    high = ((high - self.quarter) << 1) | 1
                else:
                    break
        write(1)
        while len(bits) % 8:
            bits.append(0)
        return bytes(sum(bits[i + j] << (7 - j) for j in range(8))
                     for i in range(0, len(bits), 8))

    @classmethod
    def encode_symbols(cls, symbols, tables, state_bits: int = 32) -> bytes:
        return cls(state_bits).encode(symbols, tables)


class RangeDecoder:
    def __init__(self, data: bytes, state_bits: int = 32):
        if state_bits < 16:
            raise ValueError("state_bits must be >= 16")
        self.data = bytes(data)
        self.state_bits = state_bits
        self.full = 1 << state_bits
        self.half = self.full >> 1
        self.quarter = self.half >> 1
        self.mask = self.full - 1

    def decode(self, n_symbols: int, tables):
        if isinstance(tables, (dict, FrequencyTable)):
            tables = [tables] * n_symbols
        else:
            tables = list(tables)
            if n_symbols != len(tables):
                raise ValueError("n_symbols/tables length mismatch")
        bits = []
        for byte in self.data:
            bits.extend((byte >> (7 - i)) & 1 for i in range(8))
        pos = 0

        def read() -> int:
            nonlocal pos
            bit = bits[pos] if pos < len(bits) else 0
            pos += 1
            return bit

        low, high, code = 0, self.full - 1, 0
        for _ in range(self.state_bits):
            code = (code << 1) | read()
        result = []
        for table in tables:
            entries, total = _entries_and_total(table)
            span = high - low + 1
            value = ((code - low + 1) * total - 1) // span
            found = None
            for sym, lo, hi in entries:
                if lo <= value < hi:
                    found = (sym, lo, hi)
                    break
            if found is None:
                raise RangeCodingError("corrupt arithmetic stream or zero-frequency table")
            symbol, slo, shi = found
            result.append(symbol)
            high = low + (span * shi) // total - 1
            low = low + (span * slo) // total
            while True:
                if high < self.half:
                    low = (low << 1) & self.mask
                    high = ((high << 1) | 1) & self.mask
                    code = ((code << 1) & self.mask) | read()
                elif low >= self.half:
                    low = (low << 1) & self.mask
                    high = ((high << 1) | 1) & self.mask
                    code = ((code << 1) & self.mask) | read()
                elif low >= self.quarter and high < 3 * self.quarter:
                    low = ((low - self.quarter) << 1) & self.mask
                    high = (((high - self.quarter) << 1) | 1) & self.mask
                    code = (((code - self.quarter) << 1) | read()) & self.mask
                else:
                    break
        return result

    @classmethod
    def decode_symbols(cls, data, n_symbols, tables, state_bits: int = 32):
        return cls(data, state_bits).decode(n_symbols, tables)


RangeCodecEncoder = RangeEncoder
RangeCodecDecoder = RangeDecoder
__all__ = ["TOTAL_FREQUENCY", "FrequencyTable", "ProbabilityError", "quantize_probs",
           "conditioned_table", "quantize_frequencies", "RangeCodingError",
           "RangeEncoder", "RangeDecoder", "RangeCodecEncoder", "RangeCodecDecoder"]
