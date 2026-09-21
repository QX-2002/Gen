"""将概率确定性地转换为整数频率。"""
from __future__ import annotations
from collections.abc import Mapping, Sequence
import math

TOTAL_FREQUENCY = 1 << 16


def quantize_frequencies(probabilities, total: int = TOTAL_FREQUENCY):
    """返回恰好求和为 *total* 的整数频率。

    先向下取整，再用最大余数法分配。并列情况按输入顺序解决，
    使输出在 Python 进程与硬件之间保持稳定。
    Mapping 输入返回 dict；序列返回 list。
    """
    if total <= 0:
        raise ValueError("total must be positive")
    if isinstance(probabilities, Mapping):
        keys = list(probabilities)
        vals = [probabilities[k] for k in keys]
        out_kind = "mapping"
    else:
        vals = list(probabilities)
        keys = list(range(len(vals)))
        out_kind = "sequence"
    if not vals:
        raise ValueError("at least one probability is required")
    clean = []
    for p in vals:
        p = float(p)
        if not math.isfinite(p) or p < 0:
            raise ValueError("probabilities must be finite and non-negative")
        clean.append(p)
    s = sum(clean)
    if s <= 0:
        raise ValueError("probabilities must have a positive sum")
    scaled = [p / s * total for p in clean]
    freq = [int(math.floor(x)) for x in scaled]
    # 字母表较小时，正概率符号不能消失。
    for i, p in enumerate(clean):
        if p > 0 and freq[i] == 0:
            freq[i] = 1
    delta = total - sum(freq)
    remainders = [scaled[i] - math.floor(scaled[i]) for i in range(len(vals))]
    if delta > 0:
        # 稳定排序：以索引作为确定性的并列裁决依据。
        order = sorted(range(len(vals)), key=lambda i: (-remainders[i], i))
        for i in order[:delta]:
            freq[i] += 1
    elif delta < 0:
        # 这只可能由上面的最小为 1 修正导致。
        # 可能有多个符号从 0 被提升，因此当仅有一个符号承担超出量时，
        # 对 freq > 1 的符号做单次遍历可能留下残差；
        # 需从最大频率开始反复遍历以移除多余量。
        order = sorted((i for i, f in enumerate(freq) if f > 1),
                       key=lambda i: (-freq[i], -remainders[i], i))
        while delta < 0 and order:
            i = order[0]
            take = min(-delta, freq[i] - 1)
            freq[i] -= take
            delta += take
            if freq[i] <= 1:
                order.pop(0)
        if delta:
            raise ValueError("alphabet is too large for requested total")
    result = dict(zip(keys, freq)) if out_kind == "mapping" else freq
    return result


def quantize_probabilities(probabilities, total: int = TOTAL_FREQUENCY):
    """供 codec 调用方使用的、具有描述性名称的别名。"""
    return quantize_frequencies(probabilities, total=total)


def cumulative_frequencies(frequencies):
    """从 mapping/list 构建 ``[(symbol, low, high), ...]``。"""
    if hasattr(frequencies, "alphabet") and hasattr(frequencies, "frequencies"):
        items = list(zip(frequencies.alphabet, frequencies.frequencies))
    else:
        items = list(frequencies.items()) if isinstance(frequencies, Mapping) else list(enumerate(frequencies))
    total = sum(int(v) for _, v in items)
    if total <= 0:
        raise ValueError("frequency total must be positive")
    out, cursor = [], 0
    for symbol, value in items:
        value = int(value)
        if value < 0:
            raise ValueError("frequency must be non-negative")
        if value:
            out.append((symbol, cursor, cursor + value))
        cursor += value
    if cursor != total:
        raise AssertionError("invalid cumulative frequencies")
    return out, total
