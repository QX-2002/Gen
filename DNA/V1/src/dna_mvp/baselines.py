"""固定、均匀与 k 阶 Markov 概率提供器。"""
from __future__ import annotations
from collections import defaultdict
from .quantization import quantize_frequencies, TOTAL_FREQUENCY

BASES = "ACGT"

def fixed_2bit_encode(data: bytes) -> str:
    out=[]
    for byte in data:
        out.extend(BASES[(byte >> shift) & 3] for shift in (6,4,2,0))
    return ''.join(out)

def fixed_2bit_decode(dna: str) -> bytes:
    if any(c not in BASES for c in dna) or len(dna)%4:
        raise ValueError("fixed_2bit DNA must contain A/C/G/T and length divisible by 4")
    vals={c:i for i,c in enumerate(BASES)}; out=bytearray()
    for i in range(0,len(dna),4):
        x=0
        for c in dna[i:i+4]: x=(x<<2)|vals[c]
        out.append(x)
    return bytes(out)

class UniformModel:
    def __call__(self, context: str = ""):
        return {b: 0.25 for b in BASES}
    probabilities = __call__

class MarkovModel:
    """add-alpha k 阶提供器，拟合时不跨越非 ACGT 连续片段。"""
    def __init__(self, sequence: str = "", order: int = 6, alpha: float = 1.0):
        if order < 0: raise ValueError("order must be non-negative")
        if alpha <= 0: raise ValueError("alpha must be positive")
        self.order, self.alpha = int(order), float(alpha)
        self.counts=defaultdict(lambda: defaultdict(int)); self.global_counts=defaultdict(int)
        run=''
        for ch in sequence.upper()+"\0":
            if ch in BASES:
                self.global_counts[ch]+=1
                if len(run) >= self.order: self.counts[run[-self.order:]][ch]+=1
                run += ch
            else: run=''
    def __call__(self, context: str = ""):
        ctx=context[-self.order:] if self.order else ""
        d=self.counts.get(ctx, {})
        # 上下文平滑；未出现过的上下文自然趋于均匀。
        vals={b: d.get(b,0)+self.alpha for b in BASES}
        total=sum(vals.values())
        return {b: vals[b]/total for b in BASES}
    probabilities=__call__

class UniformRangeModel(UniformModel):
    """``uniform_range`` 基线使用的均匀预测器。"""
    pass

# 实验配置中使用的显式基线名称。
def fixed_2bit_uniform(data: bytes | None = None):
    """返回固定映射 DNA；未提供数据时返回固定均匀预测器。"""
    if data is None:
        return UniformRangeModel()
    return fixed_2bit_encode(data)

def uniform_range_model():
    return UniformRangeModel()

def markov6_range_model(sequence: str, alpha: float = 1.0):
    return MarkovModel(sequence, order=6, alpha=alpha)

def markov8_range_model(sequence: str, alpha: float = 1.0):
    return MarkovModel(sequence, order=8, alpha=alpha)
