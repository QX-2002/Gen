"""概率表值对象与确定性量化辅助函数。"""
from __future__ import annotations
from dataclasses import dataclass
from .baselines import BASES
from .quantization import TOTAL_FREQUENCY, quantize_frequencies

class ProbabilityError(ValueError): pass

@dataclass(frozen=True)
class FrequencyTable:
    frequencies: tuple[int, ...]
    alphabet: tuple[str, ...] = tuple(BASES)
    total: int = TOTAL_FREQUENCY
    def __post_init__(self):
        fs=tuple(self.frequencies)
        if len(fs)!=len(self.alphabet) or len(set(self.alphabet)) != len(self.alphabet): raise ProbabilityError("invalid alphabet/frequency size")
        if self.total<=0 or any(type(f) is not int or f<0 for f in fs) or sum(fs)!=self.total: raise ProbabilityError("frequencies must be nonnegative integers summing to total")
        if any(not isinstance(x,str) or len(x)!=1 for x in self.alphabet): raise ProbabilityError("alphabet symbols must be single characters")
        object.__setattr__(self,"frequencies",fs)
    @property
    def cumulative(self):
        out=[0];
        for f in self.frequencies: out.append(out[-1]+f)
        return tuple(out)
    def index(self,symbol):
        try: i=self.alphabet.index(symbol)
        except ValueError: raise ProbabilityError(f"unknown symbol: {symbol!r}") from None
        if not self.frequencies[i]: raise ProbabilityError(f"zero-frequency symbol: {symbol!r}")
        return i
    def range(self,symbol, lo=0, hi=None):
        i=self.index(symbol); c=self.cumulative
        if hi is None: hi=lo + 1
        span=hi-lo
        return lo + (span*c[i])//self.total, lo + (span*c[i+1])//self.total
    def symbol_at(self,value):
        if not 0<=value<self.total: raise ProbabilityError("cumulative value out of range")
        c=self.cumulative
        for i in range(len(self.alphabet)):
            if c[i] <= value < c[i+1]: return self.alphabet[i]
        raise ProbabilityError("value falls in zero-frequency bin")

def quantize_probs(probabilities, total=TOTAL_FREQUENCY, *, alphabet=BASES):
    if isinstance(probabilities, dict): probabilities=[probabilities.get(a,0.0) for a in alphabet]
    vals=list(probabilities)
    if len(vals)!=len(alphabet): raise ProbabilityError("probability/alphabet size mismatch")
    try: fs=quantize_frequencies(vals,total)
    except (ValueError,TypeError) as exc: raise ProbabilityError(str(exc)) from exc
    return FrequencyTable(tuple(fs),tuple(alphabet),int(total))

def conditioned_table(probabilities, allowed, total=TOTAL_FREQUENCY, *, alphabet=BASES):
    allowed=set(allowed)
    if not allowed: raise ProbabilityError("allowed set is empty")
    vals=dict(zip(alphabet, probabilities)) if not isinstance(probabilities,dict) else probabilities
    masked={a:(vals.get(a,0) if a in allowed else 0) for a in alphabet}
    if sum(float(v) for v in masked.values()) <= 0: raise ProbabilityError("allowed probability mass is zero")
    return quantize_probs(masked,total,alphabet=alphabet)
