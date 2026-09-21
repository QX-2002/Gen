"""固定整数、由模型条件化的 DNA range codec。

算术区间用精确的 ``Fraction`` 值表示。
这里刻意采用纯 Python 实现，协议决策绝不依赖浮点区间边界
或加速器行为。确定性的固定 2 比特 DNA 头部携带源比特长度
与 body 长度，使得空载荷和带前导零的载荷
都能自定界。
"""
from __future__ import annotations
import struct
from .baselines import BASES, UniformModel, fixed_2bit_encode, fixed_2bit_decode
from .constraints import ConstraintConfig, ConstraintState, DeadEndError, allowed_bases, allowed_base_renormalization
from .frame import Frame, FrameError
from .quantization import quantize_frequencies, TOTAL_FREQUENCY

_PACKET_MAGIC=b"DNRG"; _PACKET_VERSION=1
_PACKET=struct.Struct(">4sBBHII")  # magic、version、codec id、flags、source bits、body nt
# 每个 2 比特头部符号使用固定的、自同步的 3-nt 码字。
# 与原始 2 比特头部不同，这样完整的逻辑 DNA 能与算术
# body 服从相同的硬约束。
_HEADER_CODES=("ACG", "ACT", "CAG", "CAT")
_HEADER_DNA_LEN=_PACKET.size*4*3

class CodecError(ValueError): pass

def _table(model, context, allowed, total):
    try: p=model.probabilities(context)
    except AttributeError: p=model(context)
    if not isinstance(p, dict):
        p=dict(zip(BASES,p))
    p=allowed_base_renormalization(p, context, allowed) if isinstance(allowed, ConstraintConfig) else p
    return quantize_frequencies(p,total)

def _allowed_table(model, context, cfg, total):
    try: p=model.probabilities(context)
    except AttributeError: p=model(context)
    if not isinstance(p, dict): p=dict(zip(BASES,p))
    p=allowed_base_renormalization(p, context, cfg)
    return quantize_frequencies(p,total)

def _child(lo, hi, cumulative, total):
    width = hi - lo
    return lo + (width * cumulative[0]) // total, lo + (width * cumulative[1]) // total


def _encode_header(data: bytes, cfg: ConstraintConfig) -> str:
    """用普通的可逆 2 比特映射编码固定元数据。

    信封刻意不受 body 约束限制，以保证每个字节值都可表示。硬约束作用于
    range body。
    """
    prefix = ""
    out = []
    for byte in data:
        for shift in (6, 4, 2, 0):
            code = _HEADER_CODES[(byte >> shift) & 3]
            for base in code:
                if base not in allowed_bases(prefix, cfg):
                    raise DeadEndError("constraints leave no valid header codeword")
                prefix += base
            out.append(code)
    return "".join(out)


def _decode_header(dna: str, cfg: ConstraintConfig) -> bytes:
    if len(dna) != _HEADER_DNA_LEN:
        raise CodecError("invalid header length")
    prefix = ""
    values = []
    for pos in range(0, len(dna), 3):
        code = dna[pos:pos + 3]
        if code not in _HEADER_CODES:
            raise CodecError("invalid header codeword")
        for base in code:
            if base not in allowed_bases(prefix, cfg):
                raise CodecError("header violates constraints")
            prefix += base
        values.append(_HEADER_CODES.index(code))
    out = bytearray()
    for pos in range(0, len(values), 4):
        value = 0
        for item in values[pos:pos + 4]:
            value = (value << 2) | item
        out.append(value)
    return bytes(out)

def _encode_body(data, model, cfg, total):
    bits = len(data) * 8
    if bits == 0: return ""
    x = int.from_bytes(data, "big"); modulus = 1 << bits
    lo, hi, prefix = 0, modulus, ""
    out = []
    for _ in range(max(64, bits * 8 + 256)):
        if hi - lo <= 1: return ''.join(out)
        table = _allowed_table(model, prefix, cfg, total)
        cursor = 0; found = None
        for b in BASES:
            nxt = cursor + table[b]
            if table[b]:
                child = _child(lo, hi, (cursor, nxt), total)
                if child[0] <= x < child[1]:
                    if child[1] <= child[0]:
                        raise CodecError("non-terminating zero-width arithmetic partition")
                    if found is not None: raise CodecError("ambiguous arithmetic partition")
                    found = (b, child)
            cursor = nxt
        if found is None: raise CodecError("payload outside arithmetic partition")
        b, (lo, hi) = found; out.append(b); prefix += b
    raise CodecError("non-terminating arithmetic body")

def _decode_body(body, bits, model, cfg, total):
    if any(c not in BASES for c in body): raise CodecError("DNA body contains illegal base")
    if bits == 0:
        if body: raise CodecError("non-empty body for empty payload")
        return b""
    modulus = 1 << bits; lo, hi, prefix = 0, modulus, ""
    for i, b in enumerate(body):
        if hi - lo <= 1: raise CodecError("trailing DNA after arithmetic termination")
        table = _allowed_table(model, prefix, cfg, total); idx = BASES.index(b)
        cursor = sum(table[c] for c in BASES[:idx]); nxt = cursor + table[b]
        if not table[b]: raise CodecError("DNA symbol has zero frequency under model")
        lo, hi = _child(lo, hi, (cursor, nxt), total)
        if hi <= lo: raise CodecError("zero-width arithmetic interval")
        prefix += b
    if hi - lo != 1: raise CodecError("truncated/nonterminating arithmetic body")
    return lo.to_bytes((bits + 7) // 8, "big")

class RangeCodec:
    """MVP DNA range 包协议的便捷外观类。"""
    def __init__(self, model=None, constraints=None, total=TOTAL_FREQUENCY, codec_id=1):
        self.encoder = DNAEncoder(model, constraints, total, codec_id)
        self.decoder = DNADecoder(model, constraints, total, codec_id)
    def encode(self, payload: bytes, **kwargs):
        return self.encoder.encode(payload, **kwargs)
    def decode(self, dna: str, **kwargs):
        return self.decoder.decode(dna, **kwargs)

class DNAEncoder:
    def __init__(self, model=None, constraints: ConstraintConfig|None=None, total: int=TOTAL_FREQUENCY, codec_id: int=1, flags: int=0):
        self.model=model or UniformModel(); self.constraints=constraints or ConstraintConfig(); self.total=int(total); self.codec_id=int(codec_id); self.flags=int(flags)
        if self.total <= 0: raise ValueError("total must be positive")
    def encode(self, payload: bytes, *, frame: bool=False, image_id=0, width=0, height=0) -> str:
        source=Frame(payload,image_id,width,height,codec_id=self.codec_id).to_bytes() if frame else bytes(payload)
        body=_encode_body(source,self.model,self.constraints,self.total)
        header=_PACKET.pack(_PACKET_MAGIC,_PACKET_VERSION,self.codec_id,self.flags,len(source)*8,len(body))
        return _encode_header(header, self.constraints)+body
    __call__=encode

class DNADecoder:
    def __init__(self, model=None, constraints: ConstraintConfig|None=None, total: int=TOTAL_FREQUENCY, codec_id: int=1):
        self.model=model or UniformModel(); self.constraints=constraints or ConstraintConfig(); self.total=int(total); self.codec_id=int(codec_id)
    def decode(self, dna: str, *, frame: bool=False):
        if any(c not in BASES for c in dna): raise CodecError("DNA contains illegal base")
        if len(dna) < _HEADER_DNA_LEN: raise CodecError("truncated packet header")
        header=_decode_header(dna[:_HEADER_DNA_LEN], self.constraints)
        magic,version,codec,flags,bits,nbody=_PACKET.unpack(header)
        if magic!=_PACKET_MAGIC or version!=_PACKET_VERSION: raise CodecError("unsupported packet version")
        if codec != self.codec_id: raise CodecError("codec id mismatch")
        if nbody != len(dna)-_HEADER_DNA_LEN: raise CodecError("DNA length/header mismatch")
        if bits % 8: raise CodecError("source bit length is not byte aligned")
        payload=_decode_body(dna[_HEADER_DNA_LEN:],bits,self.model,self.constraints,self.total)
        if frame:
            try: return Frame.from_bytes(payload)
            except FrameError as exc: raise CodecError(str(exc)) from exc
        return payload
    __call__=decode

def encode(payload: bytes, model=None, constraints=None, **kwargs):
    return DNAEncoder(model,constraints).encode(payload, **kwargs)
def decode(dna: str, model=None, constraints=None, **kwargs):
    return DNADecoder(model,constraints).decode(dna, **kwargs)

__all__=["RangeCodec","DNAEncoder","DNADecoder","CodecError","encode","decode"]
