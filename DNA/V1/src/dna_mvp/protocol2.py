"""MVP2 流协议：整个包都经模型编码，没有固定封装。

MVP1 输出一个由三核苷酸码字构成的固定 192-nt 头，然后只对帧主体做
range coding。该封装在每个样本中都相同，因此既是长度开销，也是
一个容易被检测器利用的特征。

MVP2 改为把携带逐样本 nonce 的紧凑头加上帧，打包进一个定长逻辑 source，
并在（已校准的）模型下对整个 source 做 range coding，因此每个输出的碱基
都依赖于 payload 和 nonce。逻辑 source 的长度是一个带版本号的 codec 参数，
使解码器无需任何传输的长度字段，就能使用与编码器完全相同的整数模数：

    source = P2 header (12 bytes: magic, nonce, version, codec, flags, frame_len)
             + frame bytes

由于 source 定长且其首字节为非零 magic 0x50，解码得到的整数能逐字节
映射回 source。nonce 紧跟在 magic 之后，因此改变它会改变开头的模型生成
碱基，而不会留下很长的公共前缀。
"""
from __future__ import annotations

import math
import struct
from typing import Dict, List, Optional, Sequence

import torch

from .baselines import BASES
from .dna_lm import BASE_TO_ID, BOS
from .quantization import TOTAL_FREQUENCY, quantize_frequencies
from .softconstraint import SoftConstraintConfig, adjust_probabilities

P2_MAGIC = b"P2"
P2_VERSION = 2
# magic(2) nonce(4) version(1) codec_id(1) flags(1) reserved(1) frame_len(2)
P2_HEADER = struct.Struct(">2sIBBBBH")
P2_HEADER_SIZE = P2_HEADER.size
P2_FLAGS_NONE = 0


class Codec2Error(ValueError):
    """格式错误的 MVP2 流、头或算术状态。"""


def pack_stream_source(frame_bytes: bytes, *, codec_id: int = 1, version: int = P2_VERSION,
                       flags: int = 0, nonce: int = 0) -> bytes:
    """将 P2 头（含 nonce）和帧打包进逻辑 source。"""
    frame = bytes(frame_bytes)
    if len(frame) > 0xFFFF:
        raise Codec2Error("frame too large for P2 header")
    header = P2_HEADER.pack(P2_MAGIC, int(nonce) & 0xFFFFFFFF, int(version) & 0xFF,
                            int(codec_id) & 0xFF, int(flags) & 0xFF, 0, len(frame))
    return header + frame


def parse_stream_source(source: bytes) -> Dict[str, object]:
    """校验并拆分解码后的 P2 source。"""
    raw = bytes(source)
    if len(raw) < P2_HEADER_SIZE:
        raise Codec2Error("truncated P2 header")
    magic, nonce, version, codec_id, flags, reserved, frame_len = P2_HEADER.unpack(raw[:P2_HEADER_SIZE])
    if magic != P2_MAGIC:
        raise Codec2Error("bad P2 magic")
    if version != P2_VERSION:
        raise Codec2Error("unsupported P2 version: " + str(version))
    if reserved != 0:
        raise Codec2Error("P2 reserved field must be zero")
    body = raw[P2_HEADER_SIZE:]
    if len(body) < frame_len:
        raise Codec2Error("P2 frame length exceeds source")
    frame = body[:frame_len]
    padding = body[frame_len:]
    return {"codec_id": int(codec_id), "flags": int(flags), "frame": frame,
            "frame_len": int(frame_len), "nonce": int(nonce), "padding": padding}


def source_size(frame_len: int) -> int:
    return P2_HEADER_SIZE + int(frame_len)


class StreamCodec:
    """针对定长逻辑 source 的 range codec。"""

    def __init__(self, model, constraint: Optional[SoftConstraintConfig] = None,
                 total: int = TOTAL_FREQUENCY, source_bytes: int = 100,
                 codec_id: int = 1, primer: str = ""):
        if int(total) <= 0:
            raise Codec2Error("total must be positive")
        if int(source_bytes) <= 0:
            raise Codec2Error("source_bytes must be positive")
        if any(ch not in BASES for ch in primer):
            raise Codec2Error("primer must contain only A/C/G/T")
        self.model = model
        self.constraint = constraint or SoftConstraintConfig()
        self.total = int(total)
        self.source_bytes = int(source_bytes)
        self.codec_id = int(codec_id)
        self.primer = primer

    def _table(self, context: str) -> Dict[str, int]:
        try:
            probs = self.model.probabilities(context)
        except AttributeError:
            probs = self.model(context)
        if not isinstance(probs, dict):
            probs = dict(zip(BASES, probs))
        probs = adjust_probabilities(probs, context, self.constraint)
        return quantize_frequencies(probs, self.total)

    def encode(self, source: bytes) -> str:
        raw = bytes(source)
        if len(raw) != self.source_bytes:
            raise Codec2Error("source length %d != configured %d" % (len(raw), self.source_bytes))
        bits = 8 * self.source_bytes
        x = int.from_bytes(raw, "big")
        lo, hi = 0, 1 << bits
        prefix = self.primer
        out = []
        limit = bits * 8 + 2048
        for _ in range(limit):
            if hi - lo <= 1:
                break
            table = self._table(prefix)
            width = hi - lo
            cursor = 0
            found = None
            for b in BASES:
                nxt = cursor + table[b]
                if table[b]:
                    clo = lo + (width * cursor) // self.total
                    chi = lo + (width * nxt) // self.total
                    if clo <= x < chi:
                        if found is not None:
                            raise Codec2Error("ambiguous arithmetic partition")
                        found = (b, clo, chi)
                cursor = nxt
            if found is None:
                raise Codec2Error("source outside arithmetic partition")
            b, lo, hi = found
            out.append(b)
            prefix += b
        if hi - lo != 1:
            raise Codec2Error("non-terminating arithmetic stream")
        return "".join(out)

    def decode(self, dna: str) -> bytes:
        text = "".join(ch for ch in dna.upper())
        if any(ch not in BASES for ch in text):
            raise Codec2Error("DNA contains illegal base")
        lo, hi = 0, 1 << (8 * self.source_bytes)
        prefix = self.primer
        for b in text:
            if hi - lo <= 1:
                raise Codec2Error("trailing DNA after arithmetic termination")
            table = self._table(prefix)
            idx = BASES.index(b)
            if table[b] <= 0:
                raise Codec2Error("DNA symbol has zero frequency under model")
            cursor = 0
            for c in BASES[:idx]:
                cursor += table[c]
            nxt = cursor + table[b]
            width = hi - lo
            base_lo = lo
            lo = base_lo + (width * cursor) // self.total
            hi = base_lo + (width * nxt) // self.total
            prefix += b
        if hi - lo != 1:
            raise Codec2Error("truncated/nonterminating arithmetic stream")
        return lo.to_bytes(self.source_bytes, "big")


class MVP2Codec:
    """便捷门面：输入帧字节，输出 P2 DNA 并可还原。"""

    def __init__(self, model, constraint: Optional[SoftConstraintConfig] = None,
                 total: int = TOTAL_FREQUENCY, codec_id: int = 1,
                 primer: str = "", frame_len: int = 88,
                 source_bytes: Optional[int] = None):
        self.codec_id = int(codec_id)
        self.frame_len = int(frame_len)
        self.source_bytes = int(source_bytes or source_size(self.frame_len))
        self.stream = StreamCodec(model, constraint, total, self.source_bytes,
                                  codec_id=self.codec_id, primer=primer)

    def encode_frame(self, frame_bytes: bytes, *, nonce: int = 0) -> str:
        source = pack_stream_source(frame_bytes, codec_id=self.codec_id, nonce=nonce)
        if len(source) < self.source_bytes:
            source = source + bytes([0]) * (self.source_bytes - len(source))
        return self.stream.encode(source)

    def decode_frame(self, dna: str) -> bytes:
        source = self.stream.decode(dna)
        info = parse_stream_source(source)
        if int(info["codec_id"]) != self.codec_id:
            raise Codec2Error("codec id mismatch")
        return bytes(info["frame"])


def encode_frame(model, frame_bytes: bytes, *, constraint=None, total=TOTAL_FREQUENCY,
                 nonce: int = 0, primer="", source_bytes=None) -> str:
    codec = MVP2Codec(model, constraint=constraint, total=total, primer=primer,
                      frame_len=len(frame_bytes), source_bytes=source_bytes)
    return codec.encode_frame(frame_bytes, nonce=nonce)


def decode_frame(model, dna: str, *, constraint=None, total=TOTAL_FREQUENCY,
                 frame_len: int = 88, primer: str = "", source_bytes=None) -> bytes:
    codec = MVP2Codec(model, constraint=constraint, total=total, primer=primer,
                      frame_len=frame_len, source_bytes=source_bytes)
    return codec.decode_frame(dna)


def tail_frequencies(width: int):
    """当算术区间窄于 total 时使用的均匀划分。

    使用向下取整除法时，一旦 width <= total，某个模型分支就可能跨越整个
    区间，于是区间不再收缩、流永远无法闭合。显式的均匀尾部（仍然完全
    确定且可被解码器复现）保证每个非空分支都严格更小，编码器总能在
    多出几个碱基内终止。
    """
    if width >= 4:
        return {b: 1 for b in BASES}, 4
    if width == 3:
        return {"A": 1, "C": 1, "G": 1, "T": 0}, 3
    return {"A": 1, "C": 1, "G": 0, "T": 0}, 2


def _softmax_list(values: Sequence[float]) -> List[float]:
    # 与 DNALMScorer 使用相同的字面量/表达式，使批量与单条编码逐比特一致。
    m = max(values)
    ex = [pow(2.718281828459045, v - m) for v in values]
    total = sum(ex)
    return [e / total for e in ex]


class BatchedStreamCodec:
    """以每一步一次批量前向的方式同步编码多个独立 source。

    每一步中所有活跃行共享相同的前缀长度，因此一次 batch size 等于活跃行数
    的 transformer 前向就能让加速器保持忙碌。算术区间仍然是精确的 Python
    整数，因此在相同模型、校准和约束下，这与 StreamCodec 逐比特一致。
    """

    def __init__(self, model, calibration=None, constraint: Optional[SoftConstraintConfig] = None,
                 total: int = TOTAL_FREQUENCY, source_bytes: int = 100,
                 temperature: float = 1.0, device: Optional[str] = None,
                 context_window: Optional[int] = None,
                 constraints: Optional[Sequence[SoftConstraintConfig]] = None,
                 prob_floor: float = 0.0, tail_fix: bool = False):
        self.model = model.eval()
        self.calibration = calibration
        self.constraint = constraint or SoftConstraintConfig()
        self.constraints = list(constraints) if constraints is not None else None
        self.total = int(total)
        self.source_bytes = int(source_bytes)
        self.temperature = float(temperature)
        self.prob_floor = float(prob_floor)
        self.tail_fix = bool(tail_fix)
        self.device = device or str(next(model.parameters()).device)
        self.context_window = int(context_window or getattr(model.config, "context_length", 2048))
        self.base_cols = [BASE_TO_ID[b] for b in BASES]

    def _table(self, prefix: str, logits4: Sequence[float],
               constraint: Optional[SoftConstraintConfig] = None) -> Dict[str, int]:
        vals = [float(logits4[i]) / self.temperature for i in range(4)]
        if self.calibration is not None:
            vals = self.calibration.adjust(vals, prefix)
        probs = dict(zip(BASES, _softmax_list(vals)))
        probs = adjust_probabilities(probs, prefix, constraint or self.constraint)
        if self.prob_floor > 0:
            k = len(probs)
            floor = self.prob_floor
            probs = {b: (1.0 - k * floor) * float(p) + floor for b, p in probs.items()}
            s = sum(probs.values())
            if s > 0:
                probs = {b: v / s for b, v in probs.items()}
        return quantize_frequencies(probs, self.total)

    @torch.no_grad()
    def encode(self, sources: Sequence[bytes]) -> List[str]:
        raws = [bytes(s) for s in sources]
        n = len(raws)
        if n == 0:
            return []
        for r in raws:
            if len(r) != self.source_bytes:
                raise Codec2Error("source length mismatch in batch")
        xs = [int.from_bytes(r, "big") for r in raws]
        lo = [0] * n
        hi = [1 << (8 * self.source_bytes)] * n
        prefixes = [""] * n
        active = list(range(n))
        cache = None
        steps = 0
        limit = 8 * self.source_bytes * 8 + 4096
        device = torch.device(self.device)
        while active and steps < limit:
            if steps > self.context_window:
                raise Codec2Error("batched codec requires sequence length <= context_window")
            m = len(active)
            if steps == 0:
                ids = torch.full((m, 1), BOS, dtype=torch.long, device=device)
                logits, _ = self.model(ids, cache=None, use_cache=True)
                cache = None
            else:
                toks = [[BASE_TO_ID[prefixes[i][-1]]] for i in active]
                ids = torch.tensor(toks, dtype=torch.long, device=device)
                logits, cache = self.model(ids, cache=cache, use_cache=True)
            rows = logits[:, -1, :].float().cpu().tolist()
            still = []
            for r, i in enumerate(active):
                width = hi[i] - lo[i]
                if width <= 1:
                    continue
                logits4 = [rows[r][self.base_cols[k]] for k in range(4)]
                cons = self.constraints[i] if self.constraints else None
                if self.tail_fix and width <= self.total:
                    table, local_total = tail_frequencies(width)
                else:
                    table = self._table(prefixes[i], logits4, cons)
                    local_total = self.total
                cursor = 0
                found = None
                for b in BASES:
                    nxt = cursor + table[b]
                    if table[b]:
                        clo = lo[i] + (width * cursor) // local_total
                        chi = lo[i] + (width * nxt) // local_total
                        if clo <= xs[i] < chi:
                            found = (b, clo, chi)
                            break
                    cursor = nxt
                if found is None:
                    raise Codec2Error("source outside arithmetic partition")
                b, nlo, nhi = found
                prefixes[i] = prefixes[i] + b
                lo[i], hi[i] = nlo, nhi
                if hi[i] - lo[i] > 1:
                    still.append(i)
            if cache is not None and len(still) != len(active):
                position = {row: pos for pos, row in enumerate(active)}
                keep = [position[i] for i in still]
                idx = torch.tensor(keep, dtype=torch.long, device=cache[0][0].device)
                cache = [(k.index_select(0, idx), v.index_select(0, idx)) for (k, v) in cache]
            active = still
            steps += 1
        if active:
            raise Codec2Error("non-terminating batched arithmetic stream")
        return prefixes


    @torch.no_grad()
    def decode(self, dnas: Sequence[str]) -> List[bytes]:
        texts = ["".join(ch for ch in d.upper()) for d in dnas]
        n = len(texts)
        if n == 0:
            return []
        for t in texts:
            if any(ch not in BASES for ch in t):
                raise Codec2Error("DNA contains illegal base")
        lo = [0] * n
        hi = [1 << (8 * self.source_bytes)] * n
        prefixes = [""] * n
        consumed = [0] * n
        active = list(range(n))
        cache = None
        steps = 0
        limit = 8 * self.source_bytes * 8 + 4096
        device = torch.device(self.device)
        while active and steps < limit:
            if steps > self.context_window:
                raise Codec2Error("batched codec requires sequence length <= context_window")
            m = len(active)
            if steps == 0:
                ids = torch.full((m, 1), BOS, dtype=torch.long, device=device)
                logits, _ = self.model(ids, cache=None, use_cache=True)
                cache = None
            else:
                toks = [[BASE_TO_ID[prefixes[i][-1]]] for i in active]
                ids = torch.tensor(toks, dtype=torch.long, device=device)
                logits, cache = self.model(ids, cache=cache, use_cache=True)
            rows = logits[:, -1, :].float().cpu().tolist()
            still = []
            for r, i in enumerate(active):
                if consumed[i] >= len(texts[i]):
                    continue
                if hi[i] - lo[i] <= 1:
                    raise Codec2Error("trailing DNA after arithmetic termination")
                b = texts[i][consumed[i]]
                logits4 = [rows[r][self.base_cols[k]] for k in range(4)]
                cons = self.constraints[i] if self.constraints else None
                width = hi[i] - lo[i]
                if self.tail_fix and width <= self.total:
                    table, local_total = tail_frequencies(width)
                else:
                    table = self._table(prefixes[i], logits4, cons)
                    local_total = self.total
                if table[b] <= 0:
                    raise Codec2Error("DNA symbol has zero frequency under model")
                idx = BASES.index(b)
                cursor = 0
                for c in BASES[:idx]:
                    cursor += table[c]
                nxt = cursor + table[b]
                base_lo = lo[i]
                lo[i] = base_lo + (width * cursor) // local_total
                hi[i] = base_lo + (width * nxt) // local_total
                prefixes[i] = prefixes[i] + b
                consumed[i] += 1
                if consumed[i] < len(texts[i]):
                    still.append(i)
                elif hi[i] - lo[i] != 1:
                    raise Codec2Error("truncated/nonterminating arithmetic stream")
            if cache is not None and len(still) != len(active):
                position = {row: pos for pos, row in enumerate(active)}
                keep = [position[i] for i in still]
                idx = torch.tensor(keep, dtype=torch.long, device=cache[0][0].device)
                cache = [(k.index_select(0, idx), v.index_select(0, idx)) for (k, v) in cache]
            active = still
            steps += 1
        if active:
            raise Codec2Error("non-terminating batched arithmetic stream")
        return [lo[i].to_bytes(self.source_bytes, "big") for i in range(n)]


    @torch.no_grad()
    def decode_padded(self, dnas: Sequence[str]):
        """类似 decode()，但容忍算术闭合后的规范 pad。

        返回每个输入对应一项的列表：区间在 DNA 内闭合时为 source 字节，
        从未闭合时为 None。
        """
        texts = ["".join(ch for ch in d.upper()) for d in dnas]
        n = len(texts)
        if n == 0:
            return []
        for t in texts:
            if any(ch not in BASES for ch in t):
                raise Codec2Error("DNA contains illegal base")
        lo = [0] * n
        hi = [1 << (8 * self.source_bytes)] * n
        prefixes = [""] * n
        consumed = [0] * n
        active = list(range(n))
        cache = None
        steps = 0
        limit = 8 * self.source_bytes * 8 + 4096
        device = torch.device(self.device)
        while active and steps < limit:
            if steps > self.context_window:
                raise Codec2Error("batched codec requires sequence length <= context_window")
            m = len(active)
            if steps == 0:
                ids = torch.full((m, 1), BOS, dtype=torch.long, device=device)
                logits, _ = self.model(ids, cache=None, use_cache=True)
                cache = None
            else:
                toks = [[BASE_TO_ID[prefixes[i][-1]]] for i in active]
                ids = torch.tensor(toks, dtype=torch.long, device=device)
                logits, cache = self.model(ids, cache=cache, use_cache=True)
            rows = logits[:, -1, :].float().cpu().tolist()
            still = []
            for r, i in enumerate(active):
                if hi[i] - lo[i] <= 1:
                    continue
                if consumed[i] >= len(texts[i]):
                    continue
                b = texts[i][consumed[i]]
                logits4 = [rows[r][self.base_cols[k]] for k in range(4)]
                cons = self.constraints[i] if self.constraints else None
                width = hi[i] - lo[i]
                if self.tail_fix and width <= self.total:
                    table, local_total = tail_frequencies(width)
                else:
                    table = self._table(prefixes[i], logits4, cons)
                    local_total = self.total
                if table[b] <= 0:
                    consumed[i] = len(texts[i])
                    continue
                idx = BASES.index(b)
                cursor = 0
                for c in BASES[:idx]:
                    cursor += table[c]
                nxt = cursor + table[b]
                base_lo = lo[i]
                lo[i] = base_lo + (width * cursor) // local_total
                hi[i] = base_lo + (width * nxt) // local_total
                prefixes[i] = prefixes[i] + b
                consumed[i] += 1
                if hi[i] - lo[i] > 1 and consumed[i] < len(texts[i]):
                    still.append(i)
            if cache is not None and len(still) != len(active):
                position = {row: pos for pos, row in enumerate(active)}
                keep = [position[i] for i in still]
                idx = torch.tensor(keep, dtype=torch.long, device=cache[0][0].device)
                cache = [(k.index_select(0, idx), v.index_select(0, idx)) for (k, v) in cache]
            active = still
            steps += 1
        out = []
        for i in range(n):
            out.append(lo[i].to_bytes(self.source_bytes, "big") if hi[i] - lo[i] == 1 else None)
        return out

__all__ = ["P2_MAGIC", "P2_VERSION", "P2_HEADER", "P2_HEADER_SIZE", "P2_FLAGS_NONE",
           "Codec2Error", "pack_stream_source", "parse_stream_source", "source_size",
           "StreamCodec", "BatchedStreamCodec", "MVP2Codec", "encode_frame", "decode_frame"]
