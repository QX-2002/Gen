"""MVP4 P4 协议：统一的块流，ECC 位于模型编码流内部。

P3 保留了固定的块边界，使单次替换能被限制住，但它把针对 DNA 字节的
Reed-Solomon 校验作为*原始的、未经模型编码的*碱基追加在末尾。这些碱基
来自 2-bit 均匀映射而非 DNA 语言模型，因此它们本身就是检测器特征
（MVP3_REPORT.md 第 7 节）。

P4 保留固定边界和逐块 salt，但把 ECC 移入模型编码流内部::

    block = data region (range-coded source) + parity region (RS over DNA bytes)

校验区携带针对数据区 DNA 字节的缩短 Reed-Solomon 校验（4 bases -> 1 byte）。
当 parity_modeled 为 true 时，校验字节本身也在同一已校准模型下做 range
coding，因此每个输出的碱基——salt、header、payload、CRC、inner ECC 和
outer ECC——都经过相同的条件分布。parity_modeled=False 则复现 MVP3 的
原始追加方式，用于受控的 A/B 对比。

可移植的主协议固定 total=256；在默认的 65536 下，单个 CPU/GPU logit 舍入
差异就会翻转一次算术决策，使块的其余部分失去同步（MVP3_REPORT.md
第 3.3 节）。保留 65536 仅作为不可移植的速度/码率参考。
"""
from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .baselines import BASES
from .ecc import rs_short_decode, rs_short_encode
from .protocol3 import (
    ERR_CRC, ERR_ECC, ERR_ILLEGAL, ERR_INNER_ECC, ERR_PARAMS, ERR_RANGE,
    ERR_TRUNCATED, ERR_VERSION, BlockDecodeError, Codec3Error, PAD_BASE,
    P3_PREAMBLE_ID,
)
from .protocol2 import tail_frequencies
from .quantization import quantize_frequencies
from .softconstraint import SoftConstraintConfig, adjust_probabilities

P4_MAGIC = b"P4"
P4_VERSION = 4
P4_CODEC_ID = 4
P4_DEFAULT_TOTAL = 256
P4_FLAGS_NONE = 0
P4_FLAG_PARITY_MODELED = 1

# 神经网络 LM 可能（在数值上）给某个碱基分配概率 1.0，这会使
# 算术区间停止收缩、编码器永不终止，
# 并会量化为单个占满全频率的符号。编码器和
# 解码器都在量化*之前*混入这个极小的均匀下限，使每个符号
# 都保持非零频率、区间总能收缩。该值
# 远低于 1/256 的量化步长，因此只会打破精确退化。
P4_PROB_FLOOR = 1e-9

# magic(2) version(1) codec(1) flags(2) block_count(2) payload_bytes(4) nonce(4)
# block_payload(2) dna_block_len(2) ecc_inner(1) ecc_outer(1) salt(1)
# parity_modeled(1) parity_dna_len(2)
P4_GLOBAL = struct.Struct(">2sBBHHIIHHBBBBH")
P4_GLOBAL_SIZE = P4_GLOBAL.size  # 26

P4_BLOCK_HEADER = struct.Struct(">HH")
P4_BLOCK_HEADER_SIZE = P4_BLOCK_HEADER.size  # 4

BASE_INDEX = {b: i for i, b in enumerate(BASES)}

__all__ = [
    "P4_MAGIC", "P4_VERSION", "P4_CODEC_ID", "P4_DEFAULT_TOTAL",
    "P4_FLAGS_NONE", "P4_FLAG_PARITY_MODELED", "P4_GLOBAL", "P4_GLOBAL_SIZE",
    "P4_BLOCK_HEADER", "P4_BLOCK_HEADER_SIZE", "Codec4Error", "BlockDecodeError",
    "P4Params", "P4DecodeResult", "BlockCodec4", "bases_to_bytes", "bytes_to_bases",
]


class Codec4Error(ValueError):
    """格式错误的 P4 配置、source 或流。"""


def bases_to_bytes(dna: str) -> bytes:
    if len(dna) % 4:
        raise Codec4Error("DNA length must be a multiple of 4")
    out = bytearray()
    for i in range(0, len(dna), 4):
        v = 0
        for c in dna[i:i + 4]:
            if c not in BASE_INDEX:
                raise BlockDecodeError(ERR_ILLEGAL, repr(c))
            v = (v << 2) | BASE_INDEX[c]
        out.append(v)
    return bytes(out)


def _apply_floor(probs: Dict[str, float], floor: float) -> Dict[str, float]:
    """向概率字典混入极小的均匀下限（floor<=0 时不做任何事）。"""
    if floor <= 0.0:
        return probs
    k = len(probs)
    out = {b: (1.0 - k * floor) * float(p) + floor for b, p in probs.items()}
    s = sum(out.values())
    if s > 0:
        out = {b: v / s for b, v in out.items()}
    return out


def bytes_to_bases(data: bytes) -> str:
    chars: List[str] = []
    for byte in data:
        chars.append(BASES[(byte >> 6) & 3])
        chars.append(BASES[(byte >> 4) & 3])
        chars.append(BASES[(byte >> 2) & 3])
        chars.append(BASES[byte & 3])
    return "".join(chars)


@dataclass
class P4Params:
    """编码器和解码器都已知的带版本号 P4 布局参数。"""

    block_payload_bytes: int
    dna_block_len: int               # 数据区 DNA 长度，为 4 的倍数
    ecc_outer: int = 0               # 覆盖数据区 DNA 字节的 RS 校验字节
    ecc_inner: int = 0               # 针对 source 字节的缩短 RS 校验
    salt_bytes: int = 0              # 逐块随机 salt，置于 source 最前
    parity_modeled: bool = True      # 对校验区进行模型编码
    parity_dna_len: int = 0          # 校验区的固定长度（以碱基计）
    total: int = P4_DEFAULT_TOTAL    # 可移植的主协议
    version: int = P4_VERSION
    codec_id: int = P4_CODEC_ID

    def __post_init__(self) -> None:
        if self.block_payload_bytes < P4_GLOBAL_SIZE:
            raise Codec4Error("block_payload_bytes must hold at least the P4 preamble")
        if self.dna_block_len <= 0 or self.dna_block_len % 4:
            raise Codec4Error("dna_block_len must be a positive multiple of 4")
        if self.ecc_outer and self.dna_block_len // 4 + self.ecc_outer > 255:
            raise Codec4Error("dna_block_len/4 + ecc_outer must fit one shortened RS block")
        if not 0 <= self.salt_bytes <= 16:
            raise Codec4Error("salt_bytes must be in 0..16")
        if self.ecc_inner and (self.salt_bytes + self.block_payload_bytes
                               + P4_BLOCK_HEADER_SIZE + 4 + self.ecc_inner > 255):
            raise Codec4Error("inner block source too long for a shortened RS block")
        if self.ecc_outer == 0:
            if self.parity_dna_len:
                raise Codec4Error("parity_dna_len must be 0 when ecc_outer=0")
            self.parity_modeled = False
        else:
            if self.parity_modeled:
                if self.parity_dna_len <= 0:
                    raise Codec4Error("parity_dna_len must be > 0 when parity_modeled")
            else:
                if self.parity_dna_len == 0:
                    self.parity_dna_len = 4 * self.ecc_outer
                elif self.parity_dna_len != 4 * self.ecc_outer:
                    raise Codec4Error("raw parity region must be 4*ecc_outer bases")

    @property
    def source_bytes(self) -> int:
        return (self.salt_bytes + self.block_payload_bytes + P4_BLOCK_HEADER_SIZE
                + 4 + self.ecc_inner)

    @property
    def block_dna_len(self) -> int:
        return self.dna_block_len + self.parity_dna_len

    def to_dict(self) -> dict:
        return {
            "version": self.version, "codec_id": self.codec_id,
            "block_payload_bytes": self.block_payload_bytes,
            "dna_block_len": self.dna_block_len,
            "ecc_inner": self.ecc_inner, "ecc_outer": self.ecc_outer,
            "salt_bytes": self.salt_bytes,
            "parity_modeled": bool(self.parity_modeled),
            "parity_dna_len": self.parity_dna_len,
            "total": self.total,
        }

    @classmethod
    def from_dict(cls, blob: dict) -> "P4Params":
        return cls(
            block_payload_bytes=int(blob["block_payload_bytes"]),
            dna_block_len=int(blob["dna_block_len"]),
            ecc_outer=int(blob.get("ecc_outer", 0)),
            ecc_inner=int(blob.get("ecc_inner", 0)),
            salt_bytes=int(blob.get("salt_bytes", 0)),
            parity_modeled=bool(blob.get("parity_modeled", True)),
            parity_dna_len=int(blob.get("parity_dna_len", 0)),
            total=int(blob.get("total", P4_DEFAULT_TOTAL)),
            version=int(blob.get("version", P4_VERSION)),
            codec_id=int(blob.get("codec_id", P4_CODEC_ID)),
        )


@dataclass
class P4DecodeResult:
    """解码一条 P4 DNA 字符串的结果。"""

    payload: bytes = b""
    payload_bytes: int = 0
    nonce: int = 0
    flags: int = 0
    n_blocks: int = 0
    block_status: List[str] = field(default_factory=list)
    block_ids: List[int] = field(default_factory=list)
    block_payloads: Dict[int, bytes] = field(default_factory=dict)
    preamble_ok: bool = False
    params_ok: bool = False
    truncated: bool = False

    @property
    def recovered_blocks(self) -> int:
        return sum(1 for s in self.block_status if s == "ok")

    @property
    def block_recovery_rate(self) -> float:
        return self.recovered_blocks / max(1, self.n_blocks)

    def failure_counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for s in self.block_status:
            if s != "ok":
                out[s] = out.get(s, 0) + 1
        return out


class BlockCodec4:
    """单序列 P4 codec（可移植的参考实现路径）。"""

    def __init__(self, model, params: P4Params,
                 constraint: Optional[SoftConstraintConfig] = None,
                 primer: str = "", context_window: Optional[int] = None,
                 device: Optional[str] = None, prob_floor: float = P4_PROB_FLOOR):
        if any(ch not in BASES for ch in primer):
            raise Codec4Error("primer must contain only A/C/G/T")
        self.model = model
        self.params = params
        self.constraint = constraint or SoftConstraintConfig()
        self.primer = primer
        self.prob_floor = float(prob_floor)
        self.context_window = int(context_window or getattr(
            getattr(model, "config", None), "context_length", 2048))
        self.device = device

    # ---- 概率表 -------------------------------------------------
    def _table(self, context: str) -> Dict[str, int]:
        try:
            probs = self.model.probabilities(context)
        except AttributeError:
            probs = self.model(context)
        if not isinstance(probs, dict):
            probs = dict(zip(BASES, probs))
        probs = adjust_probabilities(probs, context, self.constraint)
        probs = _apply_floor(probs, self.prob_floor)
        return quantize_frequencies(probs, self.params.total)

    # ---- 通用定长算术编码器 -----------------------------
    def _encode_fixed(self, raw: bytes, out_len: int, what: str = "block") -> str:
        bits = 8 * len(raw)
        x = int.from_bytes(raw, "big")
        lo, hi = 0, 1 << bits
        prefix = self.primer
        out: List[str] = []
        limit = bits * 8 + 4096
        while hi - lo > 1:
            if len(out) >= out_len:
                raise Codec4Error("%s source does not fit in %d bases" % (what, out_len))
            width = hi - lo
            if width <= self.params.total:
                table, local_total = tail_frequencies(width)
            else:
                table = self._table(prefix)
                local_total = self.params.total
            cursor = 0
            found = None
            for b in BASES:
                nxt = cursor + table[b]
                if table[b]:
                    clo = lo + (width * cursor) // local_total
                    chi = lo + (width * nxt) // local_total
                    if clo <= x < chi:
                        if found is not None:
                            raise Codec4Error("ambiguous arithmetic partition")
                        found = (b, clo, chi)
                cursor = nxt
            if found is None:
                raise Codec4Error("source outside arithmetic partition")
            b, lo, hi = found
            out.append(b)
            prefix += b
            if len(out) > limit:
                raise Codec4Error("non-terminating arithmetic stream")
        return "".join(out) + (PAD_BASE * (out_len - len(out)))

    def _decode_fixed(self, dna: str, nbytes: int) -> bytes:
        text = dna.upper()
        lo, hi = 0, 1 << (8 * nbytes)
        prefix = self.primer
        for b in text:
            if hi - lo <= 1:
                break
            if b not in BASE_INDEX:
                raise BlockDecodeError(ERR_ILLEGAL, repr(b))
            width = hi - lo
            if width <= self.params.total:
                table, local_total = tail_frequencies(width)
            else:
                table = self._table(prefix)
                local_total = self.params.total
            if table[b] <= 0:
                raise BlockDecodeError(ERR_RANGE, "zero-frequency base")
            idx = BASE_INDEX[b]
            cursor = 0
            for c in BASES[:idx]:
                cursor += table[c]
            nxt = cursor + table[b]
            base_lo = lo
            lo = base_lo + (width * cursor) // local_total
            hi = base_lo + (width * nxt) // local_total
            prefix += b
        if hi - lo != 1:
            raise BlockDecodeError(ERR_RANGE, "interval did not close within block")
        return lo.to_bytes(nbytes, "big")

    def _decode_optional(self, dna: str, nbytes: int) -> Optional[bytes]:
        try:
            return self._decode_fixed(dna, nbytes)
        except BlockDecodeError:
            return None

    # ---- 数据区 -------------------------------------------------------
    def encode_source(self, source: bytes) -> str:
        raw = bytes(source)
        if len(raw) != self.params.source_bytes:
            raise Codec4Error("block source length %d != %d"
                              % (len(raw), self.params.source_bytes))
        return self._encode_fixed(raw, self.params.dna_block_len, "data")

    def decode_source(self, dna_block: str) -> bytes:
        return self._decode_fixed(dna_block, self.params.source_bytes)

    # ---- 校验区（ECC 位于模型编码流内） -----------------
    def encode_parity(self, parity_bytes: bytes) -> str:
        if self.params.parity_modeled:
            return self._encode_fixed(parity_bytes, self.params.parity_dna_len, "parity")
        return bytes_to_bases(parity_bytes)

    def decode_parity(self, parity_dna: str) -> Optional[bytes]:
        if self.params.parity_modeled:
            return self._decode_optional(parity_dna, self.params.ecc_outer)
        try:
            out = bases_to_bytes(parity_dna)
        except BlockDecodeError:
            return None
        if len(out) != self.params.ecc_outer:
            return None
        return out

    # ---- 块组帧 -----------------------------------------------------
    def block_salt(self, nonce: int, block_id: int) -> bytes:
        if self.params.salt_bytes == 0:
            return b""
        h = hashlib.sha256(b"P4salt" + struct.pack(">II", int(nonce) & 0xFFFFFFFF,
                                                   int(block_id) & 0xFFFFFFFF)).digest()
        return h[: self.params.salt_bytes]

    def block_body(self, block_id: int, payload: bytes, salt: bytes = b"") -> bytes:
        P = self.params.block_payload_bytes
        if not 0 <= block_id <= 0xFFFE:
            raise Codec4Error("block_id out of range")
        if len(payload) > P:
            raise Codec4Error("block payload exceeds block_payload_bytes")
        if len(salt) != self.params.salt_bytes:
            raise Codec4Error("block salt length mismatch")
        field = bytes(payload) + bytes([0]) * (P - len(payload))
        header = P4_BLOCK_HEADER.pack(block_id, len(payload))
        crc = zlib.crc32(bytes(salt) + header + field) & 0xFFFFFFFF
        body = bytes(salt) + header + field + struct.pack(">I", crc)
        if self.params.ecc_inner:
            body = rs_short_encode(body, self.params.ecc_inner)
        return body

    def parse_block_body(self, body: bytes) -> Tuple[int, bytes, bytes]:
        data = bytes(body)
        if self.params.ecc_inner:
            ok, data = rs_short_decode(data, self.params.ecc_inner)
            if not ok:
                raise BlockDecodeError(ERR_INNER_ECC, "inner RS uncorrectable")
        Sb = self.params.salt_bytes
        P = self.params.block_payload_bytes
        need = Sb + P4_BLOCK_HEADER_SIZE + P + 4
        if len(data) != need:
            raise BlockDecodeError(ERR_PARAMS, "block source size mismatch")
        salt = bytes(data[:Sb])
        off = Sb
        block_id, payload_len = P4_BLOCK_HEADER.unpack(data[off:off + P4_BLOCK_HEADER_SIZE])
        field = data[off + P4_BLOCK_HEADER_SIZE:off + P4_BLOCK_HEADER_SIZE + P]
        crc_stored = struct.unpack(">I", data[-4:])[0]
        if zlib.crc32(data[:off + P4_BLOCK_HEADER_SIZE + P]) & 0xFFFFFFFF != crc_stored:
            raise BlockDecodeError(ERR_CRC, "block CRC mismatch")
        if payload_len > P:
            raise BlockDecodeError(ERR_PARAMS, "payload length exceeds capacity")
        return int(block_id), bytes(field[:payload_len]), salt

    # ---- 整块 -------------------------------------------------------
    def encode_block(self, block_id: int, payload: bytes, salt: bytes = b"") -> str:
        source = self.block_body(block_id, payload, salt)
        data_dna = self.encode_source(source)
        if self.params.ecc_outer == 0:
            return data_dna
        data_bytes = bases_to_bytes(data_dna)
        parity = rs_short_encode(data_bytes, self.params.ecc_outer)[len(data_bytes):]
        return data_dna + self.encode_parity(parity)

    def decode_block(self, dna: str) -> Tuple[int, bytes, bytes]:
        """返回 (block_id, payload, salt)。会抛出 BlockDecodeError。"""
        text = dna.upper()
        if len(text) != self.params.block_dna_len:
            raise BlockDecodeError(ERR_PARAMS, "block DNA length mismatch")
        data_dna = text[:self.params.dna_block_len]
        if self.params.ecc_outer:
            parity_dna = text[self.params.dna_block_len:]
            pbytes = self.decode_parity(parity_dna)
            if pbytes is None:
                raise BlockDecodeError(ERR_ECC, "parity region not decodable")
            try:
                codeword = bases_to_bytes(data_dna) + pbytes
            except BlockDecodeError as exc:
                raise BlockDecodeError(ERR_ECC, "illegal data base in ECC region") from exc
            ok, corrected = rs_short_decode(codeword, self.params.ecc_outer)
            if not ok:
                raise BlockDecodeError(ERR_ECC, "outer RS uncorrectable")
            data_dna = bytes_to_bases(corrected)
        source = self.decode_source(data_dna)
        return self.parse_block_body(source)

    # ---- 整个 payload -----------------------------------------------------
    def preamble_bytes(self, payload_len: int, block_count: int, nonce: int,
                       flags: int = 0) -> bytes:
        return P4_GLOBAL.pack(
            P4_MAGIC, self.params.version, self.params.codec_id,
            int(flags) & 0xFFFF, int(block_count), int(payload_len),
            int(nonce) & 0xFFFFFFFF, self.params.block_payload_bytes,
            self.params.dna_block_len, self.params.ecc_inner, self.params.ecc_outer,
            self.params.salt_bytes, 1 if self.params.parity_modeled else 0,
            self.params.parity_dna_len)

    def build_sources(self, payload: bytes, *, nonce: int = 0, flags: int = 0):
        raw = bytes(payload)
        P = self.params.block_payload_bytes
        chunks = [raw[i:i + P] for i in range(0, len(raw), P)] or [b""]
        sources = [self.block_body(P3_PREAMBLE_ID,
                                   self.preamble_bytes(len(raw), len(chunks), nonce, flags),
                                   self.block_salt(nonce, P3_PREAMBLE_ID))]
        for i, chunk in enumerate(chunks):
            sources.append(self.block_body(i, chunk, self.block_salt(nonce, i)))
        return sources, len(chunks)

    def encode_payload(self, payload: bytes, *, nonce: int = 0, flags: int = 0) -> str:
        raw = bytes(payload)
        P = self.params.block_payload_bytes
        chunks = [raw[i:i + P] for i in range(0, len(raw), P)] or [b""]
        count = len(chunks)
        preamble = self.preamble_bytes(len(raw), count, nonce, flags)
        if len(preamble) != P4_GLOBAL_SIZE:
            raise Codec4Error("preamble size mismatch")
        dna = [self.encode_block(P3_PREAMBLE_ID, preamble,
                                 salt=self.block_salt(nonce, P3_PREAMBLE_ID))]
        for i, chunk in enumerate(chunks):
            dna.append(self.encode_block(i, chunk, salt=self.block_salt(nonce, i)))
        return "".join(dna)

    def _match_params(self, P: int, L: int, ei: int, eo: int, sb: int,
                      pm: int, pl: int) -> bool:
        return (P, L, ei, eo, sb, bool(pm), pl) == (
            self.params.block_payload_bytes, self.params.dna_block_len,
            self.params.ecc_inner, self.params.ecc_outer, self.params.salt_bytes,
            bool(self.params.parity_modeled), self.params.parity_dna_len)

    def decode_payload(self, dna: str) -> P4DecodeResult:
        text = "".join(ch for ch in dna.upper())
        B = self.params.block_dna_len
        res = P4DecodeResult()
        if len(text) % B:
            res.truncated = True
        n = len(text) // B
        res.n_blocks = n
        data_blocks: Dict[int, bytes] = {}
        preamble_payload: Optional[bytes] = None
        for i in range(n):
            chunk = text[i * B:(i + 1) * B]
            try:
                block_id, payload, _salt = self.decode_block(chunk)
            except BlockDecodeError as exc:
                res.block_status.append(exc.kind)
                res.block_ids.append(-1)
                continue
            res.block_status.append("ok")
            res.block_ids.append(block_id)
            res.block_payloads[int(block_id)] = payload
            if block_id == P3_PREAMBLE_ID:
                preamble_payload = payload
            else:
                data_blocks[block_id] = payload
        n_expected = self._finish(res, data_blocks, preamble_payload)
        out = bytearray()
        for i in range(n_expected):
            out.extend(data_blocks.get(i, b""))
        res.payload = bytes(out[:res.payload_bytes]) if res.payload_bytes else bytes(out)
        res.n_blocks = n
        return res

    def _finish(self, res: P4DecodeResult, data_blocks: Dict[int, bytes],
                preamble_payload: Optional[bytes]) -> int:
        n_expected = 0
        if preamble_payload is not None and len(preamble_payload) >= P4_GLOBAL_SIZE:
            try:
                (magic, version, codec_id, _flags, count, total, nonce, P, L, ei,
                 eo, sb, pm, pl) = P4_GLOBAL.unpack(preamble_payload[:P4_GLOBAL_SIZE])
                if magic != P4_MAGIC:
                    raise BlockDecodeError(ERR_VERSION, "bad magic")
                if version != self.params.version or codec_id != self.params.codec_id:
                    raise BlockDecodeError(ERR_VERSION, "version/codec mismatch")
                if not self._match_params(P, L, ei, eo, sb, pm, pl):
                    raise BlockDecodeError(ERR_PARAMS, "preamble params mismatch")
                res.preamble_ok = True
                res.params_ok = True
                res.nonce = int(nonce)
                res.flags = int(_flags)
                res.payload_bytes = int(total)
                n_expected = int(count)
            except Exception:  # noqa: BLE001 - 记录并回退
                res.preamble_ok = False
                n_expected = (max(data_blocks) + 1) if data_blocks else 0
                res.payload_bytes = sum(len(v) for v in data_blocks.values())
        else:
            n_expected = (max(data_blocks) + 1) if data_blocks else 0
            res.payload_bytes = sum(len(v) for v in data_blocks.values())
        return n_expected
