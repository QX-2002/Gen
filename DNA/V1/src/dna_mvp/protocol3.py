"""MVP3 P3 协议：可独立解码、边界固定的 DNA 块。

MVP2 把整个包作为一个算术区间进行 range coding，因此单次替换就会让整条
流失去同步，针对 source 的 Reed-Solomon 校验也无济于事。P3 把 source 拆成
固定大小的块，这些块被*独立*地进行 range coding，并按固定的 DNA 偏移排布：

    P3 global preamble block (magic/version/counts/nonce/params)
    data block 0 | data block 1 | ...            (each block_dna_len bases)

每个块携带 block_id + payload_len + payload + CRC32，可选地在这些字节上
加内层缩短 Reed-Solomon 码，然后再可选地在 DNA 字节上加外层 Reed-Solomon
码（4 bases -> 1 byte）。由于每个块占固定数量的 DNA 碱基，损坏的块会被
限制在局部：下一个块仍从已知偏移开始。

内层算术编码与 MVP2 使用相同的定点整数 range coder，但被限制在 dna_block_len
个碱基内，并在算术闭合后追加规范的 'A' pad。解码器在闭合处停止并忽略 pad。
"""
from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .baselines import BASES
from .dna_lm import BASE_TO_ID, BOS
from .ecc import rs_short_decode, rs_short_encode
from .quantization import TOTAL_FREQUENCY, quantize_frequencies
from .softconstraint import SoftConstraintConfig, adjust_probabilities

P3_MAGIC = b"P3"
P3_VERSION = 3
P3_CODEC_ID = 3
P3_PREAMBLE_ID = 0xFFFE
P3_FLAGS_NONE = 0

# magic(2) version(1) codec(1) flags(2) block_count(2) payload_bytes(4)
# nonce(4) block_payload(2) dna_block_len(2) ecc_inner(1) ecc_outer(1) salt(1) reserved(2)
P3_GLOBAL = struct.Struct(">2sBBHHIIHHBBBH")
P3_GLOBAL_SIZE = P3_GLOBAL.size  # 25

P3_BLOCK_HEADER = struct.Struct(">HH")
P3_BLOCK_HEADER_SIZE = P3_BLOCK_HEADER.size  # 4

BASE_INDEX = {b: i for i, b in enumerate(BASES)}
PAD_BASE = "A"

ERR_ILLEGAL = "illegal_base"
ERR_RANGE = "range_decode"
ERR_ECC = "ecc"
ERR_INNER_ECC = "inner_ecc"
ERR_CRC = "crc"
ERR_BLOCK_ID = "block_id"
ERR_VERSION = "version"
ERR_TRUNCATED = "truncated"
ERR_PARAMS = "params"


class Codec3Error(ValueError):
    """格式错误的 P3 配置、source 或流。"""


class BlockDecodeError(Codec3Error):
    """单个块解码失败；其他块仍可能成功解码。"""

    def __init__(self, kind: str, message: str = ""):
        super().__init__(kind + (": " + message if message else ""))
        self.kind = kind


@dataclass
class P3Params:
    """编码器和解码器都已知的带版本号 P3 布局参数。"""

    block_payload_bytes: int
    dna_block_len: int          # 内层算术编码的 DNA 长度，为 4 的倍数
    ecc_inner: int = 0          # source 内部的缩短 RS 校验字节
    ecc_outer: int = 0          # 覆盖 DNA 字节的 RS 校验字节
    salt_bytes: int = 0         # 逐块随机 salt，置于 source 最前
    total: int = TOTAL_FREQUENCY
    version: int = P3_VERSION
    codec_id: int = P3_CODEC_ID

    def __post_init__(self) -> None:
        if self.block_payload_bytes < P3_GLOBAL_SIZE:
            raise Codec3Error("block_payload_bytes must hold at least the P3 preamble")
        if self.dna_block_len <= 0 or self.dna_block_len % 4:
            raise Codec3Error("dna_block_len must be a positive multiple of 4")
        if self.ecc_outer and self.dna_block_len // 4 + self.ecc_outer > 255:
            raise Codec3Error("dna_block_len/4 + ecc_outer must fit one shortened RS block")
        if not 0 <= self.salt_bytes <= 16:
            raise Codec3Error("salt_bytes must be in 0..16")
        if self.ecc_inner and self.salt_bytes + self.block_payload_bytes + P3_BLOCK_HEADER_SIZE + 4 + self.ecc_inner > 255:
            raise Codec3Error("inner block source too long for a shortened RS block")

    @property
    def source_bytes(self) -> int:
        return (self.salt_bytes + self.block_payload_bytes + P3_BLOCK_HEADER_SIZE
                + 4 + self.ecc_inner)

    @property
    def block_dna_len(self) -> int:
        return self.dna_block_len + 4 * self.ecc_outer

    def to_dict(self) -> dict:
        return {
            "version": self.version, "codec_id": self.codec_id,
            "block_payload_bytes": self.block_payload_bytes,
            "dna_block_len": self.dna_block_len,
            "ecc_inner": self.ecc_inner, "ecc_outer": self.ecc_outer,
            "salt_bytes": self.salt_bytes, "total": self.total,
        }

    @classmethod
    def from_dict(cls, blob: dict) -> "P3Params":
        return cls(
            block_payload_bytes=int(blob["block_payload_bytes"]),
            dna_block_len=int(blob["dna_block_len"]),
            ecc_inner=int(blob.get("ecc_inner", 0)),
            ecc_outer=int(blob.get("ecc_outer", 0)),
            salt_bytes=int(blob.get("salt_bytes", 0)),
            total=int(blob.get("total", TOTAL_FREQUENCY)),
            version=int(blob.get("version", P3_VERSION)),
            codec_id=int(blob.get("codec_id", P3_CODEC_ID)),
        )


@dataclass
class P3DecodeResult:
    """解码一条 P3 DNA 字符串的结果。"""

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


class BlockCodec3:
    """单序列 P3 codec（可移植的参考实现路径）。"""

    def __init__(self, model, params: P3Params, constraint: Optional[SoftConstraintConfig] = None,
                 primer: str = "", context_window: Optional[int] = None,
                 device: Optional[str] = None):
        if any(ch not in BASES for ch in primer):
            raise Codec3Error("primer must contain only A/C/G/T")
        self.model = model
        self.params = params
        self.constraint = constraint or SoftConstraintConfig()
        self.primer = primer
        self.context_window = int(context_window or getattr(getattr(model, "config", None), "context_length", 2048))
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
        return quantize_frequencies(probs, self.params.total)

    # ---- 内层定长算术编码 --------------------------------
    def encode_source(self, source: bytes, pad: bool = True) -> str:
        raw = bytes(source)
        S = self.params.source_bytes
        L = self.params.dna_block_len
        if len(raw) != S:
            raise Codec3Error("block source length %d != %d" % (len(raw), S))
        bits = 8 * S
        x = int.from_bytes(raw, "big")
        lo, hi = 0, 1 << bits
        prefix = self.primer
        out: List[str] = []
        limit = bits * 8 + 4096
        while hi - lo > 1:
            if len(out) >= L:
                raise Codec3Error("block source does not fit in dna_block_len")
            table = self._table(prefix)
            width = hi - lo
            cursor = 0
            found = None
            for b in BASES:
                nxt = cursor + table[b]
                if table[b]:
                    clo = lo + (width * cursor) // self.params.total
                    chi = lo + (width * nxt) // self.params.total
                    if clo <= x < chi:
                        if found is not None:
                            raise Codec3Error("ambiguous arithmetic partition")
                        found = (b, clo, chi)
                cursor = nxt
            if found is None:
                raise Codec3Error("source outside arithmetic partition")
            b, lo, hi = found
            out.append(b)
            prefix += b
            if len(out) > limit:
                raise Codec3Error("non-terminating arithmetic stream")
        return "".join(out) + (PAD_BASE * (L - len(out)) if pad else "")

    def decode_source(self, dna_block: str) -> bytes:
        text = dna_block.upper()
        S = self.params.source_bytes
        lo, hi = 0, 1 << (8 * S)
        prefix = self.primer
        for b in text:
            if hi - lo <= 1:
                break
            if b not in BASE_INDEX:
                raise BlockDecodeError(ERR_ILLEGAL, repr(b))
            table = self._table(prefix)
            if table[b] <= 0:
                raise BlockDecodeError(ERR_RANGE, "zero-frequency base")
            idx = BASE_INDEX[b]
            cursor = 0
            for c in BASES[:idx]:
                cursor += table[c]
            nxt = cursor + table[b]
            width = hi - lo
            base_lo = lo
            lo = base_lo + (width * cursor) // self.params.total
            hi = base_lo + (width * nxt) // self.params.total
            prefix += b
        if hi - lo != 1:
            raise BlockDecodeError(ERR_RANGE, "interval did not close within block")
        return lo.to_bytes(S, "big")

    # ---- 外层 DNA 字节 ECC ------------------------------------------------
    @staticmethod
    def _bases_to_bytes(dna: str) -> bytes:
        if len(dna) % 4:
            raise Codec3Error("DNA length must be a multiple of 4")
        out = bytearray()
        for i in range(0, len(dna), 4):
            v = 0
            for c in dna[i:i + 4]:
                if c not in BASE_INDEX:
                    raise BlockDecodeError(ERR_ILLEGAL, repr(c))
                v = (v << 2) | BASE_INDEX[c]
            out.append(v)
        return bytes(out)

    @staticmethod
    def _bytes_to_bases(data: bytes) -> str:
        chars: List[str] = []
        for byte in data:
            chars.append(BASES[(byte >> 6) & 3])
            chars.append(BASES[(byte >> 4) & 3])
            chars.append(BASES[(byte >> 2) & 3])
            chars.append(BASES[byte & 3])
        return "".join(chars)

    def outer_encode(self, inner_dna: str) -> str:
        o = self.params.ecc_outer
        if o == 0:
            return inner_dna
        return self._bytes_to_bases(rs_short_encode(self._bases_to_bytes(inner_dna), o))

    def outer_decode(self, dna: str) -> str:
        o = self.params.ecc_outer
        if o == 0:
            return dna
        ok, msg = rs_short_decode(self._bases_to_bytes(dna), o)
        if not ok:
            raise BlockDecodeError(ERR_ECC, "outer RS uncorrectable")
        return self._bytes_to_bases(msg[: self.params.dna_block_len // 4])

    # ---- 块组帧 -----------------------------------------------------
    def block_salt(self, nonce: int, block_id: int) -> bytes:
        """确定性的逐块 salt，使各块起始不相同。"""
        if self.params.salt_bytes == 0:
            return b""
        h = hashlib.sha256(b"P3salt" + struct.pack(">II", int(nonce) & 0xFFFFFFFF,
                                                   int(block_id) & 0xFFFFFFFF)).digest()
        return h[: self.params.salt_bytes]

    def block_body(self, block_id: int, payload: bytes, salt: bytes = b"") -> bytes:
        """不经过模型的块 source 字节（salt + header + payload + CRC + inner ECC）。"""
        P = self.params.block_payload_bytes
        if not 0 <= block_id <= 0xFFFE:
            raise Codec3Error("block_id out of range")
        if len(payload) > P:
            raise Codec3Error("block payload exceeds block_payload_bytes")
        if len(salt) != self.params.salt_bytes:
            raise Codec3Error("block salt length mismatch")
        field = bytes(payload) + bytes([0]) * (P - len(payload))
        header = P3_BLOCK_HEADER.pack(block_id, len(payload))
        crc = zlib.crc32(bytes(salt) + header + field) & 0xFFFFFFFF
        body = bytes(salt) + header + field + struct.pack(">I", crc)
        if self.params.ecc_inner:
            body = rs_short_encode(body, self.params.ecc_inner)
        return body

    def parse_block_body(self, body: bytes) -> Tuple[int, bytes, bytes]:
        """不经过模型地解析块 source（inner ECC + CRC），返回 (id, payload, salt)。"""
        data = bytes(body)
        if self.params.ecc_inner:
            ok, data = rs_short_decode(data, self.params.ecc_inner)
            if not ok:
                raise BlockDecodeError(ERR_INNER_ECC, "inner RS uncorrectable")
        Sb = self.params.salt_bytes
        P = self.params.block_payload_bytes
        need = Sb + P3_BLOCK_HEADER_SIZE + P + 4
        if len(data) != need:
            raise BlockDecodeError(ERR_PARAMS, "block source size mismatch")
        salt = bytes(data[:Sb])
        off = Sb
        block_id, payload_len = P3_BLOCK_HEADER.unpack(data[off:off + P3_BLOCK_HEADER_SIZE])
        field = data[off + P3_BLOCK_HEADER_SIZE:off + P3_BLOCK_HEADER_SIZE + P]
        crc_stored = struct.unpack(">I", data[-4:])[0]
        if zlib.crc32(data[:off + P3_BLOCK_HEADER_SIZE + P]) & 0xFFFFFFFF != crc_stored:
            raise BlockDecodeError(ERR_CRC, "block CRC mismatch")
        if payload_len > P:
            raise BlockDecodeError(ERR_PARAMS, "payload length exceeds capacity")
        return int(block_id), bytes(field[:payload_len]), salt

    def preamble_bytes(self, payload_len: int, block_count: int, nonce: int, flags: int = 0) -> bytes:
        return P3_GLOBAL.pack(
            P3_MAGIC, self.params.version, self.params.codec_id, int(flags) & 0xFFFF,
            int(block_count), int(payload_len), int(nonce) & 0xFFFFFFFF,
            self.params.block_payload_bytes, self.params.dna_block_len,
            self.params.ecc_inner, self.params.ecc_outer, self.params.salt_bytes, 0)

    def build_sources(self, payload: bytes, *, nonce: int = 0, flags: int = 0):
        """为一个 payload 返回 (块 source 字节列表, block_count)。"""
        raw = bytes(payload)
        P = self.params.block_payload_bytes
        chunks = [raw[i:i + P] for i in range(0, len(raw), P)] or [b""]
        sources = [self.block_body(P3_PREAMBLE_ID,
                                   self.preamble_bytes(len(raw), len(chunks), nonce, flags),
                                   self.block_salt(nonce, P3_PREAMBLE_ID))]
        for i, chunk in enumerate(chunks):
            sources.append(self.block_body(i, chunk, self.block_salt(nonce, i)))
        return sources, len(chunks)

    def encode_block(self, block_id: int, payload: bytes, salt: bytes = b"") -> str:
        return self.outer_encode(self.encode_source(self.block_body(block_id, payload, salt)))

    def decode_block(self, dna: str) -> Tuple[int, bytes, bytes]:
        """返回 (block_id, payload, salt)。会抛出 BlockDecodeError。"""
        return self.parse_block_body(self.decode_source(self.outer_decode(dna)))

    def encode_payload(self, payload: bytes, *, nonce: int = 0, flags: int = 0) -> str:
        raw = bytes(payload)
        P = self.params.block_payload_bytes
        chunks = [raw[i:i + P] for i in range(0, len(raw), P)] or [b""]
        count = len(chunks)
        preamble = P3_GLOBAL.pack(
            P3_MAGIC, self.params.version, self.params.codec_id, int(flags) & 0xFFFF,
            count, len(raw), int(nonce) & 0xFFFFFFFF, P, self.params.dna_block_len,
            self.params.ecc_inner, self.params.ecc_outer, self.params.salt_bytes, 0)
        if len(preamble) != P3_GLOBAL_SIZE:
            raise Codec3Error("preamble size mismatch")
        dna = [self.encode_block(P3_PREAMBLE_ID, preamble,
                                salt=self.block_salt(nonce, P3_PREAMBLE_ID))]
        for i, chunk in enumerate(chunks):
            dna.append(self.encode_block(i, chunk, salt=self.block_salt(nonce, i)))
        return "".join(dna)

    def decode_payload(self, dna: str) -> P3DecodeResult:
        text = "".join(ch for ch in dna.upper())
        B = self.params.block_dna_len
        res = P3DecodeResult()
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
        if preamble_payload is not None and len(preamble_payload) >= P3_GLOBAL_SIZE:
            try:
                magic, version, codec_id, flags, count, total, nonce, P, L, ei, eo, sb, _ = \
                    P3_GLOBAL.unpack(preamble_payload[:P3_GLOBAL_SIZE])
                if magic != P3_MAGIC:
                    raise BlockDecodeError(ERR_VERSION, "bad magic")
                if version != self.params.version:
                    raise BlockDecodeError(ERR_VERSION, "version %d" % version)
                if codec_id != self.params.codec_id:
                    raise BlockDecodeError(ERR_VERSION, "codec id %d" % codec_id)
                if (P, L, ei, eo, sb) != (self.params.block_payload_bytes,
                                           self.params.dna_block_len,
                                           self.params.ecc_inner, self.params.ecc_outer,
                                           self.params.salt_bytes):
                    raise BlockDecodeError(ERR_PARAMS, "preamble params mismatch")
                res.preamble_ok = True
                res.params_ok = True
                res.nonce = int(nonce)
                res.flags = int(flags)
                res.payload_bytes = int(total)
                n_expected = int(count)
            except Exception as exc:  # noqa: BLE001 - 记录并回退
                res.block_status = [s if s != "ok" else "ok" for s in res.block_status]
                res.preamble_ok = False
                n_expected = (max(data_blocks) + 1) if data_blocks else 0
                res.payload_bytes = sum(len(v) for v in data_blocks.values())
        else:
            n_expected = (max(data_blocks) + 1) if data_blocks else 0
            res.payload_bytes = sum(len(v) for v in data_blocks.values())
        out = bytearray()
        for i in range(n_expected):
            out.extend(data_blocks.get(i, b""))
        res.payload = bytes(out[:res.payload_bytes]) if res.payload_bytes else bytes(out)
        res.n_blocks = n
        return res


__all__ = [
    "P3_MAGIC", "P3_VERSION", "P3_CODEC_ID", "P3_PREAMBLE_ID", "P3_GLOBAL",
    "P3_GLOBAL_SIZE", "P3_BLOCK_HEADER", "Codec3Error", "BlockDecodeError",
    "P3Params", "P3DecodeResult", "BlockCodec3",
]
