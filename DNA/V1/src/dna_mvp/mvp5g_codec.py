"""MVP5-G P5G codec：在冻结 DNA LM 上可独立解码的 block。

P5G 是生成分支自己的 block 协议。它复用了 P3/P4 的 *思路* ——
固定边界、独立 range 解码的 block，带逐 block salt
和可选的外层 Reed-Solomon 码 —— 但是独立实现，
拥有自己的 magic、codec id、preamble 和 artifact 命名空间，因此它不能
改变任何更早协议的行为。

    block = data region (model-coded source) + parity region (optional RS)

默认的鲁棒性基线是 *raw* 外层 parity（每 parity 字节 4 个碱基，
与 P3 布局完全一致）。可为受控的 A/B 比较启用 model-coded parity；
绝不应假设它更好。

可移植的主协议把整数频率总和固定为 256。
65536 变体仅作为非可移植的速率/吞吐参考保留，原因与
MVP3_REPORT.md 中记录的 CPU/GPU logit 舍入相同。
"""
from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .baselines import BASES
from .ecc import rs_short_decode, rs_short_encode
from .protocol2 import BatchedStreamCodec, tail_frequencies
from .quantization import quantize_frequencies
from .softconstraint import SoftConstraintConfig, adjust_probabilities

P5G_MAGIC = b"P5G"
P5G_VERSION = 5
P5G_CODEC_ID = 5
P5G_PREAMBLE_ID = 0xFFFE
P5G_DEFAULT_TOTAL = 256
P5G_FLAGS_NONE = 0
P5G_FLAG_PARITY_MODELED = 1

# 一个近乎确定性的神经 LM 可能（在数值上）给某个碱基
# 分配概率 1.0；混入这个极小的均匀下限可使每个整数频率非零，
# 从而算术区间总能收缩。它远低于 1/256 的
# 量化步长，因此只会打破完全退化。
P5G_PROB_FLOOR = 1e-9

ERR_ILLEGAL = "illegal_base"
ERR_RANGE = "range_decode"
ERR_ECC = "ecc"
ERR_INNER_ECC = "inner_ecc"
ERR_CRC = "crc"
ERR_VERSION = "version"
ERR_PARAMS = "params"
ERR_TRUNCATED = "truncated"

PAD_BASE = "A"

# magic(3) version(1) codec(1) flags(2) block_count(2) payload_bytes(4)
# nonce(4) block_payload(2) dna_block_len(2) ecc_inner(1) ecc_outer(1)
# salt(1) parity_modeled(1) parity_dna_len(2)
P5G_GLOBAL = struct.Struct(">3sBBHHIIHHBBBBH")
P5G_GLOBAL_SIZE = P5G_GLOBAL.size  # 27

P5G_BLOCK_HEADER = struct.Struct(">HH")
P5G_BLOCK_HEADER_SIZE = P5G_BLOCK_HEADER.size  # 4

BASE_INDEX = {b: i for i, b in enumerate(BASES)}

PAD_MODES = ("a", "cycle")


def make_filler(emitted: str, n: int, mode: str = "a") -> str:
    """定长 block 中解码器不可见的尾部填充。

    算术解码器在区间闭合后立即停止，因此闭合之后的尾部
    永远不会被读取。'a' 复现 P3/P4 的常量 A 填充；
    'cycle' 重复已输出的碱基，从而保留模型的碱基
    组成，并消除自然度与检测器测量中强烈的 homopolymer/GC 填充
    伪影。
    """
    if n <= 0:
        return ""
    if mode == "cycle" and emitted:
        return (emitted * (n // len(emitted) + 1))[:n]
    if mode not in PAD_MODES:
        raise Codec5Error("unknown pad mode: " + str(mode))
    return PAD_BASE * n


class Codec5Error(ValueError):
    """格式错误的 P5G 配置、源或码流。"""


class BlockDecodeError(Codec5Error):
    """单个 block 失败；其他 block 仍可能解码成功。"""

    def __init__(self, kind: str, message: str = ""):
        super().__init__(kind + (": " + message if message else ""))
        self.kind = kind


def bases_to_bytes(dna: str) -> bytes:
    if len(dna) % 4:
        raise Codec5Error("DNA length must be a multiple of 4")
    out = bytearray()
    for i in range(0, len(dna), 4):
        v = 0
        for c in dna[i:i + 4]:
            if c not in BASE_INDEX:
                raise BlockDecodeError(ERR_ILLEGAL, repr(c))
            v = (v << 2) | BASE_INDEX[c]
        out.append(v)
    return bytes(out)


def bytes_to_bases(data: bytes) -> str:
    chars: List[str] = []
    for byte in data:
        chars.append(BASES[(byte >> 6) & 3])
        chars.append(BASES[(byte >> 4) & 3])
        chars.append(BASES[(byte >> 2) & 3])
        chars.append(BASES[byte & 3])
    return "".join(chars)


def apply_prob_floor(probs: Dict[str, float], floor: float) -> Dict[str, float]:
    if floor <= 0.0:
        return probs
    k = len(probs)
    out = {b: (1.0 - k * floor) * float(p) + floor for b, p in probs.items()}
    s = sum(out.values())
    if s > 0:
        out = {b: v / s for b, v in out.items()}
    return out


@dataclass
class P5GParams:
    """编码器与解码器都已知的带版本号的 P5G 布局参数。"""

    block_payload_bytes: int
    dna_block_len: int
    ecc_inner: int = 0
    ecc_outer: int = 0
    salt_bytes: int = 6
    parity_modeled: bool = False
    parity_dna_len: int = 0
    total: int = P5G_DEFAULT_TOTAL
    version: int = P5G_VERSION
    codec_id: int = P5G_CODEC_ID

    def __post_init__(self) -> None:
        if self.block_payload_bytes < P5G_GLOBAL_SIZE:
            raise Codec5Error("block_payload_bytes must hold at least the P5G preamble")
        if self.dna_block_len <= 0 or self.dna_block_len % 4:
            raise Codec5Error("dna_block_len must be a positive multiple of 4")
        if self.ecc_outer and self.dna_block_len // 4 + self.ecc_outer > 255:
            raise Codec5Error("dna_block_len/4 + ecc_outer must fit one shortened RS block")
        if not 0 <= self.salt_bytes <= 16:
            raise Codec5Error("salt_bytes must be in 0..16")
        if self.ecc_inner and (self.salt_bytes + self.block_payload_bytes
                               + P5G_BLOCK_HEADER_SIZE + 4 + self.ecc_inner > 255):
            raise Codec5Error("inner block source too long for a shortened RS block")
        if self.ecc_outer == 0:
            if self.parity_dna_len:
                raise Codec5Error("parity_dna_len must be 0 when ecc_outer=0")
            self.parity_modeled = False
        else:
            if self.parity_modeled:
                if self.parity_dna_len <= 0:
                    raise Codec5Error("parity_dna_len must be > 0 when parity_modeled")
            else:
                if self.parity_dna_len == 0:
                    self.parity_dna_len = 4 * self.ecc_outer
                elif self.parity_dna_len != 4 * self.ecc_outer:
                    raise Codec5Error("raw parity region must be 4*ecc_outer bases")

    @property
    def source_bytes(self) -> int:
        return (self.salt_bytes + self.block_payload_bytes + P5G_BLOCK_HEADER_SIZE
                + 4 + self.ecc_inner)

    @property
    def block_dna_len(self) -> int:
        return self.dna_block_len + self.parity_dna_len

    @property
    def data_bytes(self) -> int:
        return self.dna_block_len // 4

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
            "source_bytes": self.source_bytes,
            "block_dna_len_total": self.block_dna_len,
        }

    @classmethod
    def from_dict(cls, blob: dict) -> "P5GParams":
        return cls(
            block_payload_bytes=int(blob["block_payload_bytes"]),
            dna_block_len=int(blob["dna_block_len"]),
            ecc_inner=int(blob.get("ecc_inner", 0)),
            ecc_outer=int(blob.get("ecc_outer", 0)),
            salt_bytes=int(blob.get("salt_bytes", 6)),
            parity_modeled=bool(blob.get("parity_modeled", False)),
            parity_dna_len=int(blob.get("parity_dna_len", 0)),
            total=int(blob.get("total", P5G_DEFAULT_TOTAL)),
            version=int(blob.get("version", P5G_VERSION)),
            codec_id=int(blob.get("codec_id", P5G_CODEC_ID)),
        )


@dataclass
class P5GDecodeResult:
    """解码一条 P5G DNA 串的结果。"""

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


class FixedBatchModel:
    """将每次 forward 填充到固定 batch，使 DCU GEMM 的组成稳定。

    在本节点上，批处理 GEMM 依赖 batch 组成：同一源在 128 行与 1 行
    的 batch 中可能输出不同的 DNA。填充到固定行数后，
    逐行 logits 对任何组成都保持一致。
    """

    def __init__(self, model, batch_pad: int):
        self.model = model
        self.config = model.config
        self.batch_pad = int(batch_pad)

    def __call__(self, ids, cache=None, use_cache=False):
        import torch
        m = int(ids.shape[0])
        pad = self.batch_pad
        if m > pad:
            raise Codec5Error("active batch %d exceeds batch_pad %d" % (m, pad))
        if m == pad:
            return self.model(ids, cache=cache, use_cache=use_cache)
        ids2 = ids.new_full((pad, ids.shape[1]), int(ids[0, 0].item()))
        ids2[:m] = ids
        if cache is None:
            cache2 = None
        else:
            cache2 = []
            for k, v in cache:
                if k is None:
                    cache2.append((None, None))
                    continue
                kk = k.new_zeros((pad,) + tuple(k.shape[1:]))
                vv = v.new_zeros((pad,) + tuple(v.shape[1:]))
                kk[:m] = k
                vv[:m] = v
                cache2.append((kk, vv))
        logits, new_cache = self.model(ids2, cache=cache2, use_cache=use_cache)
        if new_cache is not None:
            new_cache = [(k[:m], v[:m]) if k is not None else (None, None)
                         for (k, v) in new_cache]
        return logits[:m], new_cache

    def eval(self):
        self.model.eval()
        return self


class BlockCodec5:
    """单序列 P5G codec（可移植的参考路径）。"""

    def __init__(self, model, params: P5GParams,
                 constraint: Optional[SoftConstraintConfig] = None,
                 primer: str = "", context_window: Optional[int] = None,
                 device: Optional[str] = None, prob_floor: float = P5G_PROB_FLOOR,
                 pad_mode: str = "a"):
        if any(ch not in BASES for ch in primer):
            raise Codec5Error("primer must contain only A/C/G/T")
        if pad_mode not in PAD_MODES:
            raise Codec5Error("unknown pad mode: " + str(pad_mode))
        self.model = model
        self.params = params
        self.constraint = constraint or SoftConstraintConfig()
        self.primer = primer
        self.prob_floor = float(prob_floor)
        self.pad_mode = pad_mode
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
        probs = apply_prob_floor(probs, self.prob_floor)
        return quantize_frequencies(probs, self.params.total)

    # ---- 定长算术编码器 -------------------------------------
    def _encode_fixed(self, raw: bytes, out_len: int, what: str = "block") -> str:
        bits = 8 * len(raw)
        x = int.from_bytes(raw, "big")
        lo, hi = 0, 1 << bits
        prefix = self.primer
        out: List[str] = []
        limit = bits * 8 + 4096
        while hi - lo > 1:
            if len(out) >= out_len:
                raise Codec5Error("%s source does not fit in %d bases" % (what, out_len))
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
                            raise Codec5Error("ambiguous arithmetic partition")
                        found = (b, clo, chi)
                cursor = nxt
            if found is None:
                raise Codec5Error("source outside arithmetic partition")
            b, lo, hi = found
            out.append(b)
            prefix += b
            if len(out) > limit:
                raise Codec5Error("non-terminating arithmetic stream")
        text = "".join(out)
        return text + make_filler(text, out_len - len(text), self.pad_mode)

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
            raise Codec5Error("block source length %d != %d"
                              % (len(raw), self.params.source_bytes))
        return self._encode_fixed(raw, self.params.dna_block_len, "data")

    def decode_source(self, dna_block: str) -> bytes:
        return self._decode_fixed(dna_block, self.params.source_bytes)

    # ---- parity 区 -----------------------------------------------------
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

    # ---- block 组帧 -----------------------------------------------------
    def block_salt(self, nonce: int, block_id: int) -> bytes:
        if self.params.salt_bytes == 0:
            return b""
        h = hashlib.sha256(b"P5Gsalt" + struct.pack(">II", int(nonce) & 0xFFFFFFFF,
                                                    int(block_id) & 0xFFFFFFFF)).digest()
        return h[: self.params.salt_bytes]

    def block_body(self, block_id: int, payload: bytes, salt: bytes = b"") -> bytes:
        P = self.params.block_payload_bytes
        if not 0 <= block_id <= 0xFFFE:
            raise Codec5Error("block_id out of range")
        if len(payload) > P:
            raise Codec5Error("block payload exceeds block_payload_bytes")
        if len(salt) != self.params.salt_bytes:
            raise Codec5Error("block salt length mismatch")
        field = bytes(payload) + bytes([0]) * (P - len(payload))
        header = P5G_BLOCK_HEADER.pack(block_id, len(payload))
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
        need = Sb + P5G_BLOCK_HEADER_SIZE + P + 4
        if len(data) != need:
            raise BlockDecodeError(ERR_PARAMS, "block source size mismatch")
        salt = bytes(data[:Sb])
        off = Sb
        block_id, payload_len = P5G_BLOCK_HEADER.unpack(data[off:off + P5G_BLOCK_HEADER_SIZE])
        field = data[off + P5G_BLOCK_HEADER_SIZE:off + P5G_BLOCK_HEADER_SIZE + P]
        crc_stored = struct.unpack(">I", data[-4:])[0]
        if zlib.crc32(data[:off + P5G_BLOCK_HEADER_SIZE + P]) & 0xFFFFFFFF != crc_stored:
            raise BlockDecodeError(ERR_CRC, "block CRC mismatch")
        if payload_len > P:
            raise BlockDecodeError(ERR_PARAMS, "payload length exceeds capacity")
        return int(block_id), bytes(field[:payload_len]), salt

    # ---- 整个 block -------------------------------------------------------
    def encode_block(self, block_id: int, payload: bytes, salt: bytes = b"") -> str:
        source = self.block_body(block_id, payload, salt)
        data_dna = self.encode_source(source)
        if self.params.ecc_outer == 0:
            return data_dna
        data_bytes = bases_to_bytes(data_dna)
        parity = rs_short_encode(data_bytes, self.params.ecc_outer)[len(data_bytes):]
        return data_dna + self.encode_parity(parity)

    def decode_block(self, dna: str) -> Tuple[int, bytes, bytes]:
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
        return P5G_GLOBAL.pack(
            P5G_MAGIC, self.params.version, self.params.codec_id,
            int(flags) & 0xFFFF, int(block_count), int(payload_len),
            int(nonce) & 0xFFFFFFFF, self.params.block_payload_bytes,
            self.params.dna_block_len, self.params.ecc_inner, self.params.ecc_outer,
            self.params.salt_bytes, 1 if self.params.parity_modeled else 0,
            self.params.parity_dna_len)

    def build_sources(self, payload: bytes, *, nonce: int = 0, flags: int = 0):
        raw = bytes(payload)
        P = self.params.block_payload_bytes
        chunks = [raw[i:i + P] for i in range(0, len(raw), P)] or [b""]
        sources = [self.block_body(P5G_PREAMBLE_ID,
                                   self.preamble_bytes(len(raw), len(chunks), nonce, flags),
                                   self.block_salt(nonce, P5G_PREAMBLE_ID))]
        for i, chunk in enumerate(chunks):
            sources.append(self.block_body(i, chunk, self.block_salt(nonce, i)))
        return sources, len(chunks)

    def encode_payload(self, payload: bytes, *, nonce: int = 0, flags: int = 0) -> str:
        raw = bytes(payload)
        P = self.params.block_payload_bytes
        chunks = [raw[i:i + P] for i in range(0, len(raw), P)] or [b""]
        count = len(chunks)
        preamble = self.preamble_bytes(len(raw), count, nonce, flags)
        if len(preamble) != P5G_GLOBAL_SIZE:
            raise Codec5Error("preamble size mismatch")
        dna = [self.encode_block(P5G_PREAMBLE_ID, preamble,
                                 salt=self.block_salt(nonce, P5G_PREAMBLE_ID))]
        for i, chunk in enumerate(chunks):
            dna.append(self.encode_block(i, chunk, salt=self.block_salt(nonce, i)))
        return "".join(dna)

    def _match_params(self, P: int, L: int, ei: int, eo: int, sb: int,
                      pm: int, pl: int) -> bool:
        return (P, L, ei, eo, sb, bool(pm), pl) == (
            self.params.block_payload_bytes, self.params.dna_block_len,
            self.params.ecc_inner, self.params.ecc_outer, self.params.salt_bytes,
            bool(self.params.parity_modeled), self.params.parity_dna_len)

    def decode_payload(self, dna: str) -> P5GDecodeResult:
        text = "".join(ch for ch in dna.upper())
        B = self.params.block_dna_len
        res = P5GDecodeResult()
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
            if block_id == P5G_PREAMBLE_ID:
                preamble_payload = payload
            else:
                data_blocks[block_id] = payload
        self._finish(res, data_blocks, preamble_payload)
        res.n_blocks = n
        return res

    def _finish(self, res: P5GDecodeResult, data_blocks: Dict[int, bytes],
                preamble_payload: Optional[bytes]) -> int:
        n_expected = 0
        if preamble_payload is not None and len(preamble_payload) >= P5G_GLOBAL_SIZE:
            try:
                (magic, version, codec_id, _flags, count, total, nonce, P, L, ei,
                 eo, sb, pm, pl) = P5G_GLOBAL.unpack(preamble_payload[:P5G_GLOBAL_SIZE])
                if magic != P5G_MAGIC:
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
            except Exception:  # noqa: BLE001 - record and fall back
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
        return n_expected


class BatchedBlockCodec5:
    """批处理 P5G codec，每个算术步骤一次 GPU forward。"""

    def __init__(self, model, params: P5GParams, calibration=None,
                 constraint: Optional[SoftConstraintConfig] = None,
                 constraints: Optional[Sequence[SoftConstraintConfig]] = None,
                 device: Optional[str] = None, context_window: Optional[int] = None,
                 prob_floor: float = P5G_PROB_FLOOR, temperature: float = 1.0,
                 batch_pad: int = 0, pad_mode: str = "a"):
        self.params = params
        self.batch_pad = int(batch_pad)
        if pad_mode not in PAD_MODES:
            raise Codec5Error("unknown pad mode: " + str(pad_mode))
        self.pad_mode = pad_mode
        self.framer = BlockCodec5(None, params, constraint, prob_floor=prob_floor)
        if batch_pad:
            model = FixedBatchModel(model, int(batch_pad))
        self.model = model
        common = dict(total=params.total, device=device, context_window=context_window,
                      prob_floor=prob_floor, tail_fix=True, temperature=temperature)
        self.stream = BatchedStreamCodec(
            model, calibration=calibration, constraint=constraint,
            constraints=constraints, source_bytes=params.source_bytes, **common)
        self.parity_stream = None
        if params.ecc_outer and params.parity_modeled:
            self.parity_stream = BatchedStreamCodec(
                model, calibration=calibration, constraint=constraint,
                source_bytes=params.ecc_outer, **common)

    def _encode_stream(self, stream, sources: Sequence[bytes]) -> List[str]:
        """按 fixed-pad 大小的块编码，确保不超过固定 batch。"""
        if stream is None:
            return []
        if not self.batch_pad:
            return stream.encode(list(sources))
        out: List[str] = []
        step = self.batch_pad
        for i in range(0, len(sources), step):
            out.extend(stream.encode(list(sources[i:i + step])))
        return out

    def _decode_stream(self, stream, texts: Sequence[str]):
        if stream is None:
            return []
        if not self.batch_pad:
            return stream.decode_padded(list(texts))
        out = []
        step = self.batch_pad
        for i in range(0, len(texts), step):
            out.extend(stream.decode_padded(list(texts[i:i + step])))
        return out

    def encode_payloads(self, payloads: Sequence[bytes], nonces: Sequence[int],
                        flags: Optional[Sequence[int]] = None) -> List[str]:
        all_sources: List[bytes] = []
        counts: List[int] = []
        for k, (payload, nonce) in enumerate(zip(payloads, nonces)):
            fl = int(flags[k]) if flags is not None else 0
            srcs, _n = self.framer.build_sources(payload, nonce=nonce, flags=fl)
            all_sources.extend(srcs)
            counts.append(len(srcs))
        inner = self._encode_stream(self.stream, all_sources)
        L = self.params.dna_block_len
        data_blocks: List[str] = []
        for s in inner:
            if len(s) > L:
                raise Codec5Error("block does not fit in dna_block_len")
            data_blocks.append(s + make_filler(s, L - len(s), self.pad_mode))
        if self.params.ecc_outer:
            parity_bytes: List[bytes] = []
            for d in data_blocks:
                db = bases_to_bytes(d)
                parity_bytes.append(rs_short_encode(db, self.params.ecc_outer)[len(db):])
            if self.params.parity_modeled:
                coded = self._encode_stream(self.parity_stream, parity_bytes)
                Pd = self.params.parity_dna_len
                parity_dna: List[str] = []
                for s in coded:
                    if len(s) > Pd:
                        raise Codec5Error("parity does not fit in parity_dna_len")
                    parity_dna.append(s + make_filler(s, Pd - len(s), self.pad_mode))
            else:
                parity_dna = [bytes_to_bases(pb) for pb in parity_bytes]
            blocks = [d + p for d, p in zip(data_blocks, parity_dna)]
        else:
            blocks = data_blocks
        out: List[str] = []
        k = 0
        for n in counts:
            out.append("".join(blocks[k:k + n]))
            k += n
        return out

    def decode_payloads(self, dnas: Sequence[str]) -> List[P5GDecodeResult]:
        B = self.params.block_dna_len
        chunks: List[str] = []
        layout: List = []
        for dna in dnas:
            n = len(dna) // B
            layout.append((n, len(dna) % B))
            for i in range(n):
                chunks.append(dna[i * B:(i + 1) * B])
        data_parts = [ch[:self.params.dna_block_len] for ch in chunks]
        parity_parts = [ch[self.params.dna_block_len:] for ch in chunks]
        parity_ok = [True] * len(chunks)
        sources: List[Optional[bytes]] = [None] * len(chunks)
        decoded_regions: List[Optional[str]] = [None] * len(chunks)
        if self.params.ecc_outer:
            if self.params.parity_modeled:
                pbytes = self._decode_stream(self.parity_stream, parity_parts)
            else:
                pbytes = []
                for p in parity_parts:
                    try:
                        out = bases_to_bytes(p)
                        pbytes.append(out if len(out) == self.params.ecc_outer else None)
                    except BlockDecodeError:
                        pbytes.append(None)
            for i, (d, p) in enumerate(zip(data_parts, pbytes)):
                if p is None:
                    parity_ok[i] = False
                    decoded_regions[i] = d
                    continue
                try:
                    ok, msg = rs_short_decode(bases_to_bytes(d) + p, self.params.ecc_outer)
                except BlockDecodeError:
                    ok = False
                if ok:
                    decoded_regions[i] = bytes_to_bases(msg)
                else:
                    decoded_regions[i] = d
        else:
            for i in range(len(chunks)):
                decoded_regions[i] = data_parts[i]
        idx = [i for i, r in enumerate(decoded_regions) if r is not None]
        dec = self._decode_stream(self.stream, [decoded_regions[i] for i in idx]) if idx else []
        for j, i in enumerate(idx):
            sources[i] = dec[j]

        out: List[P5GDecodeResult] = []
        k = 0
        for n, rem in layout:
            res = P5GDecodeResult(n_blocks=n, truncated=bool(rem))
            data = {}
            preamble = None
            for i in range(k, k + n):
                src = sources[i]
                if src is None:
                    res.block_status.append(ERR_RANGE if parity_ok[i] else ERR_ECC)
                    res.block_ids.append(-1)
                    continue
                try:
                    bid, pay, _salt = self.framer.parse_block_body(src)
                except BlockDecodeError as exc:
                    res.block_status.append(exc.kind if parity_ok[i] else ERR_ECC)
                    res.block_ids.append(-1)
                    continue
                res.block_status.append("ok")
                res.block_ids.append(bid)
                res.block_payloads[int(bid)] = pay
                if bid == P5G_PREAMBLE_ID:
                    preamble = pay
                else:
                    data[bid] = pay
            self._finalize(res, data, preamble)
            out.append(res)
            k += n
        return out

    def _finalize(self, res: P5GDecodeResult, data_blocks, preamble_payload) -> None:
        n_expected = 0
        if preamble_payload is not None and len(preamble_payload) >= P5G_GLOBAL_SIZE:
            try:
                (magic, version, codec_id, _flags, count, total, nonce, P, L, ei,
                 eo, sb, pm, pl) = P5G_GLOBAL.unpack(preamble_payload[:P5G_GLOBAL_SIZE])
                if magic != P5G_MAGIC:
                    raise BlockDecodeError(ERR_VERSION, "bad magic")
                if version != self.params.version:
                    raise BlockDecodeError(ERR_VERSION, "version")
                if not self.framer._match_params(P, L, ei, eo, sb, pm, pl):
                    raise BlockDecodeError(ERR_PARAMS, "preamble params mismatch")
                res.preamble_ok = True
                res.params_ok = True
                res.nonce = int(nonce)
                res.flags = int(_flags)
                res.payload_bytes = int(total)
                n_expected = int(count)
            except Exception:
                res.preamble_ok = False
                n_expected = (max(data_blocks) + 1) if data_blocks else 0
                res.payload_bytes = sum(len(v) for v in data_blocks.values())
        else:
            n_expected = (max(data_blocks) + 1) if data_blocks else 0
            res.payload_bytes = sum(len(v) for v in data_blocks.values())
        buf = bytearray()
        for i in range(n_expected):
            buf.extend(data_blocks.get(i, b""))
        res.payload = bytes(buf[:res.payload_bytes]) if res.payload_bytes else bytes(buf)


__all__ = [
    "P5G_MAGIC", "P5G_VERSION", "P5G_CODEC_ID", "P5G_PREAMBLE_ID",
    "P5G_DEFAULT_TOTAL", "P5G_GLOBAL", "P5G_GLOBAL_SIZE", "P5G_BLOCK_HEADER",
    "P5G_BLOCK_HEADER_SIZE", "P5G_PROB_FLOOR", "Codec5Error", "BlockDecodeError",
    "P5GParams", "P5GDecodeResult", "BlockCodec5", "BatchedBlockCodec5",
    "FixedBatchModel", "bases_to_bytes", "bytes_to_bases", "apply_prob_floor",
    "make_filler", "PAD_MODES",
    "ERR_ILLEGAL", "ERR_RANGE", "ERR_ECC", "ERR_INNER_ECC", "ERR_CRC",
    "ERR_VERSION", "ERR_PARAMS", "ERR_TRUNCATED",
]
