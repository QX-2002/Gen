"""MVP5-G P5G frame：带 CRC32 的自定界 latent payload。

P5G frame 是生成分支自己的容器，独立于 DNAM MVP1 frame 和
P3/P4 block preamble。一个 frame 恰好携带解码器被允许读取的内容 ——
DNA、冻结模型以及这份带版本号的协议配置 —— 绝不携带 sidecar 长度或
CIFAR 源图像。

线格式（big-endian）：

    magic(3) version(1) codec_id(1) flags(2) image_id(4)
    image_width(2) image_height(2) latent_grid(1) latent_count(1)
    payload_length(2) nonce(4) payload(payload_length) crc32(4)

'latent_grid' 是方形 latent map 的边长（8x8 VQ-VAE 为 8），
'latent_count' 是索引数量。'payload' 要么是原始的 'latent_count' 字节
（每个索引一个 uint8），要么是这些字节的 canonical-Huffman 编码；
'flags & P5G_FLAG_LATENT_ENTROPY' 选择后者。

CRC32 覆盖完整 header 与 payload，因此 frame 中的静默字节错误总能被
检出。unpack() 会校验 magic、version、codec id、
latent count、grid、payload 长度以及校验和。
"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import struct
import zlib
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

P5G_MAGIC = b"P5G"
P5G_VERSION = 1
P5G_CODEC_ID = 5
P5G_FLAG_NONE = 0x0000
P5G_FLAG_LATENT_ENTROPY = 0x0001
P5G_FLAG_ECC = 0x0002

# magic(3) version(1) codec(1) flags(2) image_id(4) width(2) height(2)
# latent_grid(1) latent_count(1) payload_length(2) nonce(4)
P5G_HEADER = struct.Struct(">3sBBHIHHBBHI")
P5G_HEADER_SIZE = P5G_HEADER.size  # 23
P5G_CRC_SIZE = 4


class P5GFrameError(ValueError):
    """格式错误或不支持的 P5G frame。"""


class P5GCRCError(P5GFrameError):
    """P5G frame 的 CRC32 不匹配（检测到的静默错误）。"""


# ---------------------------------------------------------------------------
# latent 熵编码（在 codebook 字母表上的 canonical Huffman）
# ---------------------------------------------------------------------------
class LatentHuffmanTable:
    """在固定 codebook_size 字母表上的 canonical Huffman 码。

    频率是整数计数，且每个符号至少为 1，因此
    每个 codebook 条目都有有限编码，任何 payload 都不会命中缺失
    符号。该表是协议配置中带版本号的一部分：
    解码器从存储的频率重建出完全相同的编码。
    """

    def __init__(self, frequencies: Sequence[int], *, codebook_size: int = 256,
                 version: str = "mvp5g_latent_huffman_v1"):
        freq = [int(f) for f in frequencies]
        if len(freq) != int(codebook_size):
            raise P5GFrameError("frequency table length must equal codebook_size")
        if any(f < 1 for f in freq):
            raise P5GFrameError("every codebook symbol must have frequency >= 1")
        self.codebook_size = int(codebook_size)
        self.frequencies = freq
        self.version = version
        self.codes = self._canonical_codes(freq)
        self.decode_map: Dict[str, int] = {}
        for symbol, code in self.codes.items():
            if code in self.decode_map:
                raise P5GFrameError("duplicate Huffman code")
            self.decode_map[code] = symbol
        self.max_code_len = max((len(c) for c in self.codes.values()), default=0)

    @staticmethod
    def _canonical_codes(freq: Sequence[int]) -> Dict[int, str]:
        n = len(freq)
        if n == 1:
            return {0: "0"}
        heap: List[Tuple[int, int, object]] = []
        counter = 0
        for symbol, f in enumerate(freq):
            heap.append((int(f), counter, symbol))
            counter += 1
        heapq.heapify(heap)
        # 合并节点：叶子是 int，内部节点是 (left, right)。
        while len(heap) > 1:
            f1, _c1, left = heapq.heappop(heap)
            f2, _c2, right = heapq.heappop(heap)
            heapq.heappush(heap, (f1 + f2, counter, (left, right)))
            counter += 1
        root = heap[0][2]
        lengths: Dict[int, int] = {}

        def walk(node, depth: int) -> None:
            if isinstance(node, int):
                lengths[node] = depth
                return
            left, right = node
            walk(left, depth + 1)
            walk(right, depth + 1)

        walk(root, 0)
        # canonical 分配：按 (码长, 符号) 排序。不存在零长度
        # 编码，因为全部 256 个符号都作为叶子存在。
        codes: Dict[int, str] = {}
        code = 0
        prev_len = 0
        for symbol in sorted(lengths, key=lambda s: (lengths[s], s)):
            length = lengths[symbol]
            code <<= (length - prev_len)
            codes[symbol] = format(code, "0%db" % length)
            code += 1
            prev_len = length
        return codes

    def encode(self, symbols: Iterable[int], count: Optional[int] = None) -> bytes:
        """将整数符号编码为字节串（零填充到字节边界）。"""
        bits: List[str] = []
        n = 0
        for raw in symbols:
            symbol = int(raw)
            if not 0 <= symbol < self.codebook_size:
                raise P5GFrameError("symbol outside codebook range: %d" % symbol)
            bits.append(self.codes[symbol])
            n += 1
        if count is not None and n != int(count):
            raise P5GFrameError("symbol count mismatch: got %d expected %d" % (n, int(count)))
        text = "".join(bits)
        pad = (-len(text)) % 8
        text += "0" * pad
        return bytes(int(text[i:i + 8], 2) for i in range(0, len(text), 8))

    def decode(self, data: bytes, count: int) -> bytes:
        """从字节串中精确解码 count 个符号。"""
        want = int(count)
        if want < 0:
            raise P5GFrameError("count must be non-negative")
        bits = "".join(format(b, "08b") for b in bytes(data))
        out = bytearray()
        cursor = ""
        for ch in bits:
            cursor += ch
            symbol = self.decode_map.get(cursor)
            if symbol is None:
                if len(cursor) > self.max_code_len * 4:
                    raise P5GFrameError("no Huffman code matches read bits")
                continue
            out.append(symbol)
            cursor = ""
            if len(out) == want:
                return bytes(out)
        raise P5GFrameError("payload ended before %d symbols were decoded" % want)

    def average_code_length(self) -> float:
        total = float(sum(self.frequencies))
        return float(sum(f * len(self.codes[i]) for i, f in enumerate(self.frequencies)) / total)

    def to_dict(self) -> dict:
        return {"version": self.version, "codebook_size": int(self.codebook_size),
                "frequencies": [int(f) for f in self.frequencies],
                "average_code_length": self.average_code_length()}

    @classmethod
    def from_dict(cls, blob: dict) -> "LatentHuffmanTable":
        return cls(blob["frequencies"], codebook_size=int(blob.get("codebook_size", 256)),
                   version=str(blob.get("version", "mvp5g_latent_huffman_v1")))

    @classmethod
    def fit(cls, samples: Iterable[int], *, codebook_size: int = 256,
            total: int = 4096) -> "LatentHuffmanTable":
        """根据观测到的索引样本拟合整数频率（确定性）。"""
        counts = [0] * int(codebook_size)
        n = 0
        for raw in samples:
            symbol = int(raw)
            if not 0 <= symbol < codebook_size:
                raise P5GFrameError("sample outside codebook range: %d" % symbol)
            counts[symbol] += 1
            n += 1
        if n == 0:
            raise P5GFrameError("cannot fit an entropy table from zero samples")
        if int(total) < codebook_size:
            raise P5GFrameError("total must be at least codebook_size for a full alphabet")
        freq = [max(1, int(round(c / n * (total - codebook_size)))) for c in counts]
        residual = int(total) - sum(freq)
        order = sorted(range(codebook_size), key=lambda i: (-counts[i], i))
        idx = 0
        while residual > 0:
            freq[order[idx % codebook_size]] += 1
            residual -= 1
            idx += 1
        while residual < 0:
            i = order[idx % codebook_size]
            if freq[i] > 1:
                freq[i] -= 1
                residual += 1
            idx += 1
        return cls(freq, codebook_size=codebook_size)

    def content_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()


def empirical_entropy_bits(samples: Iterable[int], codebook_size: int = 256) -> float:
    """观测索引分布的 Shannon 熵（bits/symbol）。"""
    counts = [0] * int(codebook_size)
    n = 0
    for raw in samples:
        counts[int(raw)] += 1
        n += 1
    if n == 0:
        return float("nan")
    entropy = 0.0
    for c in counts:
        if c:
            p = c / n
            entropy -= p * math.log2(p)
    return float(entropy)


# ---------------------------------------------------------------------------
# frame
# ---------------------------------------------------------------------------
@dataclass(frozen=True, init=False)
class P5GFrame:
    """解码后的 P5G frame；payload 始终是原始 latent 字节串。"""

    payload: bytes
    image_id: int
    width: int
    height: int
    latent_grid: int
    latent_count: int
    nonce: int
    flags: int
    codec_id: int
    version: int
    raw_payload: bytes
    entropy_coded: bool

    def __init__(self, payload: bytes, *, image_id: int = 0, width: int = 32,
                 height: int = 32, latent_grid: int = 8, latent_count: int = 64,
                 nonce: int = 0, flags: int = P5G_FLAG_NONE,
                 codec_id: int = P5G_CODEC_ID, version: int = P5G_VERSION,
                 raw_payload: Optional[bytes] = None):
        if version != P5G_VERSION:
            raise P5GFrameError("unsupported P5G frame version: %d" % int(version))
        if not 0 <= int(image_id) <= 0xFFFFFFFF:
            raise P5GFrameError("image_id must fit uint32")
        if not (1 <= int(width) <= 0xFFFF and 1 <= int(height) <= 0xFFFF):
            raise P5GFrameError("width and height must be in 1..65535")
        if not 1 <= int(latent_grid) <= 255:
            raise P5GFrameError("latent_grid must fit uint8 and be >= 1")
        if int(latent_grid) * int(latent_grid) != int(latent_count):
            raise P5GFrameError("latent_count must equal latent_grid^2")
        if not 0 <= int(latent_count) <= 0xFF:
            raise P5GFrameError("latent_count must fit uint8")
        if not 0 <= int(nonce) <= 0xFFFFFFFF:
            raise P5GFrameError("nonce must fit uint32")
        if not 0 <= int(flags) <= 0xFFFF:
            raise P5GFrameError("flags must fit uint16")
        raw = bytes(payload)
        if len(raw) != int(latent_count):
            raise P5GFrameError("payload length must equal latent_count for a raw frame")
        object.__setattr__(self, "payload", raw)
        object.__setattr__(self, "image_id", int(image_id))
        object.__setattr__(self, "width", int(width))
        object.__setattr__(self, "height", int(height))
        object.__setattr__(self, "latent_grid", int(latent_grid))
        object.__setattr__(self, "latent_count", int(latent_count))
        object.__setattr__(self, "nonce", int(nonce))
        object.__setattr__(self, "flags", int(flags))
        object.__setattr__(self, "codec_id", int(codec_id))
        object.__setattr__(self, "version", int(version))
        object.__setattr__(self, "raw_payload", bytes(raw_payload if raw_payload is not None else raw))
        object.__setattr__(self, "entropy_coded", bool(int(flags) & P5G_FLAG_LATENT_ENTROPY))

    @property
    def payload_length(self) -> int:
        return len(self.raw_payload)

    def to_bytes(self) -> bytes:
        return pack_p5g_frame(
            self.payload, image_id=self.image_id, width=self.width, height=self.height,
            latent_grid=self.latent_grid, latent_count=self.latent_count,
            nonce=self.nonce, flags=self.flags, codec_id=self.codec_id,
            version=self.version)


def pack_p5g_frame(payload: bytes, *, image_id: int = 0, width: int = 32,
                   height: int = 32, latent_grid: int = 8, latent_count: int = 64,
                   nonce: int = 0, flags: int = P5G_FLAG_NONE,
                   codec_id: int = P5G_CODEC_ID, version: int = P5G_VERSION,
                   entropy_table: Optional[LatentHuffmanTable] = None) -> bytes:
    """将原始 latent payload 打包进受 CRC 保护的 P5G frame。

    当 flags 中设置了 P5G_FLAG_LATENT_ENTROPY 时，原始 payload 会用
    entropy_table 做 Huffman 编码（此时该参数必填）。
    """
    raw = bytes(payload)
    if len(raw) != int(latent_count):
        raise P5GFrameError("payload length must equal latent_count")
    if int(latent_grid) * int(latent_grid) != int(latent_count):
        raise P5GFrameError("latent_count must equal latent_grid^2")
    body = raw
    if int(flags) & P5G_FLAG_LATENT_ENTROPY:
        if entropy_table is None:
            raise P5GFrameError("latent entropy coding requires an entropy_table")
        body = entropy_table.encode(raw, count=int(latent_count))
    if len(body) > 0xFFFF:
        raise P5GFrameError("payload too large for the P5G frame")
    header = P5G_HEADER.pack(P5G_MAGIC, int(version), int(codec_id), int(flags),
                             int(image_id), int(width), int(height),
                             int(latent_grid), int(latent_count), len(body),
                             int(nonce))
    blob = header + body
    return blob + struct.pack(">I", zlib.crc32(blob) & 0xFFFFFFFF)


def unpack_p5g_frame(data: bytes, *, entropy_table: Optional[LatentHuffmanTable] = None,
                     require_version: Optional[int] = P5G_VERSION,
                     require_codec: Optional[int] = P5G_CODEC_ID) -> P5GFrame:
    blob = bytes(data)
    if len(blob) < P5G_HEADER_SIZE + P5G_CRC_SIZE:
        raise P5GFrameError("truncated P5G frame")
    (magic, version, codec_id, flags, image_id, width, height, latent_grid,
     latent_count, payload_length, nonce) = P5G_HEADER.unpack(blob[:P5G_HEADER_SIZE])
    if magic != P5G_MAGIC:
        raise P5GFrameError("bad P5G magic: %r" % (magic,))
    if require_version is not None and version != int(require_version):
        raise P5GFrameError("unsupported P5G version: %d" % version)
    if require_codec is not None and codec_id != int(require_codec):
        raise P5GFrameError("unexpected P5G codec id: %d" % codec_id)
    if int(latent_grid) * int(latent_grid) != int(latent_count):
        raise P5GFrameError("latent_count must equal latent_grid^2")
    body = blob[P5G_HEADER_SIZE:P5G_HEADER_SIZE + int(payload_length)]
    if len(body) != int(payload_length):
        raise P5GFrameError("P5G payload length mismatch")
    trailing = blob[P5G_HEADER_SIZE + int(payload_length):]
    if len(trailing) != P5G_CRC_SIZE:
        raise P5GFrameError("P5G frame has trailing bytes")
    stored = struct.unpack(">I", trailing)[0]
    if zlib.crc32(blob[:P5G_HEADER_SIZE + int(payload_length)]) & 0xFFFFFFFF != stored:
        raise P5GCRCError("P5G CRC32 mismatch")
    if int(flags) & P5G_FLAG_LATENT_ENTROPY:
        if entropy_table is None:
            raise P5GFrameError("latent entropy frame requires an entropy_table")
        raw = entropy_table.decode(body, int(latent_count))
    else:
        if int(payload_length) != int(latent_count):
            raise P5GFrameError("raw P5G payload length must equal latent_count")
        raw = body
    return P5GFrame(raw, image_id=image_id, width=width, height=height,
                    latent_grid=latent_grid, latent_count=latent_count,
                    nonce=nonce, flags=flags, codec_id=codec_id, version=version,
                    raw_payload=body)


def frame_content_hash(frame_bytes: bytes) -> str:
    return hashlib.sha256(bytes(frame_bytes)).hexdigest()


__all__ = [
    "P5G_MAGIC", "P5G_VERSION", "P5G_CODEC_ID", "P5G_FLAG_NONE",
    "P5G_FLAG_LATENT_ENTROPY", "P5G_FLAG_ECC", "P5G_HEADER", "P5G_HEADER_SIZE",
    "P5G_CRC_SIZE", "P5GFrameError", "P5GCRCError", "LatentHuffmanTable",
    "empirical_entropy_bits", "P5GFrame", "pack_p5g_frame", "unpack_p5g_frame",
    "frame_content_hash",
]
