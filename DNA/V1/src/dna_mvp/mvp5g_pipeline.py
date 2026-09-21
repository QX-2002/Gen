"""共享的 MVP5-G pipeline 辅助函数：payload、block 拟合、负样本。

本模块把生成分支的管道集中在一处，使 smoke、
generation、decode 和 noise 脚本共享完全相同的 payload、codec
与匹配逻辑。它绝不写入 dataset/，也绝不在解码时
读取 sidecar。
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .cifar import load_image_gray
from .contig_store import codes_to_text
from .cover import load_contig_codes
from .experiment import encode_latent, decode_latent
from .metrics import gc_content, psnr, ssim
from .mvp5g_codec import (
    BatchedBlockCodec5,
    BlockCodec5,
    P5GParams,
    P5G_PROB_FLOOR,
    bases_to_bytes,
    bytes_to_bases,
)
from .mvp5g_frame import (
    LatentHuffmanTable,
    P5G_FLAG_NONE,
    pack_p5g_frame,
    unpack_p5g_frame,
)
from .protocol2 import BatchedStreamCodec
from .softconstraint import SoftConstraintConfig
from .vqvae import VQVAE

BASES = "ACGT"
T2T_STORE = "artifacts/data/t2t"
TEST_CONTIG = "chr22"
VAL_CONTIG = "chr21"


# ---------------------------------------------------------------------------
# VQ-VAE payload
# ---------------------------------------------------------------------------
def load_vqvae(path: str, device: str = "cpu") -> VQVAE:
    model = VQVAE.load_checkpoint(path, map_location="cpu").eval()
    return model.to(device)


def latent_bytes_for_image(vq: VQVAE, split: str, image_id: int) -> bytes:
    gray = load_image_gray(split, image_id)
    indices = encode_latent(vq, gray)
    return bytes(int(x) for x in indices.reshape(-1).tolist())


def variant_nonce(seed: int, image_id: int, variant: int) -> int:
    return (int(seed) * 1000003 + int(image_id) * 7919 + int(variant) * 104729) & 0xFFFFFFFF


def build_latent_payloads(vq: VQVAE, *, images: int, variants: int, split: str = "test",
                          seed: int = 42, image_offset: int = 0) -> List[dict]:
    """返回逐 (image, variant) 的 latent payload 记录。"""
    out: List[dict] = []
    for k in range(int(images)):
        image_id = int(image_offset) + k
        lat = latent_bytes_for_image(vq, split, image_id)
        for variant in range(int(variants)):
            out.append({"image_id": image_id, "variant": variant,
                        "nonce": variant_nonce(seed, image_id, variant), "latents": lat})
    return out


def fit_latent_entropy_table(vq: VQVAE, *, images: int = 2000, split: str = "train",
                             codebook_size: int = 256, total: int = 4096,
                             image_offset: int = 0) -> LatentHuffmanTable:
    samples: List[int] = []
    for k in range(int(images)):
        lat = latent_bytes_for_image(vq, split, int(image_offset) + k)
        samples.extend(lat)
    return LatentHuffmanTable.fit(samples, codebook_size=codebook_size, total=total)


# ---------------------------------------------------------------------------
# block 长度拟合
# ---------------------------------------------------------------------------
def encode_sources_chunked(stream: BatchedStreamCodec, sources: Sequence[bytes],
                           batch_pad: int = 0) -> List[str]:
    if not batch_pad:
        return stream.encode(list(sources))
    out: List[str] = []
    for i in range(0, len(sources), batch_pad):
        out.extend(stream.encode(list(sources[i:i + batch_pad])))
    return out


def measure_emitted(model, calibration, constraint, source_bytes: int,
                    sources: Sequence[bytes], device: str, *,
                    total: int = 256, temperature: float = 1.0,
                    batch_pad: int = 0) -> int:
    stream = BatchedStreamCodec(model, calibration=calibration, constraint=constraint,
                                total=total, source_bytes=int(source_bytes), device=device,
                                prob_floor=P5G_PROB_FLOOR, tail_fix=True,
                                temperature=temperature)
    emitted = encode_sources_chunked(stream, sources, batch_pad)
    return max((len(s) for s in emitted), default=0)


def fit_block_len(model, calibration, constraint, params_shape: P5GParams,
                  records: Sequence[dict], device: str, *, total: int = 256,
                  temperature: float = 1.0, batch_pad: int = 0,
                  margin: float = 1.10, pad: int = 16, max_iter: int = 4) -> int:
    """根据 codec 自身的算术码流选择 dna_block_len。"""
    L = 4
    for _ in range(int(max_iter)):
        params = replace(params_shape, dna_block_len=L)
        framer = BlockCodec5(None, params, constraint)
        sources: List[bytes] = []
        for rec in records:
            srcs, _n = framer.build_sources(rec["frame"], nonce=rec["nonce"], flags=rec.get("flags", 0))
            sources.extend(srcs)
        emitted = measure_emitted(model, calibration, constraint, params.source_bytes,
                                  sources, device, total=total, temperature=temperature,
                                  batch_pad=batch_pad)
        new_L = int(math.ceil((emitted * float(margin) + int(pad)) / 4.0) * 4)
        if new_L == L:
            return L
        L = new_L
    return L


def fit_modeled_parity_len(model, calibration, constraint, params: P5GParams,
                           records: Sequence[dict], device: str, *, total: int = 256,
                           temperature: float = 1.0, batch_pad: int = 0,
                           margin: float = 1.10, pad: int = 12, max_iter: int = 4) -> int:
    """在实际 block 上测量 model-coded parity 长度。

    parity 字节依赖 data region 的 DNA，而后者是 model-coded 的，因此
    先以相同的校准码流输出各 data region。
    """
    from .ecc import rs_short_encode
    if params.ecc_outer == 0:
        return 0
    plen = 4
    for _ in range(int(max_iter)):
        p = replace(params, parity_modeled=True, parity_dna_len=plen)
        framer = BlockCodec5(None, p, constraint)
        sources: List[bytes] = []
        for rec in records:
            srcs, _n = framer.build_sources(rec["frame"], nonce=rec["nonce"],
                                            flags=rec.get("flags", 0))
            sources.extend(srcs)
        data_stream = BatchedStreamCodec(
            model, calibration=calibration, constraint=constraint, total=total,
            source_bytes=p.source_bytes, device=device, prob_floor=P5G_PROB_FLOOR,
            tail_fix=True, temperature=temperature)
        data_blocks = encode_sources_chunked(data_stream, sources, batch_pad)
        parity_bytes = []
        for d in data_blocks:
            padded = d + "A" * (p.dna_block_len - len(d))
            db = bases_to_bytes(padded)
            parity_bytes.append(rs_short_encode(db, p.ecc_outer)[len(db):])
        emitted = measure_emitted(model, calibration, constraint, p.ecc_outer,
                                  parity_bytes, device, total=total,
                                  temperature=temperature, batch_pad=batch_pad)
        new_len = int(math.ceil((emitted * float(margin) + int(pad)) / 4.0) * 4)
        if new_len == plen:
            return plen
        plen = new_len
    return plen


# ---------------------------------------------------------------------------
# codec 构建
# ---------------------------------------------------------------------------
def make_single_codec(scorer, params: P5GParams, constraint=None) -> BlockCodec5:
    return BlockCodec5(scorer, params, constraint=constraint)


def make_batched_codec(model, params: P5GParams, *, calibration=None, constraint=None,
                       device: str = "cpu", temperature: float = 1.0,
                       batch_pad: int = 0) -> BatchedBlockCodec5:
    return BatchedBlockCodec5(model, params, calibration=calibration, constraint=constraint,
                              device=device, prob_floor=P5G_PROB_FLOOR,
                              temperature=temperature, batch_pad=batch_pad)


# ---------------------------------------------------------------------------
# cover 负样本
# ---------------------------------------------------------------------------
def load_reference_text(contig: str = TEST_CONTIG, max_bases: int = 50_000_000) -> str:
    codes = load_contig_codes(T2T_STORE, contig)
    return codes_to_text(codes[: min(len(codes), int(max_bases))])


def gc_matched_negatives(ref: str, *, length: int, gcs: Sequence[float], n: int,
                         tol: float = 0.02, seed: int = 42) -> List[dict]:
    """采样 n 个长度恰为 length 的参考窗口，并与 gcs 做 GC 匹配。"""
    L = int(length)
    if L <= 0 or L > len(ref):
        raise ValueError("invalid negative window length")
    n_windows = len(ref) // L
    if n_windows < n:
        raise ValueError("reference too short for requested negatives")
    rng = np.random.default_rng(seed)
    starts = np.arange(n_windows) * L
    rng.shuffle(starts)
    window_gc = []
    for s in starts:
        window_gc.append(gc_content(ref[int(s):int(s) + L]))
    window_gc = np.asarray(window_gc, dtype=np.float64)
    out: List[dict] = []
    used = np.zeros(len(starts), dtype=bool)
    targets = [float(x) for x in gcs] or [0.41]
    for i in range(int(n)):
        target = targets[i % len(targets)]
        close = np.where((np.abs(window_gc - target) <= tol) & (~used))[0]
        if close.size == 0:
            close = np.where(~used)[0]
            pick = int(close[np.argmin(np.abs(window_gc[close] - target))])
        else:
            pick = int(close[0])
        used[pick] = True
        start = int(starts[pick])
        out.append({"contig": TEST_CONTIG, "start": start, "length": L,
                    "gc": float(window_gc[pick]), "target_gc": target,
                    "seq": ref[start:start + L]})
    return out


# ---------------------------------------------------------------------------
# 噪声
# ---------------------------------------------------------------------------
def substitute(dna: str, rate: float, rng: random.Random) -> Tuple[str, int]:
    if rate <= 0.0:
        return dna, 0
    out = list(dna)
    flips = 0
    for i, cur in enumerate(out):
        if rng.random() < rate:
            out[i] = rng.choice([b for b in BASES if b != cur])
            flips += 1
    return "".join(out), flips


# ---------------------------------------------------------------------------
# 摘要辅助函数
# ---------------------------------------------------------------------------
def content_hash_bytes(blob: bytes) -> str:
    return hashlib.sha256(bytes(blob)).hexdigest()


def load_contig_sequence(contig: str, max_bases: int = 8_000_000) -> str:
    codes = load_contig_codes(T2T_STORE, contig)
    return codes_to_text(codes[: min(len(codes), int(max_bases))])


# ---------------------------------------------------------------------------
# 统一 runner（神经 LM 走批处理路径，Markov 走单序列路径）
# ---------------------------------------------------------------------------
class P5GRunner:
    """用批处理 LM 路径或单序列 codec 进行编码/解码/度量。

    批处理路径需要一个带 KV-cache forward 的 torch 模块。Markov
    基线是无状态的，只提供 probabilities(context)，因此使用
    单序列 BlockCodec5 路径。
    """

    def __init__(self, model, params: P5GParams, *, calibration=None,
                 constraint: Optional[SoftConstraintConfig] = None,
                 device: str = "cpu", temperature: float = 1.0,
                 batch_pad: int = 0, batched: bool = True, scorer=None,
                 pad_mode: str = "a"):
        self.model = model
        self.params = params
        self.calibration = calibration
        self.constraint = constraint or SoftConstraintConfig()
        self.device = device
        self.temperature = float(temperature)
        self.batch_pad = int(batch_pad)
        self.batched = bool(batched)
        self.scorer = scorer
        self.pad_mode = pad_mode
        if self.batched:
            self.codec = BatchedBlockCodec5(
                model, params, calibration=calibration, constraint=self.constraint,
                device=device, temperature=self.temperature, batch_pad=self.batch_pad,
                pad_mode=pad_mode)
        else:
            if scorer is None:
                raise ValueError("single path requires a scorer exposing probabilities()")
            self.codec = BlockCodec5(scorer, params, constraint=self.constraint,
                                     pad_mode=pad_mode)

    # ---- 度量 ------------------------------------------------------
    def _measure(self, source_bytes: int, sources: Sequence[bytes]) -> int:
        if not sources:
            return 0
        if self.batched:
            return measure_emitted(self.model, self.calibration, self.constraint,
                                   source_bytes, sources, self.device,
                                   total=self.params.total,
                                   temperature=self.temperature, batch_pad=self.batch_pad)
        cap = 16 * int(source_bytes) + 4096
        if self.params.ecc_outer:
            cap = min(cap, 4 * (255 - int(self.params.ecc_outer)))
        probe = replace(self.params, dna_block_len=cap)
        codec = BlockCodec5(self.scorer, probe, constraint=self.constraint)
        return max(len(codec.encode_source(s)) for s in sources)

    def _encode_sources(self, source_bytes: int, sources: Sequence[bytes]) -> List[str]:
        if not sources:
            return []
        if self.batched:
            stream = BatchedStreamCodec(
                self.model, calibration=self.calibration, constraint=self.constraint,
                total=self.params.total, source_bytes=int(source_bytes), device=self.device,
                prob_floor=P5G_PROB_FLOOR, tail_fix=True, temperature=self.temperature)
            return encode_sources_chunked(stream, sources, self.batch_pad)
        cap = 16 * int(source_bytes) + 4096
        if self.params.ecc_outer:
            cap = min(cap, 4 * (255 - int(self.params.ecc_outer)))
        probe = replace(self.params, dna_block_len=cap)
        codec = BlockCodec5(self.scorer, probe, constraint=self.constraint)
        return [codec.encode_source(s) for s in sources]

    def _sources_for(self, params: P5GParams, records: Sequence[dict]) -> List[bytes]:
        framer = BlockCodec5(None, params, self.constraint)
        sources: List[bytes] = []
        for rec in records:
            srcs, _n = framer.build_sources(rec["frame"], nonce=rec["nonce"],
                                            flags=rec.get("flags", 0))
            sources.extend(srcs)
        return sources

    # ---- 拟合 ----------------------------------------------------------
    def fit_block_len(self, shape: P5GParams, records: Sequence[dict], *,
                      margin: float = 1.10, pad: int = 16, max_iter: int = 4) -> int:
        # 缩短的 Reed-Solomon 码字把 data region 上限限制在
        # 4*(255-ecc_outer) 个碱基；否则概率极低的源可能把
        # 拟合长度推过该上限。此时给出可操作的提示并明确失败。
        max_L = 4 * (255 - int(shape.ecc_outer)) if shape.ecc_outer else 1 << 30
        L = 4
        for _ in range(int(max_iter)):
            params = replace(shape, dna_block_len=L)
            sources = self._sources_for(params, records)
            emitted = self._measure(params.source_bytes, sources)
            new_L = int(math.ceil((emitted * float(margin) + int(pad)) / 4.0) * 4)
            if new_L > max_L:
                raise ValueError(
                    "fitted dna_block_len %d exceeds the RS limit %d "
                    "(ecc_outer=%d); use more/smaller blocks" %
                    (new_L, max_L, int(shape.ecc_outer)))
            if new_L == L:
                return L
            L = new_L
        return L

    def fit_modeled_parity_len(self, params: P5GParams, records: Sequence[dict], *,
                               margin: float = 1.10, pad: int = 12,
                               max_iter: int = 4) -> int:
        from .ecc import rs_short_encode
        if params.ecc_outer == 0:
            return 0
        plen = 4
        for _ in range(int(max_iter)):
            p = replace(params, parity_modeled=True, parity_dna_len=plen)
            sources = self._sources_for(p, records)
            data_blocks = self._encode_sources(p.source_bytes, sources)
            parity_bytes = []
            for d in data_blocks:
                padded = d + "A" * (p.dna_block_len - len(d))
                db = bases_to_bytes(padded)
                parity_bytes.append(rs_short_encode(db, p.ecc_outer)[len(db):])
            emitted = self._measure(p.ecc_outer, parity_bytes)
            new_len = int(math.ceil((emitted * float(margin) + int(pad)) / 4.0) * 4)
            if new_len == plen:
                return plen
            plen = new_len
        return plen

    # ---- 编码 / 解码 --------------------------------------------------
    def encode(self, frames: Sequence[bytes], nonces: Sequence[int],
               flags: Optional[Sequence[int]] = None) -> List[str]:
        fl = list(flags) if flags is not None else None
        if self.batched:
            if fl is None:
                return self.codec.encode_payloads(frames, nonces)
            return self.codec.encode_payloads(frames, nonces, fl)
        if fl is None:
            fl = [0] * len(frames)
        return [self.codec.encode_payload(frame, nonce=nonce, flags=flag)
                for frame, nonce, flag in zip(frames, nonces, fl)]

    def decode(self, dnas: Sequence[str]):
        if self.batched:
            return self.codec.decode_payloads(dnas)
        return [self.codec.decode_payload(d) for d in dnas]


__all__ = [
    "BASES", "T2T_STORE", "TEST_CONTIG", "VAL_CONTIG", "load_vqvae",
    "latent_bytes_for_image", "variant_nonce", "build_latent_payloads",
    "fit_latent_entropy_table", "encode_sources_chunked", "measure_emitted",
    "fit_block_len", "fit_modeled_parity_len", "make_single_codec",
    "make_batched_codec", "load_reference_text", "gc_matched_negatives",
    "substitute", "content_hash_bytes", "load_contig_sequence", "P5GRunner",
]
