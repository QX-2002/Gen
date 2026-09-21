"""Reference-template（"camouflage"）编码：DNA 跟随公开的 reference
窗口，而 payload 搭载在一组公开且确定性的自由位置上。

动机（用户需求）：普通 codec 的输出在统计上
接近 T2T，但位置上与 reference 无关，因此 aligner（bwa /
minimap2）无法比对。本模式改为让生成的 DNA 约 90-93%
与某个固定 reference locus 相同，minimap2 便将其接受为真实
比对（已验证：90% identity -> `-x asm20` 下 mapq ~28）。

Design
------
* Template T：T2T reference 中一段公开、固定、不含 N、长度为 L 的窗口。
* Free positions：由公开 seed 确定性选取的 [0, L) 内 F 个
  位置（`random.sample`）；其余每个位置必须与 template 相同。
* 每个 free position 携带 2 bits（A=00 C=01 G=10 T=11）。
* Payload 字节用公开 PRNG keystream（seed2）做 XOR whitening，使
  free-position 符号近似均匀 -> 期望 identity
  为 ``1 - 0.75 * F / L``，与图像内容无关。
* Frame = 1046 bytes = 8368 bits -> F = 4184 个 free positions。取
  L = 41,840 nt：期望 identity 92.5%，最坏情况（所有 free positions
  都不匹配）为 90.0% -- 仍可比对。

Reversibility / decoding
------------------------
解码**只需** DNA + 公开协议常量（L、F、seeds、
base map）：读取 free positions、去除 whitening、重组 frame 并
校验 CRC32。无需 template 序列、无需模型、无需原始图像
（template 仅保证可比对性）。

输出仍是用于存储/演示的 "logical DNA"：它不是
生物学主张；在 ~90-93% identity 下，它类似远缘灵长类
序列，而非同一个体的人类 DNA（后者需要 ~99.9% identity 和
megabase 级长度）。
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List

from dna_image.frame import pack_frame, unpack_frame

__all__ = [
    "CamouflageConfig",
    "pick_free_positions",
    "encode_camouflage",
    "decode_camouflage",
    "measure_identity",
]

_BASE2VAL = {"A": 0, "C": 1, "G": 2, "T": 3}
_VAL2BASE = "ACGT"


@dataclass(frozen=True)
class CamouflageConfig:
    """reference-template 模式的公开协议常量。"""

    length: int = 41_840          # DNA 长度 == template 窗口长度
    n_free: int = 4_184           # free positions（F）；每个 2 bits
    free_seed: int = 20260902     # -> free-position 集合
    white_seed: int = 777         # -> payload whitening 密钥流
    base_map: str = "ACGT"        # 值 0..3 -> base

    @property
    def payload_bytes(self) -> int:
        return (self.n_free * 2) // 8

    @property
    def expected_identity(self) -> float:
        return 1.0 - 0.75 * self.n_free / self.length

    @property
    def worst_case_identity(self) -> float:
        return 1.0 - self.n_free / self.length


def pick_free_positions(length: int, n_free: int, seed: int) -> List[int]:
    """确定性、公开的 free-position 集合（升序）。"""
    if n_free > length:
        raise ValueError("n_free 不能大于 length")
    rng = random.Random(seed)
    return sorted(rng.sample(range(length), n_free))


def _whitening_keystream(n_bytes: int, seed: int) -> bytes:
    rng = random.Random(seed)
    return bytes(rng.randrange(256) for _ in range(n_bytes))


def encode_camouflage(
    frame_bytes: bytes, template: str, cfg: CamouflageConfig = CamouflageConfig()
) -> str:
    """将 frame payload 放入 template 副本的 free positions。"""
    if len(template) != cfg.length:
        raise ValueError(f"模板长度 {len(template)} != cfg.length {cfg.length}")
    if len(frame_bytes) != cfg.payload_bytes:
        raise ValueError(
            f"frame {len(frame_bytes)} bytes != 容量 {cfg.payload_bytes} bytes"
        )
    free = pick_free_positions(cfg.length, cfg.n_free, cfg.free_seed)
    key = _whitening_keystream(len(frame_bytes), cfg.white_seed)
    whitened = bytes(a ^ k for a, k in zip(frame_bytes, key))

    out = list(template)
    for j, pos in enumerate(free):
        byte_idx = (j * 2) // 8
        shift = 6 - ((j * 2) % 8)
        sym = (whitened[byte_idx] >> shift) & 0x03
        out[pos] = _VAL2BASE[sym]
    return "".join(out)


def decode_camouflage(
    dna: str, cfg: CamouflageConfig = CamouflageConfig(), verify_template: str = ""
) -> bytes:
    """从 DNA 恢复 frame（payload 不需要 template）。"""
    if len(dna) != cfg.length:
        raise ValueError(f"DNA 长度 {len(dna)} != cfg.length {cfg.length}")
    free = pick_free_positions(cfg.length, cfg.n_free, cfg.free_seed)
    n_bytes = cfg.payload_bytes
    out = bytearray(n_bytes)
    for j, pos in enumerate(free):
        base = dna[pos]
        if base not in _BASE2VAL:
            raise ValueError(f"非法碱基 {base!r} @ {pos}")
        sym = _BASE2VAL[base]
        byte_idx = (j * 2) // 8
        shift = 6 - ((j * 2) % 8)
        out[byte_idx] |= sym << shift
    key = _whitening_keystream(n_bytes, cfg.white_seed)
    frame = bytes(b ^ k for b, k in zip(out, key))
    # 结构校验（可选的 template 交叉检查）
    if verify_template:
        if len(verify_template) != cfg.length:
            raise ValueError("verify_template 长度不一致")
        for i, (d, t) in enumerate(zip(dna, verify_template)):
            if i not in free and d != t:
                raise ValueError(f"固定位置 {i} 与模板不一致（DNA 被修改）")
    return frame


def measure_identity(dna: str, template: str) -> float:
    if len(dna) != len(template):
        raise ValueError("长度不一致")
    n = len(dna)
    matches = sum(1 for a, b in zip(dna, template) if a == b)
    return matches / n


# 便捷函数：frame <-> image 辅助函数复用普通 codec 的 frame 协议
def frame_of_image(gray_bytes: bytes, image_id: int) -> bytes:
    return pack_frame(gray_bytes, image_id)
