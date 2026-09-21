"""替换噪声实验（可选的 ECC 阶段）。

Pipeline（ECC 默认**关闭**；必须显式启用）：：

    frame payload -> RS 分块编码 -> DNA codec -> 替换噪声
    -> DNA 解码 -> RS 解码 -> CRC

按替换率报告：recovery rate、bit error rate（BER）、CRC pass
rate，分别在有/无 ECC 以及多个 seed 下统计。

**不**支持插入/删除错误：它们会破坏 4-nt frame
对齐，且不能声称普通 Reed-Solomon 能解决它们。
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

from dna_image.codebook import Codebook
from dna_image.decoder import decode_dna
from dna_image.frame import FrameError, frame_to_nibbles
from dna_image.rs import rs_split_decode, rs_split_encode

__all__ = [
    "apply_substitutions",
    "encode_dna_with_ecc",
    "decode_dna_with_ecc",
    "run_noise_experiment",
    "base_ber",
]

_BASES = "ACGT"


def apply_substitutions(dna: str, rate: float, seed: int) -> str:
    """以 ``rate`` 引入逐碱基替换错误（确定性）。"""
    if not (0.0 <= rate <= 1.0):
        raise ValueError(f"rate 必须在 [0,1]，got {rate}")
    rng = random.Random(seed)
    out = list(dna)
    for i in range(len(out)):
        if rng.random() < rate:
            out[i] = rng.choice([b for b in _BASES if b != out[i]])
    return "".join(out)


def encode_dna_with_ecc(frame_bytes: bytes, codebook: Codebook, parity: int) -> str:
    """frame bytes -> RS 块 -> nibbles -> codebook DNA。"""
    rs_bytes = rs_split_encode(frame_bytes, parity)
    nibbles = frame_to_nibbles(rs_bytes)
    return "".join(codebook.candidates(n)[0] for n in nibbles)


def decode_dna_with_ecc(
    dna: str,
    codebook: Codebook,
    parity: int,
    original_frame_len: int,
) -> Tuple[bool, bytes]:
    """DNA -> nibbles -> bytes -> RS 解码 -> 原始 frame bytes。

    碱基替换可能使 codeword 变成冻结 codebook 之外的
    4-mer（未知 codeword）。该字节随后就是错误的，但 RS(255, k)
    每个块最多可纠正 ``parity//2`` 个错误字节，因此未知 codeword
    被映射为占位 nibble，留给 RS decoder 修复
    （字节对齐得以保留：每 4 nt 仍恰好产生一个 nibble）。
    """
    if len(dna) % 4 != 0:
        return False, b""
    nibbles = bytearray()
    for i in range(0, len(dna), 4):
        try:
            nibbles.append(codebook.nibble_of(dna[i : i + 4]))
        except ValueError:
            nibbles.append(0)  # 占位；RS 会纠正这个字节
    from dna_image.frame import nibbles_to_bytes

    try:
        rs_bytes = nibbles_to_bytes(bytes(nibbles))
    except FrameError:
        return False, b""
    return rs_split_decode(rs_bytes, parity, original_frame_len)


def base_ber(original_dna: str, received_dna: str) -> float:
    if not original_dna:
        return 0.0
    diff = sum(1 for a, b in zip(original_dna, received_dna) if a != b)
    return diff / max(len(original_dna), len(received_dna))


def run_noise_experiment(
    frame_bytes: bytes,
    payload: bytes,
    dna: str,
    codebook: Codebook,
    rates: List[float],
    seeds: List[int],
    parity: int,
) -> Dict:
    """为一张图像运行替换噪声统计表（有/无 ECC）。"""
    frame_len = len(frame_bytes)
    ecc_dna = encode_dna_with_ecc(frame_bytes, codebook, parity)
    rows = []
    for rate in rates:
        for seed in seeds:
            row: Dict = {"rate": rate, "seed": seed}
            # --- 无 ECC ---
            noisy = apply_substitutions(dna, rate, seed)
            row["ber_raw"] = base_ber(dna, noisy)
            try:
                dec = decode_dna(noisy, codebook)
                row["recovered_no_ecc"] = dec.payload == payload
                row["crc_no_ecc"] = dec.crc_ok
            except (ValueError, FrameError):
                row["recovered_no_ecc"] = False
                row["crc_no_ecc"] = False
            # --- 有 ECC ---
            noisy_ecc = apply_substitutions(ecc_dna, rate, seed)
            ok, recovered = decode_dna_with_ecc(noisy_ecc, codebook, parity, frame_len)
            row["recovered_ecc"] = ok and recovered == frame_bytes
            row["crc_ecc"] = row["recovered_ecc"]
            row["dna_len_no_ecc"] = len(dna)
            row["dna_len_ecc"] = len(ecc_dna)
            rows.append(row)
    return {"frame_len": frame_len, "parity": parity, "rows": rows}
