"""独立 MVP 流水线的实验编排。

本模块把 CIFAR 灰度化、VQ-VAE、帧协议和定点整数 range codec 串联在一起，
并提供实验脚本和测试使用的基线模型工厂。
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .baselines import MarkovModel, UniformModel, fixed_2bit_decode, fixed_2bit_encode
from .cifar import load_image_gray, rgb_to_gray
from .codec import DNADecoder, DNAEncoder, _HEADER_DNA_LEN
from .constraints import ConstraintConfig, allowed_base_renormalization
from .dna_lm import DNA_LM, DNALMScorer
from .frame import Frame, pack_frame, parse_frame
from .quantization import TOTAL_FREQUENCY, quantize_frequencies


def latent_to_bytes(indices) -> bytes:
    vals = torch.as_tensor(indices).detach().to(device="cpu", dtype=torch.long).reshape(-1)
    if vals.numel() != 64:
        raise ValueError("latent indices must contain exactly 64 values")
    if bool((vals < 0).any()) or bool((vals > 255).any()):
        raise ValueError("latent indices must be in [0,255]")
    return bytes(int(x) for x in vals.tolist())


def bytes_to_latent(raw: bytes) -> torch.Tensor:
    data = bytes(raw)
    if len(data) != 64:
        raise ValueError("latent payload must be exactly 64 bytes")
    return torch.tensor(list(data), dtype=torch.long).reshape(8, 8)

RANGE_MODELS = ("uniform_range", "markov6_range", "markov8_range",
                "dna_lm_range", "calibrated_dna_lm_range")
ALL_MODELS = ("fixed_2bit_uniform",) + RANGE_MODELS


def gray_to_tensor(gray: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(gray, dtype=np.float32) / 255.0).unsqueeze(0).unsqueeze(0)


@torch.no_grad()
def encode_latent(model, gray: np.ndarray) -> torch.Tensor:
    model.eval()
    return model.encode(gray_to_tensor(gray))[0].cpu()


@torch.no_grad()
def decode_latent(model, indices: torch.Tensor) -> np.ndarray:
    model.eval()
    out = model.decode(indices)
    if out.ndim == 4:
        out = out[0, 0]
    elif out.ndim == 3:
        out = out[0]
    out = out.cpu().numpy()
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def build_frame_bytes(indices, *, image_id: int = 0, width: int = 32, height: int = 32,
                      ecc_parity: int = 0) -> bytes:
    payload = latent_to_bytes(indices)
    return pack_frame(payload, image_id=image_id, width=width, height=height,
                      codec_id=1, payload_type=0, ecc_parity=ecc_parity)


def parse_frame_indices(frame_bytes: bytes, *, ecc_parity: int = 0):
    frame = parse_frame(frame_bytes, ecc_parity=ecc_parity or None)
    indices = bytes_to_latent(frame.payload)
    return frame, indices


class ProbabilityModelFactory:
    """按需创建全新的、参数完全相同的概率模型。"""

    def __init__(self, spec: str, *, lm_checkpoint: Optional[str] = None,
                 calibration=None, markov_sequence: Optional[str] = None,
                 markov_order: int = 6, context_window: int = 2048,
                 device: str = "cpu", temperature: float = 1.0, seed: int = 42):
        if spec not in RANGE_MODELS:
            raise ValueError("unsupported range model spec: " + str(spec))
        self.spec = spec
        self.device = device
        self.temperature = temperature
        self.calibration = calibration
        self.context_window = int(context_window)
        self._lm: Optional[DNA_LM] = None
        if spec in ("dna_lm_range", "calibrated_dna_lm_range"):
            if not lm_checkpoint:
                raise ValueError("DNA LM model spec requires a checkpoint")
            self._lm = DNA_LM.load_checkpoint(lm_checkpoint, map_location="cpu")
            self._lm.to(device).eval()
        if spec == "markov6_range":
            self.markov = MarkovModel(markov_sequence or "", order=6)
        elif spec == "markov8_range":
            self.markov = MarkovModel(markov_sequence or "", order=8)
        else:
            self.markov = None

    def create(self):
        if self.spec == "uniform_range":
            return UniformModel()
        if self.spec in ("markov6_range", "markov8_range"):
            return self.markov
        calibration = self.calibration if self.spec == "calibrated_dna_lm_range" else None
        return DNALMScorer(self._lm, context_window=self.context_window,
                           temperature=self.temperature, calibration=calibration,
                           device=self.device)

    def metadata(self) -> dict:
        meta = {"spec": self.spec, "context_window": self.context_window,
                "temperature": self.temperature, "total_frequency": TOTAL_FREQUENCY}
        if self._lm is not None:
            meta["lm_config"] = self._lm.config_dict()
            meta["lm_parameters"] = self._lm.parameter_count()
        if self.calibration is not None:
            meta["calibration"] = self.calibration.metadata()
        return meta


def make_constraints(**kwargs) -> ConstraintConfig:
    return ConstraintConfig(**kwargs)


def encode_payload(payload: bytes, spec: str, factory: Optional[ProbabilityModelFactory],
                   constraints: Optional[ConstraintConfig] = None,
                   total: int = TOTAL_FREQUENCY) -> str:
    if spec == "fixed_2bit_uniform":
        return fixed_2bit_encode(payload)
    if factory is None:
        raise ValueError("range model spec requires a factory")
    encoder = DNAEncoder(factory.create(), constraints, total)
    return encoder.encode(payload)


def decode_payload(dna: str, spec: str, factory: Optional[ProbabilityModelFactory],
                   constraints: Optional[ConstraintConfig] = None,
                   total: int = TOTAL_FREQUENCY) -> bytes:
    if spec == "fixed_2bit_uniform":
        return fixed_2bit_decode(dna)
    if factory is None:
        raise ValueError("range model spec requires a factory")
    decoder = DNADecoder(factory.create(), constraints, total)
    return decoder.decode(dna)


def body_ideal_bits(model, dna: str, constraints: Optional[ConstraintConfig],
                    total: int = TOTAL_FREQUENCY) -> Dict[str, float]:
    """同一模型下 range-coded 主体的交叉熵比特数。"""
    cfg = constraints or ConstraintConfig()
    body = dna[_HEADER_DNA_LEN:]
    if any(c not in "ACGT" for c in body):
        raise ValueError("body contains illegal bases")
    bits = 0.0
    prefix = ""
    for ch in body:
        probs = model.probabilities(prefix)
        probs = allowed_base_renormalization(probs, prefix, cfg)
        table = quantize_frequencies(probs, total)
        freq = int(table[ch]) if isinstance(table, dict) else int(table["ACGT".index(ch)])
        if freq <= 0:
            return {"bits": float("inf"), "bases": len(body), "bits_per_nt": float("inf")}
        bits += math.log2(total / freq)
        prefix += ch
    n = len(body)
    return {"bits": bits, "bases": n, "bits_per_nt": bits / n if n else float("nan")}


@dataclass
class ImageResult:
    image_id: int
    model_spec: str
    frame_bytes: int
    dna_length: int
    latent_exact: bool
    frame_exact: bool
    crc_ok: bool
    latent_bits: int = 64 * 8
    ideal_bits_per_nt: float = float("nan")
    encode_seconds: float = 0.0
    decode_seconds: float = 0.0

    @property
    def bits_per_nt_frame(self) -> float:
        return self.frame_bytes * 8 / self.dna_length if self.dna_length else float("nan")

    @property
    def bits_per_nt_latent(self) -> float:
        return self.latent_bits / self.dna_length if self.dna_length else float("nan")

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["bits_per_nt_frame"] = self.bits_per_nt_frame
        d["bits_per_nt_latent"] = self.bits_per_nt_latent
        return d


def run_image(model_vq, gray: np.ndarray, index: int, spec: str,
              factory: Optional[ProbabilityModelFactory],
              constraints: Optional[ConstraintConfig] = None,
              ecc_parity: int = 0, measure_ideal: bool = False,
              total: int = TOTAL_FREQUENCY) -> Tuple[ImageResult, str]:
    indices = encode_latent(model_vq, gray)
    frame_bytes = build_frame_bytes(indices, image_id=index, ecc_parity=ecc_parity)
    t0 = time.time()
    dna = encode_payload(frame_bytes, spec, factory, constraints, total)
    t1 = time.time()
    recovered = decode_payload(dna, spec, factory, constraints, total)
    t2 = time.time()
    frame, decoded_indices = parse_frame_indices(recovered, ecc_parity=ecc_parity)
    latent_exact = bool(torch.equal(indices, decoded_indices))
    ideal = float("nan")
    if measure_ideal and spec != "fixed_2bit_uniform":
        ideal = body_ideal_bits(factory.create(), dna, constraints, total)["bits_per_nt"]
    result = ImageResult(image_id=index, model_spec=spec, frame_bytes=len(frame_bytes),
                         dna_length=len(dna), latent_exact=latent_exact,
                         frame_exact=recovered == frame_bytes, crc_ok=True,
                         ideal_bits_per_nt=ideal, encode_seconds=t1 - t0, decode_seconds=t2 - t1)
    return result, dna


def save_dna_fasta(path: str | Path, dna: str, name: str, width: int = 80) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        fh.write(">" + name + "\n")
        for i in range(0, len(dna), width):
            fh.write(dna[i:i + width] + "\n")
    return out


def read_dna_fasta(path: str | Path) -> Tuple[str, str]:
    name = ""
    parts: List[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                name = line[1:].strip()
            else:
                parts.append(line.upper())
    return name, "".join(parts)


__all__ = [
    "ALL_MODELS", "RANGE_MODELS", "gray_to_tensor", "encode_latent", "decode_latent",
    "build_frame_bytes", "parse_frame_indices", "ProbabilityModelFactory",
    "make_constraints", "encode_payload", "decode_payload", "body_ideal_bits",
    "ImageResult", "run_image", "save_dna_fasta", "read_dna_fasta",
]
