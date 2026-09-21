"""Encoder：image -> 灰度图 -> frame -> nibbles -> DNA（经由 search）。"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

from dna_image.cifar import load_image_gray
from dna_image.codebook import Codebook, ensure_default_codebook
from dna_image.constraints import ConstraintsConfig
from dna_image.frame import pack_frame, frame_to_nibbles
from dna_image.grayscale import gray_to_bytes
from dna_image.scorer import DnaScorer
from dna_image.search import SearchConfig, SearchResult, run_search

__all__ = [
    "EncodedResult",
    "encode_image",
    "encode_frame",
    "fixed_2bit_encode",
    "dna_checksum",
]

_BIT2BASE = {"00": "A", "01": "C", "10": "G", "11": "T"}
_BASE2BIT = {v: k for k, v in _BIT2BASE.items()}


def dna_checksum(dna: str) -> str:
    return hashlib.sha256(dna.encode("ascii")).hexdigest()


@dataclass
class EncodedResult:
    split: str
    image_id: int
    method: str
    dna: str
    frame_bytes: bytes
    gray_bytes: bytes
    search: Optional[SearchResult] = None
    sidecar: Dict = field(default_factory=dict)
    elapsed_s: float = 0.0

    def to_sidecar(self, extra: Optional[Dict] = None) -> Dict:
        d = dict(extra or {})
        d.update(
            {
                "split": self.split,
                "image_id": self.image_id,
                "method": self.method,
                "dna_length": len(self.dna),
                "dna_checksum": dna_checksum(self.dna),
                "frame_bytes": len(self.frame_bytes),
                "payload_bytes": len(self.gray_bytes),
                "bits_per_nt": (len(self.frame_bytes) * 8) / len(self.dna) if self.dna else None,
                "elapsed_s": round(self.elapsed_s, 4),
            }
        )
        if self.search is not None:
            st = self.search.stats
            d["search"] = {
                "score_breakdown": self.search.score_breakdown,
                "stats": {
                    k: v for k, v in st.items() if k != "per_step"
                },
            }
        return d


def fixed_2bit_encode(data: bytes) -> str:
    """基线 codec：2 bits/nt，00->A 01->C 10->G 11->T（仅用于对比）。"""
    out = []
    for b in data:
        out.append(_BIT2BASE[f"{b >> 6 & 3:02b}"])
        out.append(_BIT2BASE[f"{b >> 4 & 3:02b}"])
        out.append(_BIT2BASE[f"{b >> 2 & 3:02b}"])
        out.append(_BIT2BASE[f"{b & 3:02b}"])
    return "".join(out)


def encode_frame(
    frame_bytes: bytes,
    method: str,
    codebook: Codebook,
    search_cfg: SearchConfig,
    scorer: Optional[DnaScorer] = None,
    constraints: Optional[ConstraintsConfig] = None,
) -> SearchResult:
    """用给定 method 将 frame 字节串编码为 DNA。"""
    if method == "fixed_2bit":
        dna = fixed_2bit_encode(frame_bytes)
        return SearchResult(
            dna=dna,
            score_breakdown={"method": "fixed_2bit", "lm_sum_logprob": 0.0},
            stats={"n_steps": len(frame_bytes) * 4, "dna_length": len(dna)},
        )
    nibbles = frame_to_nibbles(frame_bytes)
    return run_search(nibbles, codebook, search_cfg, scorer=scorer, constraints=constraints)


def encode_image(
    split: str,
    image_id: int,
    method: str,
    codebook: Optional[Codebook] = None,
    search_cfg: Optional[SearchConfig] = None,
    scorer: Optional[DnaScorer] = None,
    constraints: Optional[ConstraintsConfig] = None,
    width: int = 32,
    height: int = 32,
    ecc_enabled: bool = False,
) -> EncodedResult:
    """完整流水线：CIFAR image -> 灰度图 -> frame -> DNA。"""
    t0 = time.time()
    if codebook is None:
        codebook = ensure_default_codebook()
    if search_cfg is None:
        search_cfg = SearchConfig(method=method)
    else:
        search_cfg.method = method

    gray = load_image_gray(split, image_id)
    payload = gray_to_bytes(gray)
    frame_bytes = pack_frame(
        payload, image_id, width=width, height=height, flags=1 if ecc_enabled else 0
    )
    search = encode_frame(
        frame_bytes, method, codebook, search_cfg, scorer=scorer, constraints=constraints
    )
    return EncodedResult(
        split=split,
        image_id=image_id,
        method=method,
        dna=search.dna,
        frame_bytes=frame_bytes,
        gray_bytes=payload,
        search=search,
        elapsed_s=time.time() - t0,
    )


def save_encoded(
    result: EncodedResult,
    run_id: str,
    out_root: str = "artifacts/encoded",
    extra_sidecar: Optional[Dict] = None,
    fasta_width: int = 80,
) -> Dict[str, Path]:
    """写入 ``<split>_<image_id>_<method>[_bs<B>].fasta`` + ``.json``。"""
    out_dir = Path(out_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    beam = None
    if result.search is not None:
        beam = result.search.score_breakdown.get("beam_size")
    base = f"{result.split}_{result.image_id}_{result.method}"
    if beam is not None:
        base += f"_bs{beam}"
    fasta_path = out_dir / f"{base}.fasta"
    json_path = out_dir / f"{base}.json"

    dna = result.dna
    lines = [dna[i : i + fasta_width] for i in range(0, len(dna), fasta_width)]
    with open(fasta_path, "w", encoding="ascii") as f:
        f.write(f">cifar_{result.split}_{result.image_id} method={result.method}\n")
        f.write("\n".join(lines))
        f.write("\n")

    sidecar = result.to_sidecar(extra_sidecar)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(sidecar, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return {"fasta": fasta_path, "json": json_path}
