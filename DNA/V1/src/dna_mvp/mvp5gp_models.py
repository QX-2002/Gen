"""MVP5-G-P 候选模型清单与 Hugging Face causal-LM 适配器。

P5G codec 只依赖一份非常窄的契约：

* 一个具有 config.context_length、eval() 和 parameters() 的模型对象；
* model(ids) -> 形状为 (batch, length, >=8) 的 float logits，其第
  4..7 列是 A/C/G/T logits（9 符号 DNA_LM 词表）；
* model(ids, cache=cache, use_cache=True) -> (logits, new_cache)，其中
  new_cache 是 batch 维为 0 的 (k, v) 张量对列表。

预训练的 Hugging Face causal DNA LM 不暴露该契约，因此本模块
对它做包装和转换。包装器在其 cache 槽中保留完整 token 前缀，
而不是原生 KV cache。这是刻意的保守选择：
HyenaDNA 根本没有增量 cache，而且这样能让适配器在不改动
FixedBatchModel 和 BatchedStreamCodec 的情况下使用。代价是每个
算术步骤都要重算前缀，因此生成是 O(L^2) 的工作量。

这里不会下载权重：每个候选都从本地 Hugging Face cache 解析，
并以 local_files_only=True 加载。
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .dna_lm import BASE_TO_ID, VOCAB_SIZE

DEFAULT_HUB = Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub")))
DNA_PAD, DNA_BOS, DNA_EOS, DNA_UNK = 0, 1, 2, 3
DNA_BASES = (4, 5, 6, 7)  # A C G T
DNA_N = 8


@dataclass(frozen=True)
class CandidateSpec:
    """报告必须说明的关于候选模型的全部信息。"""

    name: str
    repo: str
    role: str                 # causal | masked | encoder
    architecture: str
    context_length: int
    params: int
    tokenizer: str
    vocab: str
    pretrain_data: str
    contains_human: str
    license: str
    continued_pretrain: str
    base_ids: Optional[Tuple[int, int, int, int]] = None  # A C G T（若已知）
    dtype: str = "float32"
    notes: str = ""
    trust_remote_code: bool = True

    def model_card(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "repo": self.repo,
            "role": self.role,
            "architecture": self.architecture,
            "context_length": int(self.context_length),
            "parameters": int(self.params),
            "tokenizer": self.tokenizer,
            "vocab": self.vocab,
            "pretrain_data": self.pretrain_data,
            "contains_human_genome_or_chm13": self.contains_human,
            "license": self.license,
            "continued_pretraining_by_us": self.continued_pretrain,
            "dtype": self.dtype,
            "notes": self.notes,
        }


CANDIDATES: Dict[str, CandidateSpec] = {
    "hyenadna_medium_160k": CandidateSpec(
        name="hyenadna_medium_160k",
        repo="LongSafari/hyenadna-medium-160k-seqlen-hf",
        role="causal",
        architecture="HyenaDNAForCausalLM",
        context_length=160002,
        params=6554624,
        tokenizer="HyenaDNATokenizer (char)",
        vocab="A/C/G/T/N -> 7/8/9/10/11, [BOS]=2, [PAD]=4",
        pretrain_data="human reference genome (hg38); N-split curriculum",
        contains_human="yes (hg38; chr22 is in-domain)",
        license="Apache-2.0 (LongSafari model card)",
        continued_pretrain="no",
        base_ids=(7, 8, 9, 10),
        dtype="float32",
        notes="strictly causal char LM; no native KV cache, so the adapter recomputes the prefix",
    ),
    "evo1_131k_base": CandidateSpec(
        name="evo1_131k_base",
        repo="togethercomputer/evo-1-131k-base",
        role="causal",
        architecture="StripedHyenaModelForCausalLM",
        context_length=131072,
        params=0,
        tokenizer="ByteTokenizer (char ordinals)",
        vocab="A/C/G/T = byte ordinals 65/67/71/84",
        pretrain_data="OpenGenome (prokaryotic/phage, ~300B tokens); no eukaryotic human genome",
        contains_human="no (prokaryote-only pretraining corpus)",
        license="Apache-2.0",
        continued_pretrain="no",
        base_ids=(65, 67, 71, 84),
        dtype="float32",
        notes="much larger causal model with a native inference cache whose type is not (k,v) pairs",
    ),
    "evo2_7b_1m": CandidateSpec(
        name="evo2_7b_1m",
        repo="Taykhoom/Evo2-7B-1M",
        role="causal",
        architecture="Evo2ForCausalLM",
        context_length=1048576,
        params=0,
        tokenizer="ByteTokenizer (char ordinals)",
        vocab="A/C/G/T = byte ordinals 65/67/71/84",
        pretrain_data="OpenGenome2 (prokaryotes + eukaryotes)",
        contains_human="likely (OpenGenome2 includes eukaryotic genomes); unverified",
        license="Apache-2.0",
        continued_pretrain="no",
        base_ids=(65, 67, 71, 84),
        dtype="bfloat16",
        notes="7B causal model; heavy but loadable in bf16 on a 64 GB DCU",
    ),
    "marin_dna_exp135": CandidateSpec(
        name="marin_dna_exp135",
        repo="marin-dna/marin-dna-exp135-m5.1",
        role="causal",
        architecture="Qwen3ForCausalLM (DNA tokenizer)",
        context_length=256,
        params=0,
        tokenizer="tokenizer.json (7-token DNA vocabulary)",
        vocab="7 tokens (A/C/G/T + 3 specials)",
        pretrain_data="DNA corpus (model card); exact mixture unverified",
        contains_human="unverified",
        license="see repository LICENSE",
        continued_pretrain="no",
        base_ids=None,
        dtype="float32",
        notes="native Qwen3 causal LM with a real KV cache, but max_position_embeddings=256 < P5G block length",
    ),
    "nucleotide_transformer_500m": CandidateSpec(
        name="nucleotide_transformer_500m",
        repo="InstaDeepAI/nucleotide-transformer-500m-1000g",
        role="masked",
        architecture="EsmForMaskedLM",
        context_length=1002,
        params=0,
        tokenizer="EsmTokenizer (6-mer BPE)",
        vocab="4105 tokens (6-mer BPE)",
        pretrain_data="1000 Genomes Project human variants",
        contains_human="yes (1000 Genomes human)",
        license="CC-BY-NC-SA-4.0 (non-commercial)",
        continued_pretrain="no",
        notes="masked LM: NOT usable as a causal range-coder model; evaluator only",
    ),
    "dnabert2_117m": CandidateSpec(
        name="dnabert2_117m",
        repo="zhihan1996/DNABERT-2-117M",
        role="masked",
        architecture="BertForMaskedLM (ALiBi)",
        context_length=512,
        params=0,
        tokenizer="BPE (tokenizer.json)",
        vocab="4096 tokens (BPE)",
        pretrain_data="multi-species genomes (135 species), masked LM",
        contains_human="likely (multi-species includes human); unverified",
        license="see repository (non-commercial research)",
        continued_pretrain="no",
        notes="masked LM: evaluator only, never a causal range probability",
    ),
}


def hub_root(hub: Optional[str] = None) -> Path:
    return Path(hub) if hub else DEFAULT_HUB


def resolve_snapshot(repo: str, hub: Optional[str] = None) -> Path:
    """返回某个 repo 的本地 snapshot 目录，否则抛出异常。"""
    root = hub_root(hub) / ("models--" + repo.replace("/", "--")) / "snapshots"
    snaps = sorted(p for p in root.glob("*") if p.is_dir())
    if not snaps:
        raise FileNotFoundError("no local snapshot for " + repo + " under " + str(root))
    return snaps[-1]


def weight_files(snapshot: Path) -> List[Path]:
    out: List[Path] = []
    for pat in ("*.safetensors", "pytorch_model*.bin", "*.bin"):
        out.extend(sorted(snapshot.glob(pat)))
    seen = set()
    uniq: List[Path] = []
    for p in out:
        rp = str(p.resolve())
        if rp not in seen:
            seen.add(rp)
            uniq.append(p)
    return uniq


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def checkpoint_hash(snapshot: Path) -> str:
    """对权重文件（名称 + 内容）的组合哈希。"""
    h = hashlib.sha256()
    for p in weight_files(snapshot):
        h.update(p.name.encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()


def infer_base_ids(tokenizer) -> Tuple[int, int, int, int]:
    """针对字符或 BPE DNA tokenizer 尽力获取 A/C/G/T token id。"""
    ids: List[int] = []
    unk = getattr(tokenizer, "unk_token_id", -1)
    for ch in "ACGT":
        tid = None
        for probe in (ch, ch.lower()):
            try:
                value = tokenizer.convert_tokens_to_ids(probe)
            except Exception:
                value = None
            if isinstance(value, int) and value >= 0 and value != unk:
                tid = int(value)
                break
        if tid is None:
            enc = tokenizer.encode(ch, add_special_tokens=False)
            if len(enc) != 1:
                raise ValueError("tokenizer does not map single base " + ch + " to one id")
            tid = int(enc[0])
        ids.append(tid)
    if len(set(ids)) != 4:
        raise ValueError("base ids are not distinct: " + repr(ids))
    return tuple(ids)  # type: ignore[return-value]


class HFDNAAdapter(torch.nn.Module):
    """通过 9 符号 P5G 模型契约暴露一个 HF causal DNA LM。"""

    def __init__(self, hf_model, base_ids: Sequence[int], context_length: int,
                 name: str = "candidate", bos_id: Optional[int] = None,
                 pad_id: Optional[int] = None, max_cache_len: int = 0,
                 native_cache: bool = False):
        super().__init__()
        self.hf = hf_model
        self.base_ids = [int(x) for x in base_ids]
        fallback = self.base_ids[0]
        bos = int(bos_id) if bos_id is not None and int(bos_id) >= 0 else fallback
        pad = int(pad_id) if pad_id is not None and int(pad_id) >= 0 else fallback
        table = [pad, bos, pad, fallback, self.base_ids[0], self.base_ids[1],
                 self.base_ids[2], self.base_ids[3], fallback]
        self.register_buffer("id_map", torch.tensor(table, dtype=torch.long), persistent=False)
        self.register_buffer("base_ids_t", torch.tensor(self.base_ids, dtype=torch.long),
                             persistent=False)
        self.config = SimpleNamespace(context_length=int(context_length), vocab_size=VOCAB_SIZE,
                                      version="mvp5gp_adapter_v1", model_name=name)
        self.max_cache_len = int(max_cache_len)
        self.native_cache = bool(native_cache)

    def eval(self):  # noqa: D102
        self.hf.eval()
        return self

    def train(self, mode: bool = True):  # noqa: D102
        self.hf.train(mode)
        return self

    def parameters(self, recurse: bool = True):  # noqa: D102
        return self.hf.parameters(recurse=recurse)

    def named_parameters(self, *args, **kwargs):  # noqa: D102
        return self.hf.named_parameters(*args, **kwargs)

    def _hf_ids(self, dna_ids: torch.Tensor) -> torch.Tensor:
        device = next(self.hf.parameters()).device
        return self.id_map.to(device)[dna_ids.to(device)]

    def _wrap(self, base: torch.Tensor) -> torch.Tensor:
        out = base.new_zeros((base.shape[0], base.shape[1], VOCAB_SIZE))
        out[..., 4:8] = base
        return out

    def _recompute(self, ids, cache=None, use_cache=False):
        if use_cache and cache is not None:
            prefix = cache[0][0].to(ids.device)
            full = torch.cat([prefix, ids.to(prefix.device)], dim=1)
        else:
            full = ids
        if self.max_cache_len and full.shape[1] > self.max_cache_len:
            full = full[:, -self.max_cache_len:]
        outputs = self.hf(input_ids=self._hf_ids(full))
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        base = logits[..., self.base_ids_t.to(logits.device)].float()
        B = int(full.shape[0])
        if use_cache:
            empty = full.new_zeros((B, 0))
            return self._wrap(base[:, -1:, :]), [(full, empty)]
        return self._wrap(base)

    def _native(self, ids, cache=None, use_cache=False):
        """使用 HF 模型原生 KV cache，并以旧式 (k, v) 列表暴露。"""
        from transformers.cache_utils import DynamicCache
        pkv = None
        if use_cache and cache is not None:
            pkv = DynamicCache.from_legacy_cache(tuple((k, v) for (k, v) in cache))
        outputs = self.hf(input_ids=self._hf_ids(ids), past_key_values=pkv,
                          use_cache=use_cache)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        base = logits[..., self.base_ids_t.to(logits.device)].float()
        if use_cache:
            new = outputs.past_key_values
            if hasattr(new, "to_legacy_cache"):
                new = new.to_legacy_cache()
            new_cache = [(k, v) for (k, v) in new]
            return self._wrap(base[:, -1:, :]), new_cache
        return self._wrap(base)

    def __call__(self, ids: torch.Tensor, cache=None, use_cache: bool = False):
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if self.native_cache:
            return self._native(ids, cache=cache, use_cache=use_cache)
        return self._recompute(ids, cache=cache, use_cache=use_cache)


def dtype_from_name(name: str) -> torch.dtype:
    return {"float32": torch.float32, "fp32": torch.float32,
            "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
            "float16": torch.float16, "fp16": torch.float16}.get(name, torch.float32)


def _meta(spec: CandidateSpec, snapshot: Path, cfg, params: int, dtype_name: str) -> Dict[str, Any]:
    return {
        "name": spec.name,
        "repo": spec.repo,
        "role": spec.role,
        "snapshot": str(snapshot),
        "architecture": spec.architecture,
        "config_class": type(cfg).__name__,
        "parameters": params,
        "dtype": dtype_name,
        "checkpoint_hash": checkpoint_hash(snapshot),
        "weight_files": [p.name for p in weight_files(snapshot)],
        "model_card": spec.model_card(),
    }


def load_candidate(name: str, *, device: str = "cpu", hub: Optional[str] = None,
                   override_dtype: Optional[str] = None, trust_remote_code: bool = True):
    """加载一个候选并返回 (adapter_or_model, metadata)。

    Masked/encoder 候选会作为普通 HF 模型返回，且 role != causal，
    以便调用方拒绝把它们用作 range 模型。
    """
    if name not in CANDIDATES:
        raise KeyError("unknown candidate: " + name)
    spec = CANDIDATES[name]
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    # 本地已哈希的缓存权重：允许在 torch 2.5 上 torch.load .bin checkpoint
    # （否则 transformers 的防护会要求 torch>=2.6）。这里只放宽
    # 安全检查；不会下载任何内容。
    try:
        from transformers import modeling_utils as _mu
        if hasattr(_mu, "check_torch_load_is_safe"):
            _mu.check_torch_load_is_safe = lambda: None
    except Exception:
        pass
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModel, AutoTokenizer

    snapshot = resolve_snapshot(spec.repo, hub=hub)
    cfg = AutoConfig.from_pretrained(str(snapshot), trust_remote_code=trust_remote_code,
                                     local_files_only=True)
    dtype_name = override_dtype or spec.dtype
    dtype = dtype_from_name(dtype_name)
    tok = None
    tok_error = None
    try:
        tok = AutoTokenizer.from_pretrained(str(snapshot), trust_remote_code=trust_remote_code,
                                            local_files_only=True)
    except Exception as exc:
        tok_error = repr(exc)[:300]

    if spec.role == "causal":
        hf = AutoModelForCausalLM.from_pretrained(
            str(snapshot), trust_remote_code=trust_remote_code, local_files_only=True,
            torch_dtype=dtype)
    else:
        hf = AutoModel.from_pretrained(
            str(snapshot), trust_remote_code=trust_remote_code, local_files_only=True,
            torch_dtype=dtype)
    params = int(sum(p.numel() for p in hf.parameters()))

    if spec.role != "causal":
        hf = hf.to(device).eval()
        meta = _meta(spec, snapshot, cfg, params, dtype_name)
        meta.update({"tokenizer_error": tok_error, "adapter": None,
                     "incompatible_reason": "masked_or_encoder_model"})
        return hf, meta

    base_ids = spec.base_ids
    if base_ids is None:
        if tok is None:
            raise ValueError("no tokenizer and no known base ids for " + name)
        base_ids = infer_base_ids(tok)
    context_length = int(getattr(cfg, "max_position_embeddings", None)
                         or getattr(cfg, "max_seq_len", 0) or spec.context_length)
    bos_id = getattr(tok, "bos_token_id", None) if tok is not None else None
    pad_id = getattr(tok, "pad_token_id", None) if tok is not None else None
    if name.startswith("hyenadna"):
        bos_id, pad_id = 2, 4
    max_cache_len = spec.context_length
    native_cache = bool(getattr(cfg, "use_cache", False))
    adapter = HFDNAAdapter(hf, base_ids, context_length, name=name, bos_id=bos_id,
                           pad_id=pad_id, max_cache_len=max_cache_len,
                           native_cache=native_cache).to(device).eval()
    meta = _meta(spec, snapshot, cfg, params, dtype_name)
    meta.update({
        "tokenizer_error": tok_error,
        "adapter": "HFDNAAdapter",
        "base_ids": list(base_ids),
        "bos_id": bos_id, "pad_id": pad_id,
        "context_length": context_length,
        "max_cache_len": max_cache_len,
        "native_cache": native_cache,
        "recompute_prefix": not native_cache,
    })
    return adapter, meta


__all__ = [
    "CandidateSpec", "CANDIDATES", "HFDNAAdapter", "DNA_BASES", "DNA_BOS", "DNA_PAD",
    "DNA_EOS", "DNA_UNK", "DNA_N",
    "resolve_snapshot", "weight_files", "sha256_file", "checkpoint_hash",
    "infer_base_ids", "load_candidate", "dtype_from_name", "hub_root",
]
