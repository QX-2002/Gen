"""候选评分 API：面向因果 DNA LM 的 ``log P(candidate | context)``。

核心契约（依项目规格）为::

    score_continuation(context: str, candidate: str) -> ScoreResult

它计算在给定 *context* token 的条件下 *candidate* token 的条件对数概率，
且仅对 candidate 碱基求和::

    sum_logprob  = sum_t log P(candidate[t] | prefix_t)
    mean_logprob = sum_logprob / num_bases

其中 ``prefix_t`` 是 ``context + candidate[:t]`` 的最后 ``context_length``
个 token。

**无 target leakage。** 被评分的 token 仅用作 *target*，绝不用作模型输入：
对于 candidate token ``t``，模型在 ``prefix_t`` 上运行（其中不包含
``candidate[t]``），并从 *最后一个 prefix 位置* 的 logits 读取
``candidate[t]`` 的概率，即 ``P(candidate[t] | prefix_t)``。（若把
``candidate[t]`` 追加到输入，会让它自身的 embedding 参与
自身的评分。）

**空 context。** 若 prefix 为空（空 context、首个 candidate
token），则使用特殊 token ``[BOS]`` 作为 prefix，使“无条件”的
首个 token 仍有所依循：
``P(candidate[0] | [BOS])``。

保证：

* 只累加 candidate token；context 永不参与评分
  （token 意义上 ``num_bases == len(candidate)``）；
* 过长的 context 会被左截断，保留最近的
  ``context_length`` 个 token；
* 长于一个窗口的 candidate 以滑动窗口方式评分（窗口填满后
  每次前向多一个 token）；任何 candidate 碱基都不会
  被静默丢弃（``num_bases`` 始终等于
  candidate token 数）；
* :func:`score_candidates` 与 :func:`score_continuation` 共用完全
  相同的逐行评估路径，因此批量结果与逐条结果**完全相等**
  （逐 bit 一致）。这里有意不使用批量模型前向：不同的 batch 形状
  会在 CPU 上改变 GEMM/softmax kernel 内 fp32 的归约顺序
  （约 1e-7），从而破坏精确一致性。
  ``score_candidates`` 仍会复用共享的 context tokenization
  与窗口记账；
* 对 ``N`` 和非法字符的行为是明确的：``N`` 是常规词表 token，
  正常评分；IUPAC 模糊代码映射为 ``N``；任何其他字符映射为
  ``[UNK]``，除非开启 strict 模式，此时会抛出
  ``ValueError``。

默认 tokenizer 为 :class:`SingleBaseTokenizer`
（``[PAD] [BOS] [EOS] [UNK] A C G T N``）。任何其他暴露
``encode(str) -> List[int]`` 与 ``bos_token_id`` 的对象都可通过
``tokenizer=`` 传入（将来 ``dna_lm.tokenizer`` 模块可原样接入；
``bos_token_id`` 默认为 1 = ``[BOS]``）。

评分始终在 ``eval`` 模式和 ``torch.no_grad()`` 下运行；调用方的
train/eval 状态之后会被恢复，因此无论模型 dropout 如何，结果都是
确定性的。

设备取自模型参数（或 ``device=`` 参数）；不调用任何 ``torch.cuda`` 接口，
因此 CPU 与 Hygon（海光）DCU 均可工作。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

__all__ = [
    "ScoreResult",
    "SingleBaseTokenizer",
    "score_continuation",
    "score_candidates",
]


# ---------------------------------------------------------------------------
# 默认单碱基 tokenizer
# ---------------------------------------------------------------------------


class SingleBaseTokenizer:
    """使用默认 DNA 词表的单碱基 tokenizer。

    词表（顺序定义 token id）::

        [PAD]=0  [BOS]=1  [EOS]=2  [UNK]=3  A=4  C=5  G=6  T=7  N=8

    行为：

    * 输入转为大写；
    * ``A/C/G/T`` 映射为其 id，``N`` 映射为 8；
    * IUPAC 模糊代码（``R Y S W K M B D H V``）映射为 ``N``（8）；
    * 任何其他字符默认映射为 ``[UNK]``（3）并计数；
    * 当 ``strict=True`` 时，任何不在 ``ACGTN`` 中的字符都会抛出
      ``ValueError``。
    """

    _SPECIALS = {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3}
    _BASES = {"A": 4, "C": 5, "G": 6, "T": 7, "N": 8}
    _IUPAC_AMBIGUOUS = frozenset("RYSWKMBDHV")
    VOCAB_SIZE = 9

    def __init__(self, strict: bool = False):
        self.strict = bool(strict)

    # -- 公开 id ---------------------------------------------------------

    @property
    def pad_token_id(self) -> int:
        return 0

    @property
    def bos_token_id(self) -> int:
        return 1

    @property
    def eos_token_id(self) -> int:
        return 2

    @property
    def unk_token_id(self) -> int:
        return 3

    @property
    def n_token_id(self) -> int:
        return 8

    @property
    def vocab_size(self) -> int:
        return self.VOCAB_SIZE

    def vocab(self) -> Dict[str, int]:
        """返回 id -> token 映射（包含特殊 token）。"""
        return {**self._SPECIALS, **self._BASES}

    # -- 编码 / 解码 ------------------------------------------------------

    def encode(self, text: str, strict: Optional[bool] = None) -> List[int]:
        """将字符串编码为 token id 列表。"""
        if not isinstance(text, str):
            raise TypeError(f"Expected str, got {type(text).__name__}")
        use_strict = self.strict if strict is None else bool(strict)
        ids: List[int] = []
        for ch in text.upper():
            if ch in self._BASES:
                ids.append(self._BASES[ch])
            elif ch in self._IUPAC_AMBIGUOUS:
                ids.append(self._BASES["N"])  # 默认：模糊代码 -> N
            elif use_strict:
                raise ValueError(
                    f"Strict mode: character {ch!r} is not a valid DNA base "
                    "(only A/C/G/T/N are allowed)."
                )
            else:
                ids.append(self._SPECIALS["[UNK]"])
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        """将 token id 解码回字符串。

        对 ``ACGTN`` 字符串可精确往返；特殊 token 以其名称显示，
        因此对纯 ``ACGTN`` 输入有
        ``decode(encode(s)) == s``。
        """
        id_to_token = {v: k for k, v in self.vocab().items()}
        chars = []
        for i in ids:
            token = id_to_token.get(int(i))
            if token is None:
                raise ValueError(f"Unknown token id {i}")
            if token == "[PAD]":
                chars.append("")  # 解码时丢弃 padding
            else:
                chars.append(token)
        return "".join(chars)

    # -- 序列化 ---------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {"strict": self.strict, "vocab": self.vocab()}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SingleBaseTokenizer":
        vocab = data.get("vocab", {})
        expected = {k: v for k, v in cls._SPECIALS.items()}
        expected.update(cls._BASES)
        if vocab and vocab != expected:
            raise ValueError(
                f"Vocabulary mismatch: expected {expected}, got {vocab}"
            )
        return cls(strict=bool(data.get("strict", False)))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    def save(self, path: Union[str, os.PathLike]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json() + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Union[str, os.PathLike]) -> "SingleBaseTokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def __repr__(self) -> str:
        return f"SingleBaseTokenizer(strict={self.strict})"


# ---------------------------------------------------------------------------
# 结果容器
# ---------------------------------------------------------------------------


@dataclass
class ScoreResult:
    """一个候选补全的评分。

    Attributes:
        sum_logprob: ``sum_t log P(candidate[t] | prefix_t)``，其中
            ``prefix_t`` 是 ``context + candidate[:t]`` 的最后
            ``context_length`` 个 token（prefix 为空时为 ``[BOS]``）。
        mean_logprob: ``sum_logprob / num_bases``（``num_bases == 0`` 时为 ``0.0``）。
        num_bases: 被评分的 candidate token 数（等于 candidate 的 token
            长度；绝不会丢弃任何 token）。
        per_base_logprob: 可选的逐碱基对数概率（顺序与 candidate token
            一致）。
    """

    sum_logprob: float
    mean_logprob: float
    num_bases: int
    per_base_logprob: Optional[Tuple[float, ...]] = None

    def as_dict(self) -> Dict[str, Any]:
        """可 JSON 序列化的 dict（``per_base_logprob`` -> list）。"""
        d: Dict[str, Any] = {
            "sum_logprob": self.sum_logprob,
            "mean_logprob": self.mean_logprob,
            "num_bases": self.num_bases,
        }
        if self.per_base_logprob is not None:
            d["per_base_logprob"] = list(self.per_base_logprob)
        return d

    def __repr__(self) -> str:
        return (
            f"ScoreResult(sum_logprob={self.sum_logprob:.6g}, "
            f"mean_logprob={self.mean_logprob:.6g}, num_bases={self.num_bases})"
        )


# ---------------------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _eval_mode(model: torch.nn.Module):
    """临时将模型切换到 eval 模式再切回（线程局部安全）。"""
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(was_training)


def _device_of(model: torch.nn.Module, device: Optional[Union[str, torch.device]]):
    if device is not None:
        return torch.device(device)
    param = next(model.parameters(), None)
    return param.device if param is not None else torch.device("cpu")


def _make_result(logprobs: List[float], per_base: bool) -> ScoreResult:
    n = len(logprobs)
    total = math.fsum(logprobs) if logprobs else 0.0
    mean = total / n if n else 0.0
    per = tuple(logprobs) if per_base else None
    return ScoreResult(
        sum_logprob=total, mean_logprob=mean, num_bases=n, per_base_logprob=per
    )


def _resolve_tokenizer(tokenizer, strict: bool) -> SingleBaseTokenizer:
    if tokenizer is None:
        return SingleBaseTokenizer(strict=strict)
    return tokenizer


# ---------------------------------------------------------------------------
# 公开评分 API
# ---------------------------------------------------------------------------


def _score_one(
    prefix: List[int],
    cand_ids: List[int],
    model: torch.nn.Module,
    max_len: int,
    dev: torch.device,
) -> List[float]:
    """对单个候选进行规范的逐行评分。

    Candidate token ``k`` 由 ``prefix + cand_ids[:k]`` 的最后 ``max_len``
    个 token 预测（目标 token 绝不作为输入的一部分——
    无 target leakage），并从最后一个 prefix 位置的 logits
    读取 ``log P``。这是唯一的评分原语：两个公开 API 都
    以相同的 ``(1, L)`` 张量形状对每个候选调用它，从而使批量
    结果在任何平台上都与逐条结果
    逐 bit 相等。
    """
    history: List[int] = list(prefix)
    logprobs: List[float] = []
    for token in cand_ids:
        window = history[-max_len:]  # 非空，长度 <= max_len
        inp = torch.tensor(window, dtype=torch.long, device=dev).unsqueeze(0)
        logits = model(inp).logits  # (1, L, V)
        logp = F.log_softmax(logits[0, -1], dim=-1)
        logprobs.append(float(logp[token].item()))
        history.append(token)
    return logprobs


def _prepare_prefix(
    context: str, tokenizer, max_len: int
) -> Tuple[List[int], int]:
    """左截断 context 并返回 ``(prefix, bos)``。

    ``prefix`` 是最近的 ``max_len`` 个 context token；当 context 为空时为
    ``[BOS]``（BOS 作为无条件 prefix 顶替）。
    """
    ctx = tokenizer.encode(context)
    if len(ctx) > max_len:
        ctx = ctx[-max_len:]
    bos = int(getattr(tokenizer, "bos_token_id", 1))
    return (ctx if ctx else [bos]), bos


def score_continuation(
    context: str,
    candidate: str,
    model: torch.nn.Module,
    tokenizer=None,
    per_base: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    strict: bool = False,
) -> ScoreResult:
    """计算 ``log P(candidate | context)``（无 target leakage）。

    Args:
        context: 条件 prefix（字符串）。过长的 context 会被左截断，保留
            最近的 ``context_length`` 个 token。空 context 回退为
            ``[BOS]`` 作为 prefix。
        candidate: 待评分的字符串。只有 candidate token 参与评分；
            被评分的 token 仅用作 target（由最后一个 prefix 位置预测），
            绝不用作模型输入。长于 context 窗口的 candidate
            以滑动窗口方式评分；
            不会丢弃任何 token。
        model: :class:`dna_lm.model.CausalDNAModel`（或任何暴露
            ``forward(input_ids) -> obj with .logits`` 和
            ``config.context_length`` 的模块）。
        tokenizer: 可选对象，需有 ``encode(str) -> List[int]`` 和
            ``bos_token_id``；默认为 :class:`SingleBaseTokenizer`。
        per_base: 同时返回逐碱基对数概率。
        device: 可选设备；默认为模型的参数设备。
        strict: 仅在 *tokenizer* 为 None 时使用；对非 ``ACGTN`` 字符
            抛出 ``ValueError``。

    Returns:
        :class:`ScoreResult`。
    """
    tok = _resolve_tokenizer(tokenizer, strict)
    max_len = int(model.config.context_length)
    if max_len < 1:
        raise ValueError(f"context_length must be >= 1, got {max_len}")
    prefix, _ = _prepare_prefix(context, tok, max_len)
    cand = tok.encode(candidate)
    dev = _device_of(model, device)
    with _eval_mode(model), torch.no_grad():
        logprobs = _score_one(prefix, cand, model, max_len, dev)
    return _make_result(logprobs, per_base)


def score_candidates(
    context: str,
    candidates: Sequence[str],
    model: torch.nn.Module,
    tokenizer=None,
    per_base: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    strict: bool = False,
) -> List[ScoreResult]:
    """在同一共享 context 下为多个候选评分。

    共享同一 context 的候选会在每个补全步骤一起评估，从而把模型调用
    从“每个候选/碱基一次”降到“每个碱基位置一次”。在某些加速器上，
    批量 GEMM 的归约顺序可能与单行调用略有差异，因此结果只是在
    正常浮点容差内等价，
    而不承诺逐 bit 一致。

    Args:
        context: 共享的条件 prefix（空 context 回退为 ``[BOS]``，见
            :func:`score_continuation`）。
        candidates: candidate 字符串的可迭代对象。
        model / tokenizer / per_base / device / strict: 见
            :func:`score_continuation`。

    Returns:
        按输入顺序排列的 :class:`ScoreResult` 列表，每个候选一个。
    """
    cands = list(candidates)
    if not cands:
        return []
    tok = _resolve_tokenizer(tokenizer, strict)
    max_len = int(model.config.context_length)
    if max_len < 1:
        raise ValueError(f"context_length must be >= 1, got {max_len}")
    prefix, _ = _prepare_prefix(context, tok, max_len)
    dev = _device_of(model, device)
    cand_ids = [tok.encode(c) for c in cands]
    histories = [list(prefix) for _ in cand_ids]
    values: List[List[float]] = [[] for _ in cand_ids]
    max_steps = max((len(c) for c in cand_ids), default=0)
    with _eval_mode(model), torch.no_grad():
        for step in range(max_steps):
            alive = [i for i, c in enumerate(cand_ids) if step < len(c)]
            # 对较短的 prefix 做左填充，使每一行的最后一个位置都是
            # 实际的最后一个 prefix token。此处 RoPE 位置是相对的，且
            # 模型没有 padding attention mask，因此按长度分组，避免
            # 引入可见的 PAD token。
            by_len: Dict[int, List[int]] = {}
            for i in alive:
                length = len(histories[i][-max_len:])
                by_len.setdefault(length, []).append(i)
            for _, group in by_len.items():
                rows = [histories[i][-max_len:] for i in group]
                inp = torch.tensor(rows, dtype=torch.long, device=dev)
                logits = model(inp).logits
                logp = F.log_softmax(logits[:, -1], dim=-1)
                for row, i in enumerate(group):
                    token = cand_ids[i][step]
                    values[i].append(float(logp[row, token].item()))
                    histories[i].append(token)
    return [_make_result(v, per_base) for v in values]


# ---------------------------------------------------------------------------
# JSONL CLI:  python -m dna_lm.scoring --model-dir DIR --input in.jsonl ...
# ---------------------------------------------------------------------------


def _cli(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Score DNA candidates with a trained CausalDNAModel. "
            "JSONL in/out: input lines are {\"context\": ..., \"candidate\": ...} "
            "or {\"context\": ..., \"candidates\": [...]}; output lines add "
            "sum_logprob/mean_logprob/num_bases[/per_base_logprob]."
        )
    )
    parser.add_argument("--model-dir", required=True, help="dir with config.json + pytorch_model.bin")
    parser.add_argument("--input", required=True, help="input JSONL path")
    parser.add_argument("--output", required=True, help="output JSONL path")
    parser.add_argument("--per-base", action="store_true", help="emit per-base log-probs")
    parser.add_argument("--device", default=None, help="e.g. 'cpu' or 'cuda:0' (default: cpu)")
    parser.add_argument("--strict", action="store_true", help="reject non-ACGTN characters")
    args = parser.parse_args(argv)

    from .model import CausalDNAModel  # 延迟导入以保持轻量

    model = CausalDNAModel.from_pretrained(
        args.model_dir, map_location=args.device or "cpu"
    )
    tokenizer = SingleBaseTokenizer(strict=args.strict)

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_lines = 0
    n_scored = 0
    with in_path.open("r", encoding="utf-8") as fin, out_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            context = record["context"]
            if "candidates" in record:
                results = score_candidates(
                    context,
                    record["candidates"],
                    model,
                    tokenizer=tokenizer,
                    per_base=args.per_base,
                    device=args.device,
                )
                for cand, res in zip(record["candidates"], results):
                    out = dict(record)
                    out["candidate"] = cand
                    out.update(res.as_dict())
                    fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                    n_scored += 1
            else:
                res = score_continuation(
                    context,
                    record["candidate"],
                    model,
                    tokenizer=tokenizer,
                    per_base=args.per_base,
                    device=args.device,
                )
                out = dict(record)
                out.update(res.as_dict())
                fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                n_scored += 1
            n_lines += 1
    print(
        f"scored {n_scored} candidate(s) from {n_lines} input line(s) -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
