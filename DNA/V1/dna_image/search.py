"""用于 nibble -> DNA 选择的 search 方法。

支持的方法（``configs/codec_v1.yaml``）：

* ``random``       -- 固定 seed 地在每个 nibble 的候选中均匀选择
* ``rule_greedy``  -- 仅基于规则惩罚的贪心（不含 LM）
* ``lm_greedy``    -- LM + 规则，beam size = 1
* ``lm_beam``      -- LM + 规则，beam size 可配置（1,4,8,16,32,64）

Beam Search 不变量（按规范）：

* 每个输出都可逆：codeword 只来自冻结的 codebook，
  硬约束从不放宽可逆性；
* 相同 seed + checkpoint + config -> 相同输出（确定性
  平局判定：``(-total, parent_idx, candidate_idx)``）；
* 每一步所有路径长度相同，因此累积的 sum-logprob
  是可比较的分数；
* beam 状态只保留增量约束状态 + 用于
  LM context 的有界 tail（父指针重建完整 DNA；每次扩展不
  复制完整字符串）；
* score breakdown 将 LM logprob 与各项惩罚分开；
* 如果每个 beam 扩展都违反硬约束：strict 模式以
  :class:`SearchDeadEndError` 失败（绝不输出不可解码的 DNA）；relaxed 模式
  在放宽 homopolymer 硬上限后重试该步（可逆性
  绝不放宽）。
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from dna_image.codebook import Codebook
from dna_image.constraints import (
    ConstraintsConfig,
    IncrementalState,
    check_codeword_hard,
    extend_state,
    motif_penalty_for_codeword,
)
from dna_image.scorer import DnaScorer, ScoreResult

__all__ = [
    "SearchConfig",
    "SearchResult",
    "SearchDeadEndError",
    "run_search",
    "SUPPORTED_METHODS",
]

SUPPORTED_METHODS = ("random", "random_codebook", "rule_greedy", "lm_greedy", "lm_beam", "markov_beam")

# `random_codebook`（spec §13 基线名称）与 seeded-random search 相同。
_METHOD_ALIASES = {"random_codebook": "random"}


@dataclass
class SearchConfig:
    method: str = "rule_greedy"
    beam_size: int = 32
    seed: int = 42
    # 得分权重（全部来自 YAML，从不硬编码）
    lambda_gc: float = 1.0
    lambda_gc_global: float = 2.0
    lambda_homopolymer: float = 1.0
    lambda_motif: float = 2.0
    lambda_kmer: float = 0.0
    context_window: Optional[int] = None  # None -> 模型的 context_length
    max_batch: int = 256
    strict: bool = True  # dead-end -> 抛异常；False -> 放宽 homopolymer
    relaxed_homopolymer_cap: int = 6
    record_stats: bool = True

    @classmethod
    def from_dict(cls, d: Optional[Dict]) -> "SearchConfig":
        d = dict(d or {})
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        for k in list(d):
            if k not in allowed:
                d.pop(k)
        return cls(**d)


class SearchDeadEndError(RuntimeError):
    """当每个 beam 扩展都违反硬约束时抛出。"""


@dataclass
class SearchResult:
    dna: str = ""
    score_breakdown: Dict[str, float] = field(default_factory=dict)
    stats: Dict[str, object] = field(default_factory=dict)


@dataclass
class _Beam:
    parent: int = -1
    tail: str = ""                       # 最近 context_window 个碱基（用于 LM）
    state: IncrementalState = field(default_factory=IncrementalState)
    lm_sum: float = 0.0
    gc_penalty_acc: float = 0.0
    gc_global_acc: float = 0.0
    hp_penalty_acc: float = 0.0
    motif_penalty_acc: float = 0.0
    kmer_penalty_acc: float = 0.0
    candidate: str = ""                  # 本步加入的 codeword
    tot_len: int = 0                     # 完整序列长度（用于全局 GC）
    tot_gc: int = 0                      # 完整序列的 C+G 计数


def _initial_tail_len(cfg: SearchConfig) -> int:
    return (cfg.context_window or 2048) + 8


def _run_random(nibbles: Sequence[int], codebook: Codebook, cfg: SearchConfig) -> SearchResult:
    rng = random.Random(cfg.seed)
    dna_chunks: List[str] = []
    for nib in nibbles:
        cands = codebook.candidates(nib)
        dna_chunks.append(cands[rng.randrange(len(cands))])
    return SearchResult(dna="".join(dna_chunks), score_breakdown={}, stats={})


def _rule_score(cfg: SearchConfig, b: _Beam) -> float:
    """负的软惩罚得分（不含 LM 部分；供 rule_greedy 使用）。"""
    return -(
        cfg.lambda_gc * b.gc_penalty_acc
        + cfg.lambda_gc_global * b.gc_global_acc
        + cfg.lambda_homopolymer * b.hp_penalty_acc
        + cfg.lambda_motif * b.motif_penalty_acc
        + cfg.lambda_kmer * b.kmer_penalty_acc
    )


def _total_score(cfg: SearchConfig, b: _Beam) -> float:
    return (
        b.lm_sum
        - cfg.lambda_gc * b.gc_penalty_acc
        - cfg.lambda_gc_global * b.gc_global_acc
        - cfg.lambda_homopolymer * b.hp_penalty_acc
        - cfg.lambda_motif * b.motif_penalty_acc
        - cfg.lambda_kmer * b.kmer_penalty_acc
    )


def run_search(
    nibbles: Sequence[int],
    codebook: Codebook,
    cfg: SearchConfig,
    scorer: Optional[DnaScorer] = None,
    constraints: Optional[ConstraintsConfig] = None,
) -> SearchResult:
    """用配置的方法将 nibble 流编码为 DNA。"""
    cfg.method = _METHOD_ALIASES.get(cfg.method, cfg.method)
    if cfg.method not in SUPPORTED_METHODS:
        raise ValueError(f"未知方法 {cfg.method!r}，支持 {SUPPORTED_METHODS}")
    if cfg.method == "random":
        return _run_random(nibbles, codebook, cfg)
    if cfg.method in ("lm_greedy", "lm_beam", "markov_beam"):
        if scorer is None:
            raise ValueError(f"方法 {cfg.method} 需要 scorer")
    cons = constraints or ConstraintsConfig()
    if cfg.beam_size not in (1, 4, 8, 16, 32, 64):
        raise ValueError(f"beam_size 必须 ∈ {{1,4,8,16,32,64}}，got {cfg.beam_size}")
    if cfg.method in ("lm_greedy",):
        cfg.beam_size = 1
    if cfg.method == "rule_greedy":
        # 按规范：rule_greedy 是 *greedy*（beam size 1）
        cfg.beam_size = 1

    t0 = time.time()
    max_tail = _initial_tail_len(cfg)
    beams: List[_Beam] = [_Beam()]
    per_step_stats: List[Dict[str, object]] = []
    trace: List[List[Tuple[int, str]]] = []  # 每步 (parent, codeword)
    dead_end_relaxed = 0

    for step, nib in enumerate(nibbles):
        cands = codebook.candidates(nib)
        extensions: List[Tuple[int, str, IncrementalState]] = []  # (parent, cw, state)
        for pi, beam in enumerate(beams):
            for cw in cands:
                if not check_codeword_hard(cw, beam.state, cons):
                    continue
                extensions.append((pi, cw, extend_state(beam.state, cw, cons)))

        if not extensions:
            if cfg.strict:
                raise SearchDeadEndError(
                    f"dead-end @ step {step} (nibble {nib}): 所有候选违反硬约束；"
                    "strict 模式直接失败"
                )
            # relaxed 模式：忽略 homopolymer 硬上限重试
            dead_end_relaxed += 1
            old_cap = cons.max_homopolymer
            cons.max_homopolymer = cfg.relaxed_homopolymer_cap
            for pi, beam in enumerate(beams):
                for cw in cands:
                    if check_codeword_hard(cw, beam.state, cons):
                        extensions.append((pi, cw, extend_state(beam.state, cw, cons)))
            cons.max_homopolymer = old_cap
            if not extensions:
                raise SearchDeadEndError(
                    f"dead-end @ step {step}: 放宽 homopolymer 后仍无可行候选"
                )

        # 确定性顺序：先 parent 后候选索引（稳定的平局判定）
        extensions.sort(key=lambda e: (e[0], cands.index(e[1])))

        # 存活的扩展的 LM 得分（一次调用批量计算）
        lm_scores: Optional[List[ScoreResult]] = None
        if cfg.method in ("lm_greedy", "lm_beam", "markov_beam"):
            contexts = [beams[pi].tail for pi, _, _ in extensions]
            cand_strs = [cw for _, cw, _ in extensions]
            lm_scores = scorer.score_continuations(contexts, cand_strs)  # type: ignore[union-attr]

        new_beams: List[_Beam] = []
        for idx, (pi, cw, st) in enumerate(extensions):
            parent = beams[pi]
            nb = _Beam(
                parent=pi,
                tail=(parent.tail + cw)[-max_tail:],
                state=st,
                lm_sum=parent.lm_sum + (lm_scores[idx].sum_logprob if lm_scores else 0.0),
                gc_penalty_acc=st.gc_penalty_acc,
                gc_global_acc=st.gc_global_acc,
                hp_penalty_acc=st.hp_penalty_acc,
                motif_penalty_acc=st.motif_penalty_acc + motif_penalty_for_codeword(cw, parent.state, cons),
                kmer_penalty_acc=st.kmer_penalty_acc,
                candidate=cw,
                tot_len=st.tot_len,
                tot_gc=st.tot_gc,
            )
            new_beams.append(nb)

        # 排序：rule_greedy 用规则得分；lm_* 用总分
        if cfg.method == "rule_greedy":
            ranked = sorted(
                range(len(new_beams)),
                key=lambda i: (-_rule_score(cfg, new_beams[i]), i),
            )
        else:
            ranked = sorted(
                range(len(new_beams)),
                key=lambda i: (-_total_score(cfg, new_beams[i]), i),
            )
        keep = ranked[: cfg.beam_size]
        beams = [new_beams[i] for i in keep]
        trace.append([(b.parent, b.candidate) for b in beams])
        if cfg.record_stats:
            per_step_stats.append(
                {
                    "step": step,
                    "nibble": nib,
                    "feasible": len(extensions),
                    "kept": len(beams),
                }
            )

    # 通过父指针（trace 记录）重建获胜序列
    winner_idx = 0
    if cfg.method in ("lm_greedy", "lm_beam", "markov_beam"):
        finals = [
            (i, _total_score(cfg, beams[i]))
            for i in range(len(beams))
        ]
        finals.sort(key=lambda x: (-x[1], x[0]))
        winner_idx = finals[0][0]
    elif cfg.method == "rule_greedy":
        ranked = sorted(range(len(beams)), key=lambda i: (-_rule_score(cfg, beams[i]), i))
        winner_idx = ranked[0]

    n_steps = len(nibbles)
    chunks: List[str] = [""] * n_steps
    idx = winner_idx
    for d in reversed(range(n_steps)):
        parent, cw = trace[d][idx]
        chunks[d] = cw
        idx = parent
    dna = "".join(chunks)

    final_beam = beams[winner_idx]
    final_gc = (final_beam.tot_gc / final_beam.tot_len) if final_beam.tot_len else 0.0
    gc_pen = abs(final_gc - cons.gc_target)
    breakdown = {
        "method": cfg.method,
        "beam_size": cfg.beam_size,
        "lm_sum_logprob": final_beam.lm_sum,
        "gc_penalty_acc": final_beam.gc_penalty_acc,
        "gc_global_penalty_acc": final_beam.gc_global_acc,
        "hp_penalty_acc": final_beam.hp_penalty_acc,
        "motif_penalty_acc": final_beam.motif_penalty_acc,
        "kmer_penalty_acc": final_beam.kmer_penalty_acc,
        "global_gc_penalty_final": gc_pen,
        "total_score": _total_score(cfg, final_beam),
    }
    stats: Dict[str, object] = {
        "n_steps": n_steps,
        "elapsed_s": round(time.time() - t0, 4),
        "dead_end_relaxed": dead_end_relaxed,
        "per_step": per_step_stats if cfg.record_stats else [],
        "feasible_candidates_total": sum(s["feasible"] for s in per_step_stats),
        "dna_length": len(dna),
    }
    return SearchResult(dna=dna, score_breakdown=breakdown, stats=stats)
