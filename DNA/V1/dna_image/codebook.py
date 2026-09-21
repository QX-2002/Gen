"""确定性、均衡、冻结的 4-bit -> 4-nt 可逆 codebook（v1）。

Design（torch-free；``decoder`` 导入本模块）：

* 16 个 nibble 值，每个有 ``K=8`` 个候选 codeword -> 共 128 个 codeword。
* 每个 codeword 恰好是 ``A/C/G/T`` 上的 4 nt，codeword 内最大
  homopolymer <= 3，GC 数量在 1..3。
* 16 个候选集合两两不相交，且每个 codeword 都能唯一映射回
  一个 nibble（穷尽可逆性）。
* 分配采用**确定性、分层、均衡**的构造（不做简单的
  字典序分组），在 nibble 之间均衡 GC 数量 / first base / last base。
  均衡统计写入冻结的 JSON。
* 官方 codec 加载冻结的 ``codebook_v1.json``（校验
  checksum）；builder 仅用于可复现地重新生成它。

Layering：
  1. pool = GC 在 1..3 的所有 4-mer（224 个 codeword）；
  2. GC=2 的 pool 全部使用（96）；GC=1 和 GC=3 的 pool 各缩减为 16
     个，通过固定 seed、均衡感知的贪心选择完成；
  3. 在每个 GC 类内，codeword 按 first base 分组并
     交错，然后以固定 rotation 轮转分配给 16 个 nibble，
     使每个 nibble 最终的 first-base 计数为 (2,2,2,2)，且 last base
     分布均匀。
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

__all__ = [
    "CODEC_ID_V1",
    "NIBBLE_BITS",
    "NT_PER_CODWORD",
    "CANDIDATES_PER_NIBBLE",
    "Codebook",
    "build_codebook",
    "load_codebook",
    "save_codebook",
    "verify_checksum",
]

CODEC_ID_V1 = "dna_codec_v1"
NIBBLE_BITS = 4
NT_PER_CODWORD = 4
CANDIDATES_PER_NIBBLE = 8
N_NIBBLES = 16
_BASES = "ACGT"


def _all_codewords() -> List[str]:
    return ["".join(p) for p in itertools.product(_BASES, repeat=NT_PER_CODWORD)]


def _gc_count(cw: str) -> int:
    return cw.count("C") + cw.count("G")


def _max_homopolymer(cw: str) -> int:
    best = run = 1
    for a, b in zip(cw, cw[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best


def _check_codeword_ok(cw: str, max_homopolymer: int, gc_min: int, gc_max: int) -> bool:
    if any(ch not in _BASES for ch in cw):
        return False
    if _max_homopolymer(cw) > max_homopolymer:
        return False
    gc = _gc_count(cw)
    return gc_min <= gc <= gc_max


def _pick_balanced(pool: List[str], need: int, seed: int) -> List[str]:
    """确定性、均衡感知地选出 ``need`` 个 codeword。

    按严格度递减的多轮遍历 seed 打乱的 pool，使选择在 pool 允许范围内尽可能
    均匀地分布在 first/last base 上：第 1 轮要求 first 和 last 计数均
    <= ceil(need/4)，第 2 轮放宽 last-base 上界，第 3 轮放宽 first-base 上界，
    第 4 轮填充剩余名额。给定 ``seed`` 后完全确定。
    """
    rng = random.Random(seed)
    shuffled = list(pool)
    rng.shuffle(shuffled)
    target = -(-need // 4)  # 向上取整
    first_cnt: Counter = Counter()
    last_cnt: Counter = Counter()
    picked: List[str] = []
    seen = set()

    def _try(cond):
        for cw in shuffled:
            if len(picked) >= need:
                return
            if cw in seen:
                continue
            if cond(cw):
                picked.append(cw)
                seen.add(cw)
                first_cnt[cw[0]] += 1
                last_cnt[cw[3]] += 1

    _try(lambda cw: first_cnt[cw[0]] < target and last_cnt[cw[3]] < target)
    _try(lambda cw: first_cnt[cw[0]] < target)          # 放宽 last
    _try(lambda cw: last_cnt[cw[3]] < target)           # 放宽 first
    _try(lambda cw: True)                               # 填充
    if len(picked) != need:
        raise RuntimeError(f"无法从 {len(pool)} 个候选中选出 {need} 个")
    return picked


def _interleave_by_first(pool: List[str]) -> List[str]:
    """在 first-base 桶内按 (last base, 字典序) 排序后交错。"""
    buckets: Dict[str, List[str]] = defaultdict(list)
    for cw in pool:
        buckets[cw[0]].append(cw)
    out: List[str] = []
    for b in _BASES:
        buckets[b].sort(key=lambda cw: (cw[3], cw))
    for j in range(max(len(v) for v in buckets.values())):
        for b in _BASES:
            if j < len(buckets[b]):
                out.append(buckets[b][j])
    return out


def _group_stats(groups: Dict[int, List[str]]) -> Dict[str, object]:
    stats: Dict[str, object] = {}
    gc_counts: List[Counter] = []
    first_counts: List[Counter] = []
    last_counts: List[Counter] = []
    for g in range(N_NIBBLES):
        cws = groups[g]
        gc_counts.append(Counter(_gc_count(c) for c in cws))
        first_counts.append(Counter(c[0] for c in cws))
        last_counts.append(Counter(c[3] for c in cws))
    stats["gc_count_histogram"] = {
        str(g): dict(sorted(c.items())) for g, c in enumerate(gc_counts)
    }
    stats["first_base_counts"] = {
        str(g): {b: first_counts[g].get(b, 0) for b in _BASES} for g in range(N_NIBBLES)
    }
    stats["last_base_counts"] = {
        str(g): {b: last_counts[g].get(b, 0) for b in _BASES} for g in range(N_NIBBLES)
    }
    gc_means = [sum(k * v for k, v in c.items()) / sum(c.values()) for c in gc_counts]
    stats["gc_mean_per_nibble"] = {str(g): round(m, 4) for g, m in enumerate(gc_means)}
    stats["gc_mean_min"] = round(min(gc_means), 4)
    stats["gc_mean_max"] = round(max(gc_means), 4)
    stats["first_base_total"] = {
        b: sum(fc.get(b, 0) for fc in first_counts) for b in _BASES
    }
    stats["last_base_total"] = {
        b: sum(lc.get(b, 0) for lc in last_counts) for b in _BASES
    }
    stats["max_intra_homopolymer"] = max(_max_homopolymer(c) for cws in groups.values() for c in cws)
    stats["gc_distribution"] = dict(
        sorted(Counter(_gc_count(c) for cws in groups.values() for c in cws).items())
    )
    return stats


def build_codebook(
    seed: int = 20260830,
    candidates_per_nibble: int = CANDIDATES_PER_NIBBLE,
    max_homopolymer: int = 3,
    gc_min: int = 1,
    gc_max: int = 3,
) -> Dict[str, object]:
    """构造冻结的 v1 codebook dict（给定 seed 时确定性）。"""
    pool = [cw for cw in _all_codewords() if _check_codeword_ok(cw, max_homopolymer, gc_min, gc_max)]
    if len(pool) != 224:
        raise RuntimeError(f"预期候选池 224，实际 {len(pool)}")

    g1 = sorted(cw for cw in pool if _gc_count(cw) == 1)
    g2 = sorted(cw for cw in pool if _gc_count(cw) == 2)
    g3 = sorted(cw for cw in pool if _gc_count(cw) == 3)
    need_per_class = N_NIBBLES * candidates_per_nibble // 2  # 64 -> 但我们使用 16+96+16
    # 均衡划分：全部 GC=2（96），加上 16 个 GC=1 和 16 个 GC=3 -> 128。
    g1_sel = _pick_balanced(g1, 16, seed)
    g3_sel = _pick_balanced(g3, 16, seed + 1)
    g2_sel = list(g2)

    # 按 first base 交错，以实现均衡的轮转分配。
    L1 = _interleave_by_first(g1_sel)  # 长度 16
    L3 = _interleave_by_first(g3_sel)  # 长度 16
    L2 = _interleave_by_first(g2_sel)  # 长度 96

    groups: Dict[int, List[str]] = {g: [] for g in range(N_NIBBLES)}
    # GC=2：每个 nibble 6 个，按行 rotation 轮转，使 first base
    # 循环 A,C,G,T（计数 2,2,1,1，存在轮转缺口）。
    for row in range(6):
        for g in range(N_NIBBLES):
            idx = row * N_NIBBLES + ((g + row) % N_NIBBLES)
            groups[g].append(L2[idx])
    # GC=1 / GC=3：每个 nibble 各一个；rotation 2 和 3 填补每个 nibble
    # 缺失的两个 first-base 名额 -> 恰好 (2,2,2,2)。
    for g in range(N_NIBBLES):
        groups[g].append(L1[(g + 2) % N_NIBBLES])
        groups[g].append(L3[(g + 3) % N_NIBBLES])

    # 冻结前校验不变量。
    all_cws = [cw for g in range(N_NIBBLES) for cw in groups[g]]
    if len(all_cws) != len(set(all_cws)):
        raise RuntimeError("codeword 集合存在重叠")
    if any(len(groups[g]) != candidates_per_nibble for g in range(N_NIBBLES)):
        raise RuntimeError("每个 nibble 候选数不一致")
    for cw in all_cws:
        if not _check_codeword_ok(cw, max_homopolymer, gc_min, gc_max):
            raise RuntimeError(f"codeword 违反规则: {cw}")

    forward = {f"{nib:02d}": list(groups[nib]) for nib in range(N_NIBBLES)}
    reverse = {cw: f"{nib:02d}" for nib in range(N_NIBBLES) for cw in groups[nib]}

    params = {
        "codec_id": CODEC_ID_V1,
        "nibble_bits": NIBBLE_BITS,
        "nt_per_codeword": NT_PER_CODWORD,
        "candidates_per_nibble": candidates_per_nibble,
        "seed": seed,
        "max_intra_codeword_homopolymer": max_homopolymer,
        "gc_min": gc_min,
        "gc_max": gc_max,
        "bases": _BASES,
    }
    body = {
        "codec_id": CODEC_ID_V1,
        "version": 1,
        "params": params,
        "forward": {k: list(v) for k, v in forward.items()},
        "reverse": dict(reverse),
        "balance_stats": _group_stats(groups),
    }
    body["checksum"] = _checksum(body)
    return body


def _checksum(body: Dict[str, object]) -> str:
    canonical = json.dumps(
        {k: body[k] for k in ("codec_id", "params", "forward", "reverse")},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_checksum(body: Dict[str, object]) -> bool:
    if "checksum" not in body:
        return False
    return body["checksum"] == _checksum(body)


class Codebook:
    """带 forward/reverse 查找的冻结 codebook（torch-free）。"""

    def __init__(self, body: Dict[str, object]):
        if not verify_checksum(body):
            raise ValueError("codebook checksum 校验失败：文件损坏或与生成参数不一致")
        self.body = body
        self.codec_id = str(body["codec_id"])
        self.version = int(body.get("version", 1))
        self.params = dict(body["params"])
        self.candidates_per_nibble = int(self.params["candidates_per_nibble"])
        self.nt_per_codeword = int(self.params["nt_per_codeword"])
        self.forward: Dict[int, List[str]] = {
            int(k): list(v) for k, v in body["forward"].items()
        }
        self.reverse: Dict[str, int] = {cw: int(n) for cw, n in body["reverse"].items()}
        self.checksum = str(body["checksum"])

    # -- 查找 -----------------------------------------------------------

    def candidates(self, nibble: int) -> List[str]:
        if nibble not in self.forward:
            raise ValueError(f"非法 nibble: {nibble}")
        return self.forward[nibble]

    def nibble_of(self, codeword: str) -> int:
        if codeword not in self.reverse:
            raise ValueError(f"未知 codeword: {codeword!r}（不可解码）")
        return self.reverse[codeword]

    # -- 校验 --------------------------------------------------------

    def validate(self) -> None:
        """穷尽校验不变量：16 个 nibble，每个 K 个，互不相交，可逆。"""
        assert len(self.forward) == N_NIBBLES
        for nib in range(N_NIBBLES):
            cws = self.forward[nib]
            assert len(cws) == self.candidates_per_nibble, (nib, len(cws))
            for cw in cws:
                assert len(cw) == self.nt_per_codeword, cw
                assert self.reverse[cw] == nib, (cw, nib)
        assert len(self.reverse) == N_NIBBLES * self.candidates_per_nibble


def save_codebook(body: Dict[str, object], path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(body, f, sort_keys=False, indent=2)
        f.write("\n")
    return path


def load_codebook(path) -> "Codebook":
    with open(path, "r", encoding="utf-8") as f:
        body = json.load(f)
    return Codebook(body)


def default_codebook_path() -> Path:
    return Path("artifacts/codebooks/codebook_v1.json")


def ensure_default_codebook() -> "Codebook":
    """加载冻结的默认 codebook，若缺失则构建。"""
    path = default_codebook_path()
    if not path.is_file():
        save_codebook(build_codebook(), path)
    return load_codebook(path)
