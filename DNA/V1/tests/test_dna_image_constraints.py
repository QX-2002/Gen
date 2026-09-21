"""约束测试（spec §18 第 7-8 项）。"""

from __future__ import annotations

import pytest

from dna_image.constraints import (
    ConstraintsConfig,
    IncrementalState,
    check_codeword_hard,
    extend_state,
)

pytestmark = pytest.mark.constraints


def _gc_of(s: str) -> float:
    return (s.count("C") + s.count("G")) / len(s)


def test_cross_codeword_homopolymer():
    """硬限制跨越 codeword 边界生效，而不仅限于内部。"""
    cfg = ConstraintsConfig(max_homopolymer=4)
    # 构造以 'A' 结尾的尾部（run 1）
    st = IncrementalState()
    for cw in ("ACGT", "ACGT", "ACGA"):
        st = extend_state(st, cw, cfg)
    assert st.trailing_base == "A" and st.trailing_run == 1
    # "TTTT" -> 4 个 T 的 run：允许（上限 4）
    assert check_codeword_hard("TTTT", st, cfg)
    # 此时 run 为 4 个 T；另一个以 T 开头的 codeword 必须失败
    st2 = extend_state(st, "TTTT", cfg)
    assert not check_codeword_hard("TTTA", st2, cfg)  # TTTT+T -> 5
    assert check_codeword_hard("ACGT", st2, cfg)      # A 重置 run


def test_banned_motifs_hard():
    cfg = ConstraintsConfig(banned_motifs=["GTC"])
    # motif 完全位于一个 codeword 内 -> 拒绝
    assert not check_codeword_hard("GGTC", IncrementalState(), cfg)
    # motif 跨越 codeword 边界 -> 拒绝
    st = IncrementalState()
    st = extend_state(st, "GGT", ConstraintsConfig(banned_motifs=[]))
    assert not check_codeword_hard("CACG", st, cfg)  # ...GGT+CACG... = GGTCACG...
    # 相同序列在空 motif 列表下被允许
    cfg_empty = ConstraintsConfig(banned_motifs=[])
    st2 = IncrementalState()
    st2 = extend_state(st2, "GGT", cfg_empty)
    assert check_codeword_hard("CACG", st2, cfg_empty)


def test_window_gc_incremental_matches_full_recompute():
    cfg = ConstraintsConfig(gc_window_size=100, gc_min=0.40, gc_max=0.60, gc_target=0.42)
    st = IncrementalState()
    dna = []
    import random

    rng = random.Random(7)
    for i in range(200):
        cw = "".join(rng.choice("ACGT") for _ in range(4))
        st = extend_state(st, cw, cfg)
        dna.append(cw)
    seq = "".join(dna)
    # 重新计算完整窗口 GC 惩罚序列
    from collections import deque

    win = deque()
    cnt = {"A": 0, "C": 0, "G": 0, "T": 0}
    full_acc = 0.0
    for i, ch in enumerate(seq):
        win.append(ch)
        cnt[ch] += 1
        if len(win) > 100:
            old = win.popleft()
            cnt[old] -= 1
        if len(win) == 100:
            gc = (cnt["C"] + cnt["G"]) / 100
            if not (0.40 <= gc <= 0.60):
                full_acc += max(0.40 - gc, gc - 0.60, 0.0)
    assert st.gc_penalty_acc == pytest.approx(full_acc, abs=1e-9)
    # homopolymer 软惩罚的增量计算 == 重新计算
    runs = []
    run = 1
    for a, b in zip(seq, seq[1:]):
        run = run + 1 if a == b else 1
        if run >= 3:
            runs.append(run - 3 + 1)
    assert st.hp_penalty_acc == pytest.approx(sum(runs), abs=1e-9)


def test_global_gc_tracks_totals():
    cfg = ConstraintsConfig(gc_target=0.42)
    st = IncrementalState()
    for cw in ("ACGT", "GCTA", "TTAA"):
        st = extend_state(st, cw, cfg)
    assert st.tot_len == 12
    assert st.tot_gc == 4  # ACGT 中的 C,G + GCTA 中的 G,C
    assert st.gc_global_acc > 0


def test_incremental_state_clone_independent():
    cfg = ConstraintsConfig()
    st = IncrementalState()
    a = extend_state(st, "ACGT", cfg)
    b = extend_state(st, "TTTT", cfg)
    assert a.trailing_base == "T" and b.trailing_base == "T"
    assert a.trailing_run == 1 and b.trailing_run == 4
    assert a.window_counts != b.window_counts
