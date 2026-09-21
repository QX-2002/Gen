# Frame 协议 v1（`D2I1`）与 codec v1 文档

版本：1 · 更新：2026-08-30 · 对应 `dna_image/frame.py` / `dna_image/codebook.py`

## 1. 数据帧格式（network byte order / big-endian）

```
偏移   长度  字段            说明
0      4    magic           固定 ASCII "D2I1"
4      1    version         固定 1
5      1    flags           bit0 = ECC 启用（v1 默认关闭）
6      2    width           uint16 BE（默认 32）
8      2    height          uint16 BE（默认 32）
10     4    image_id        uint32 BE（CIFAR split 内样本索引）
14     4    payload_length  uint32 BE（默认 1024）
18     N    payload         行优先灰度像素（uint8[32,32]）
18+N   4    crc32           zlib.crc32(offset 0..18+N-1) & 0xFFFFFFFF，BE 写入
```

- 用 `struct.pack(">4sBBHHII", ...)` 实现，禁止手工拼字符串。
- **CRC 覆盖范围**：从 magic 到 payload 的**全部内容**（不含 CRC 字段本身）。
- 同一输入 → 完全相同的 bytes（golden-vector 测试覆盖）。
- 解析校验：magic、version、width/height、payload_length、总长度、CRC。
- 错误分类：截断/尾随垃圾/未知 version → `FrameError`；CRC 不匹配 → `CRCError`。

### 帧长度与密度

- 默认帧 = 18 + 1024 + 4 = **1046 bytes** = 8368 bits。
- codec v1（4-bit codebook）：8368 bits → 2092 nibbles → **8,368 nt，1 bit/nt**。
- `fixed_2bit` 基线：8368 bits → **4,184 nt，2 bits/nt**（仅比较用）。

## 2. Codebook v1（4-bit → 4-nt，K=8）

- 16 个 nibble × 8 个候选 = 128 个 codeword，全部来自 256 个 4-mer 中
  GC∈{1,2,3} 的 224 个；每个 codeword 长度严格 4，A/C/G/T，内部 homopolymer ≤ 3。
- **分层平衡分配**（确定性，seed=20260830）：
  1. GC=2 的 96 个 codeword 全部使用；GC=1 与 GC=3 各用 seed 固定的
     balance-aware 贪心选出 16 个；
  2. 每个 GC 类内按首碱基分桶并交织排序；
  3. 以固定轮转 round-robin 分配到 16 个 nibble，使每个 nibble 的候选
     首碱基恰为 (A2,C2,G2,T2)、GC 均值为 2.0（6×GC2 + 1×GC1 + 1×GC3）。
- 平衡统计写入 `artifacts/codebooks/codebook_v1.json`（`balance_stats`）。
- 冻结 JSON 含 `codec_id / version / params / forward / reverse / balance_stats /
  checksum`；`checksum = sha256(canonical JSON of codec_id+params+forward+reverse)`。
- 编码与解码都必须先校验 checksum；运行时禁止临时随机建 codebook。

### 解码

```
DNA → 每 4 nt 切分 → reverse codebook → nibble → 每 2 个 nibble 合并 1 byte
→ frame parser（校验 magic/version/尺寸/长度/CRC）
```

- DNA 长度非 4 的倍数、未知 codeword、frame 校验失败 → 明确报错，绝不静默修复。

## 3. 规则约束（`configs/codec_v1.yaml`）

| 类型 | 规则 | 默认 |
|---|---|---|
| hard | 字符 ∈ {A,C,G,T} | — |
| hard | codeword 可逆（由 codebook 保证） | — |
| hard | 拼接后最大 homopolymer ≤ 4（跨 codeword 边界增量维护） | 4 |
| hard | 禁止 motif 列表（可配置） | [] |
| soft | 局部滑动窗口 GC ∈ [0.40, 0.60]，窗口 100 nt，越界线性惩罚 | 0.40–0.60 |
| soft | 全局 GC 接近目标（增量累计 \|running GC − 0.42\|） | 0.42 |
| soft | homopolymer 软惩罚（run ≥ 3 起按超出量计） | 3 |
| soft | k-mer 偏差近似惩罚（可关闭） | 关闭 |

分数：`total = lm_sum − λ_gc·gc_win − λ_gc_global·gc_global − λ_hp·hp − λ_motif·motif − λ_kmer·kmer`。
全部权重在 YAML 中；dead-end 时 strict 模式直接失败，绝不放宽可逆性。

## 4. 搜索方法

| 方法 | 说明 |
|---|---|
| `random` | 固定 seed 从每组候选中均匀随机选 |
| `rule_greedy` | 只按规则 penalty 贪心（beam=1） |
| `lm_greedy` | LM + 规则，beam=1 |
| `lm_beam` | LM + 规则，beam ∈ {1,4,8,16,32,64} |

LM 只负责候选评分：`log P(candidate | recent context)`，只累计候选碱基
（batched scorer 一次前向对全部 beam×K 候选累计 4 个位置，相对逐碱基滚动
窗口最多少用 4 个最早历史碱基，见 `dna_image/scorer.py` 文档）。

## 5. 独立解码

解码只依赖：DNA 序列 + 冻结 codebook + frame 协议（+ ECC 配置，若启用）。
不依赖 DNA-LM checkpoint、Beam Search、CIFAR 原图、sidecar payload。
`dna_image/decoder.py` 及其 import 链（frame/codebook）不 import torch。
