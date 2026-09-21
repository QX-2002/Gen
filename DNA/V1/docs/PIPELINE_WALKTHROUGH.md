# DNA 序列生成全流程详解（codebook + DNA-LM 版本，v1）

> 对应仓库：`/work/home/lifex/qinxiao/project/deepseek/DNA`（Genesis2.5.1 环境）
> 本文所有数字来自真实运行（test/0 的 final500 输出，2026-08-31）。

## 0. 一句话版本

**CIFAR 灰度图 → 打包成带 CRC 的二进制帧 → 拆成 2092 个 4-bit nibble → 每个 nibble
用冻结 codebook 提供 8 个可逆 4-mer 候选 → 用 T2T 训练的 DNA-LM 对每个候选打分 →
Beam Search 逐 nibble 挑最"像天然 DNA"的候选 → 拼成 8,368 nt 逻辑 DNA。
解码时只凭 DNA + codebook 反向表 + frame 协议逐字节还原灰度图（CRC 校验），
不需要模型。**

---

## 1. 全流程总览

```text
CIFAR-10 RGB (3072B, 32x32x3)
   │  ① 确定性灰度化  gray=(299R+587G+114B+500)//1000
   ▼
uint8[32,32] 灰度图 (1024B)
   │  ② frame v1 打包（magic D2I1 + 版本/尺寸/图像ID + CRC32，大端）
   ▼
frame 二进制帧 (1046B = 8368 bit)
   │  ③ 高 nibble 优先拆成 4-bit 块
   ▼
2092 个 nibble（每 4 bit）
   │  ④ 每个 nibble → codebook 给出 8 个可逆 codeword（4-mer, A/C/G/T）
   ▼
每步 8 个候选 × 2092 步
   │  ⑤ 硬约束过滤（字符∈ACGT / codeword 可逆 / 拼接 homopolymer≤4 / 禁 motif）
   │  ⑥ DNA-LM 批量评分 log P(candidate | 最近 128bp 上下文)（只累计候选碱基）
   │  ⑦ 软约束惩罚（窗口 GC 40-60%、全局 GC 目标 0.42、homopolymer 软惩罚）
   │  ⑧ Beam Search（默认 32）按 total = LM分 − λ·惩罚 保留全局最优路径
   ▼
逻辑 DNA 序列（8,368 nt，1 bit/nt）
   │  ⑨ 解码：每 4 nt → 反向表查 nibble → 每 2 nibble 拼 1 byte → frame 解析 → CRC
   ▼
恢复 uint8[32,32] 灰度图（逐字节无损，500 张实验 0/2500 失败）
```

关键原则：
- **可逆性** = 确定性 frame + 冻结 codebook（128 个 codeword 只属于唯一 nibble）；
- **模型只当风格评分器**：不生成碱基、不参与解码；换个 LM 或不用 LM（rule_greedy）都能解码；
- 每 nibble 的 **8 个候选是冗余自由度**，Beam Search 用它们在"不改变 payload 的前提下"选最像 T2T 的那个——这就是"编码信息"与"风格选择"分离的地方。

---

## 2. 各阶段详解

### ① 读取与灰度化（`dna_image/cifar.py`, `grayscale.py`）
- 直接读 `dataset/cifar-10-batches-py/`（latin1 pickle，只读），不做任何网络下载；
- 灰度固定整数公式（禁 PIL/OpenCV 隐式值），CPU/GPU 逐字节一致：
  `gray = (299·R + 587·G + 114·B + 500) // 1000`，输出 `uint8[32,32]`。

### ② 二进制帧 v1（`dna_image/frame.py`，文档 `docs/format_v1.md`）
```text
magic "D2I1"(4B) | version=1(1B) | flags(1B) | width(2B) | height(2B)
| image_id(4B) | payload_length(4B) | payload(1024B 行优先灰度) | crc32(4B)
```
- 大端、`struct` 实现、CRC32 覆盖"magic..payload"（不含 CRC 自身）；
- 帧 = 1046 B = 8368 bit —— 长度固定，天然可拆 4-bit nibbles。

### ③ 拆 nibbles（`frame_to_nibbles`）
每个 byte 拆成高/低 4-bit：1046 B → **2092 个 nibble**。

### ④ 冻结 codebook v1（`dna_image/codebook.py`，`artifacts/codebooks/codebook_v1.json`）
- 16 个 nibble 值 × **8 个候选** = 128 个 4-mer codeword（从 GC∈{1,2,3} 的 224 个 4-mer 中选出）；
- 构造：GC=2 全用 + GC=1/3 平衡各选 16 → 按首碱基交织 round-robin 分配，
  使每个 nibble 的候选首碱基恰为 (A2,C2,G2,T2)、GC 均值 2.0；
- 候选集互不重叠；反向表 `codeword → nibble` 唯一；JSON 含 sha256 checksum，加载即校验；
- 例子：`nibble=4` 的 8 个候选 = `ACGA CGTA GATC TAGG ATCG CTCT GTAA TGGC`；
  `nibble=0` 的候选 = `ACCA CGAA GAAC TACG AGTG CGTT GAAA TCGC`。

### ⑤⑥⑦⑧ 每步选择：约束 + LM 评分 + Beam Search（`constraints.py` `scorer.py` `search.py`）
对第 k 个 nibble（payload 值是**固定**的，比如 4）：
1. 取该 nibble 的全部 8 个候选 codeword（上例 `CTCT…GTAA` 等）；
2. **硬约束**过滤：拼接后最大 homopolymer ≤ 4（跨 codeword 边界增量维护）、禁 motif、只 ACGT——淘汰不合规候选；
3. **DNA-LM 评分**：对每个存活候选计算 `log P(candidate | 上下文)`——
   上下文 = 该 beam 最近 128 bp；用 batched scorer 一次前向把 beam×8 个候选的
   4 个碱基概率全部算完（无目标泄漏：第 t 个碱基由前 t 个候选碱基预测）；
4. **软惩罚**：100bp 窗口 GC 越界、全局 GC 偏离 0.42、homopolymer 软惩罚（权重在 YAML）；
5. 总分 = LM logprob − λ_gc·GC惩罚 − λ_hp·homopolymer惩罚 − λ_motif·motif惩罚；
6. **Beam Search**（beam=32）保留 top-32 条全局最优路径（parent pointer 回溯，
   确定性 tie-break；同 seed+checkpoint+配置 → 输出逐位相同）；
7. 2092 步后回溯输出整条 DNA。

模型：85M 参数 T2T-CHM13 单碱基 LM（`dna_lm_small_v12/best.pt`，ctx 2048），
评分窗口默认 128 bp（256/512 已消融）。

### ⑨ 解码（`dna_image/decoder.py`，**不加载模型**）
```text
DNA → 每 4 nt 切 codeword → codebook 反向表 → nibble(4bit)
→ 每 2 个 nibble 拼 1 byte → frame parser（校验 magic/version/尺寸/长度/CRC）
→ payload = 行优先灰度 → uint8[32,32]
```
- DNA 长非 4 倍数 / 未知 codeword / CRC 错误 → 明确报错，绝不静默修复；
- 解码依赖：DNA + codebook JSON + frame 协议（三者都在本地），不读 CIFAR 原图、
  不用 sidecar payload、不 import torch（子进程验证过）。

### 其他模式（一句话）
- `fixed_2bit`：2 bits/nt 直映射（00→A…），纯密度对照、无风格优化（maxHP 可达 399）；
- `random_codebook`：同一 codebook，固定 seed 随机选；
- `rule_greedy`：只按规则惩罚贪心（无 LM），约束最严（GC=0.421、maxHP=2）；
- `camouflage`（参考模板模式）：payload 藏在公开"自由位"，序列主体 92% 恒等某个真实位点 → 可比对（mapq=60）。

---

## 3. 具体例子：test/0（一只 32×32 CIFAR 灰度图）前 60 bp 全程走查

所有数字真实来自 `artifacts/encoded/final500_20260830/test_0_lm_beam_bs8.fasta`
与 `artifacts/codebooks/codebook_v1.json`。

### 3.1 源数据 → 帧头字节
test/0 第 1 个像素 RGB(158,112,49)：
`gray = (299·158 + 587·112 + 114·49 + 500)//1000 = 119`。
1024 个灰度像素打包后，frame **开头 8 个字节**是固定的协议头：

```text
44 32 49 31  01  00  00 20 ...        (hex)
 D  2  I  1   1   0   0  32           (ASCII / 含义)
magic D2I1 │ version=1 │ flags=0 │ width=0x0020=32
```

### 3.2 帧头 → nibbles（每 byte 高/低 4-bit）
```text
44 → nibble 4, 4       32 → 3, 2       49 → 4, 9       31 → 3, 1
01 → 0, 1              00 → 0, 0       00 → 0, 0       20 → 2, 0 ...
```

### 3.3 真实生成的前 60 bp（lm_beam8，beam=8，窗口 128）
```text
CTCTCTCTCTAACATGGTAATTCCAGCTTAGAGAACCACAGAACACCAGAAAGAAAGACA
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
```

### 3.4 逐 codeword 走查（payload nibble 固定；选哪个 codeword 是 LM+beam 的事）

| codeword# | 对应 nibble | 含义 | nibble 的候选集(节选) | 这一格真实选的 | LM 局部偏好 |
|---|---|---|---|---|---|
| 1 | 4 | 'D' 高4位 | `ACGA CGTA GATC TAGG ATCG CTCT GTAA TGGC` | **CTCT** (分 −4.63，本步最优) | CTCT ✓ |
| 2 | 4 | 'D' 低4位 | 同上 | **CTCT** | CTCT ✓ |
| 3 | 3 | '2' 高4位 | `…TCCA CATC GTCC TGTG CTAA…` | **CTAA** | TCCA(−4.89)＞CTAA(−5.43) ⚠️ |
| 4 | 2 | '2' 低4位 | `…CATG GAGT GACA…` | **CATG** | CATG ✓ |
| 5 | 4 | 'I' 高4位 | （nibble 4 候选同上） | **GTAA** | CTCT(−5.25)＞GTAA(−5.54) ⚠️ |
| 6 | 9 | 'I' 低4位 | `…TTCC CCTT…` | **TTCC** | TTCC ✓ |
| 7 | 3 | '1' 高4位 | | **AGCT** | AGCT ✓ |
| 8 | 1 | '1' 低4位 | `CACA GGAA TGAC AAGG CAGT GGTT TAGA AGCC` | **TAGA** | CAGT(−4.89)＞TAGA(−5.45) ⚠️ |
| 9 | 0 | version=1 高4位 | `ACCA CGAA GAAC TACG AGTG CGTT GAAA TCGC` | **GAAC** | GAAA(−4.77)＞GAAC(−5.24) ⚠️ |
| 10 | 1 | version=1 低4位 | （nibble 1） | **CACA** | CACA ✓ |
| 11 | 0 | flags 高4位 | （nibble 0） | **GAAC** | GAAA 更优 ⚠️ |
| 12 | 0 | flags 低4位 | （nibble 0） | **ACCA** | ACCA ✓ |
| 13 | 0 | width 高4位 | （nibble 0） | **GAAA** | GAAA ✓ |
| 14 | 0 | width 低4位 | （nibble 0） | **GAAA** | GAAA ✓ |
| 15 | 2 | height 高4位 | | **GACA** | GACA ✓ |

两个教学要点：
1. **同一 nibble（如 0）在不同位置选了不同 codeword**：`GAAC / ACCA / GAAA / GAAA`
   都反向映射回 nibble 0 —— 8 个冗余候选就是给 LM 的"风格自由度"，payload 一 bit 没变；
2. **带 ⚠️ 的格子：真实 beam 输出 ≠ 单步 LM 最优**（如第 3 格 nibble=3 选了 CTAA 而非
   TCCA）。因为 beam=8 保留 8 条完整路径，最终按**全 2092 步累计分**选赢家——早期某步
   局部让一点分，换来后面 2090 步整体更像 T2T。这就是 Beam Search 相对 greedy 的意义。

### 3.5 解码验证（反向走查，60 bp → 协议头）
```text
CTCT CTCT CTAA CATG GTAA TTCC AGCT TAGA GAAC CACA GAAC ACCA GAAA GAAA GACA
  ↓codebook 反向表
 4    4    3    2    4    9    3    1    0    1    0    0    0    0    2
  ↓每 2 nibble 拼 1 byte
 44 32 49 31 01 00 00 20 …
 = "D2I1" + version 1 + flags 0 + width 0x0020(32) …   ← 与 3.1 完全一致 ✓
```
整条 8,368 nt 解码后：payload 1024 B 与编码前灰度逐字节相等，CRC 通过，image_id=0；
500 张 × 5 方法 = 2500 次全链路 0 失败。

---

## 4. 为什么"模型评分不破坏可逆性"

- 编码时：payload（nibble 序列）由 frame 固定 → codeword 只能是该 nibble 候选集里的；
  无论 LM/beam 选哪一个，解码都回到同一个 nibble → **无损是结构保证，不是模型保证**；
- 解码时：根本不加载模型、不跑搜索、不读原图——只查表拼帧验 CRC；
- 模型唯一作用：在 8 个"等价值"里挑更符合 T2T 局部统计的那个，
  于是整条序列在 Markov3/JSD/CpG 上更接近天然（详见 FINAL_REPORT.md §final500）。

## 5. 实测效果（500 张 test）
| 方法 | 长度 | bits/nt | byte-exact | CRC | GC | maxHP | 单图耗时 |
|---|---|---|---|---|---|---|---|
| fixed_2bit | 4,184 | 2.0 | 100% | 100% | 0.53 | 399 | 0.06 s |
| random_codebook | 8,368 | 1.0 | 100% | 100% | 0.50 | 6 | 0.03 s |
| rule_greedy | 8,368 | 1.0 | 100% | 100% | 0.42 | 2 | 0.4 s |
| lm_greedy | 8,368 | 1.0 | 100% | 100% | 0.52 | 4 | 47 s |
| **lm_beam8** | 8,368 | 1.0 | 100% | 100% | 0.53 | 3 | 261 s |
