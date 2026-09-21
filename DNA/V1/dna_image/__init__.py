"""CIFAR-10 灰度图 -> T2T 风格 DNA 可逆编码流水线。

包结构（对应 ``CIFAR10_DNA_FULL_PROJECT_AGENT_PROMPT.md``）：

* :mod:`dna_image.cifar`        -- 只读 CIFAR-10 batch 读取器
* :mod:`dna_image.grayscale`    -- 确定性整数 RGB->gray
* :mod:`dna_image.frame`        -- 带版本号的二进制 frame + CRC32（torch-free）
* :mod:`dna_image.codebook`     -- 冻结的可逆 4-bit -> 4-nt codebook
* :mod:`dna_image.constraints`  -- 硬/软规则约束（增量式）
* :mod:`dna_image.search`       -- random / rule_greedy / lm_greedy / lm_beam
* :mod:`dna_image.scorer`       -- DnaScorer 适配器（reference + batched LM）
* :mod:`dna_image.encoder`      -- image -> DNA 流水线
* :mod:`dna_image.decoder`      -- DNA -> frame -> 灰度图（torch-free）
* :mod:`dna_image.metrics`      -- 风格 / 可逆性 / 效率指标
* :mod:`dna_image.noise`        -- 替换噪声实验（可选）

DNA 语言模型**仅**作为风格 scorer；可逆性由确定性的 frame 协议 + codebook
保证。解码过程从不加载模型，也从不读取 CIFAR-10 图像或 sidecar payload。
"""

__version__ = "1.0.0"
