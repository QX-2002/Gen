"""dna_lm：面向 DNA 的单碱基 decoder-only 因果 Transformer 语言模型。

数据管线（本包内）
----------------------------
- :class:`dna_lm.tokenizer.DNATokenizer` -- 固定的单碱基词表
  ``[PAD] [BOS] [EOS] [UNK] A C G T N``（9 个 token），模糊 IUPAC -> ``N``
  映射并提供可选的 strict 模式，支持 encode/decode 与 JSON 序列化。
- :mod:`dna_lm.fasta` -- 流式 FASTA 读取器（分块读取，从不使用
  ``readline``，支持 gzip，严格的扩展名识别，稀疏字节标记以支持有界
  随机访问），由 :func:`dna_lm.fasta.read_region` 使用；位于
  ``artifacts/cache/fasta`` 下经过校验的持久化 record/index 缓存
  （:func:`dna_lm.fasta.load_fasta_records_cached`）可避免每次
  train / evaluate / resume 运行时重新扫描多 GB 的组装序列。
- :mod:`dna_lm.dataset` -- contig 名称规范化、确定性的
  train/val/test 划分（chr21 用于验证，chr22 用于测试，排除 chrM），以及
  可复现的窗口数据集（train 随机但有种子；eval 确定性）。

模型与评分（同级模块）
---------------------------------
- :class:`dna_lm.model.DNAConfig` / :class:`dna_lm.model.CausalDNAModel` --
  原生 PyTorch decoder-only GPT，带 RoPE、因果注意力、忽略 PAD 的
  交叉熵损失以及可选的 embedding tying。
- :class:`dna_lm.scoring.ScoreResult`、:func:`dna_lm.scoring.score_continuation`
  和 :func:`dna_lm.scoring.score_candidates` -- ``log P(candidate|context)``。

该实现可移植：仅使用通用的 ``torch`` 设备 API
（``model.to(device)``、参数设备），因此既能在 CPU 上运行，也能通过
标准 ``torch.cuda`` API 在 Hygon（海光）DCU 加速器上运行。
"""

from __future__ import annotations

__version__ = "0.1.0"

# 模型 / 评分（同级模块；为重导出到包级 API 而重新导出）。
from .model import CausalLMOutput, CausalDNAModel, DNAConfig
from .scoring import (
    ScoreResult,
    SingleBaseTokenizer,
    score_candidates,
    score_continuation,
)

# 数据管线（本包内）。
from .tokenizer import (
    BASES,
    BASE_TO_ID,
    BOS,
    BOS_ID,
    DNATokenizer,
    EOS,
    EOS_ID,
    ID_TO_BASE,
    ID_TO_SPECIAL,
    IUPAC_AMBIGUOUS,
    N_ID,
    PAD,
    PAD_ID,
    SPECIAL_TOKENS,
    StrictTokenizationError,
    TOKENIZER_VERSION,
    UNK,
    UNK_ID,
    VOCAB,
    VOCAB_SIZE,
    TokenizerError,
    build_tokenizer,
)
from .fasta import (
    FASTA_SUFFIXES,
    GZIP_SUFFIX,
    VALID_FASTA_SUFFIXES,
    CACHE_SCHEMA_VERSION,
    PARSER_VERSION,
    FastaRecord,
    default_fasta_cache_dir,
    fasta_cache_path,
    fasta_cache_status,
    file_metadata,
    find_fasta_files,
    is_fasta_path,
    iter_fasta_records,
    load_fasta_index,
    load_fasta_records_cached,
    open_maybe_gzip,
    read_region,
    save_fasta_records_cache,
    stream_contig,
)
from .dataset import (
    ContigInfo,
    DNAWindowDataset,
    SplitConfig,
    build_datasets,
    build_split_plan,
    collate_stack,
    contig_infos_from_records,
    make_deterministic_window_starts,
    make_train_windows,
    normalize_contig_name,
)

__all__ = [
    "__version__",
    # 模型 / 评分
    "CausalLMOutput",
    "CausalDNAModel",
    "DNAConfig",
    "ScoreResult",
    "SingleBaseTokenizer",
    "score_candidates",
    "score_continuation",
    # tokenizer
    "VOCAB",
    "VOCAB_SIZE",
    "BASES",
    "SPECIAL_TOKENS",
    "PAD",
    "BOS",
    "EOS",
    "UNK",
    "PAD_ID",
    "BOS_ID",
    "EOS_ID",
    "UNK_ID",
    "N_ID",
    "BASE_TO_ID",
    "ID_TO_BASE",
    "ID_TO_SPECIAL",
    "IUPAC_AMBIGUOUS",
    "TOKENIZER_VERSION",
    "TokenizerError",
    "StrictTokenizationError",
    "DNATokenizer",
    "build_tokenizer",
    # fasta
    "FASTA_SUFFIXES",
    "GZIP_SUFFIX",
    "VALID_FASTA_SUFFIXES",
    "CACHE_SCHEMA_VERSION",
    "PARSER_VERSION",
    "is_fasta_path",
    "find_fasta_files",
    "file_metadata",
    "open_maybe_gzip",
    "FastaRecord",
    "iter_fasta_records",
    "load_fasta_index",
    "default_fasta_cache_dir",
    "fasta_cache_path",
    "fasta_cache_status",
    "save_fasta_records_cache",
    "load_fasta_records_cached",
    "read_region",
    "stream_contig",
    # dataset
    "normalize_contig_name",
    "ContigInfo",
    "SplitConfig",
    "build_split_plan",
    "contig_infos_from_records",
    "make_deterministic_window_starts",
    "make_train_windows",
    "DNAWindowDataset",
    "collate_stack",
    "build_datasets",
]
