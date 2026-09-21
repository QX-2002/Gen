"""用于 T2T-CHM13 语言模型的单碱基 DNA tokenizer。

词表（固定 9 项，id 稳定）::

    [PAD] [BOS] [EOS] [UNK]  A  C  G  T  N
      0     1     2     3    4  5  6  7  8

规则
-----
- 一个碱基 -> 一个 token。不使用 BPE / WordPiece / k-mers。
- 编码前输入会规范化为大写。
- IUPAC 模糊碱基代码（R Y S W K M B D H V）默认映射为 ``N`` 并计数
  （fuzzy 模式）。在 ``strict`` 模式下，任何不在 ``A/C/G/T/N`` 内的
  字符（不区分大小写）都会抛出 :class:`StrictTokenizationError`。
- 既非规范碱基也非 IUPAC 模糊代码的字符（例如 ``U``、数字、
  ``.``、``-``）默认映射为 ``[UNK]``，并单独
  计数。
- ``encode`` 绝不产生 ``[PAD]``；它存在是为了在训练时把 padding
  位置从损失中屏蔽掉。
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# 词表常量（不要重排：id 是 checkpoint 格式的一部分）
# ---------------------------------------------------------------------------

PAD = "[PAD]"
BOS = "[BOS]"
EOS = "[EOS]"
UNK = "[UNK]"

SPECIAL_TOKENS: List[str] = [PAD, BOS, EOS, UNK]

# 规范的单碱基，顺序与模型词表一致。
BASES: List[str] = ["A", "C", "G", "T", "N"]

VOCAB: List[str] = SPECIAL_TOKENS + BASES
VOCAB_SIZE: int = len(VOCAB)  # 9

PAD_ID: int = 0
BOS_ID: int = 1
EOS_ID: int = 2
UNK_ID: int = 3
N_ID: int = 8

BASE_TO_ID: Dict[str, int] = {b: VOCAB.index(b) for b in BASES}  # A=4 C=5 G=6 T=7 N=8
ID_TO_BASE: Dict[int, str] = {i: b for b, i in BASE_TO_ID.items()}
SPECIAL_TO_ID: Dict[str, int] = {s: i for i, s in enumerate(SPECIAL_TOKENS)}
ID_TO_SPECIAL: Dict[int, str] = {i: s for i, s in enumerate(SPECIAL_TOKENS)}

# IUPAC 核酸模糊代码（不包括 N，因为 N 是规范 token）。
IUPAC_AMBIGUOUS: str = "RYSWKMBDHV"

TOKENIZER_VERSION: int = 1

# ``encode(..., stats=...)`` 接受的键。
STAT_AMBIGUOUS = "ambiguous"   # 映射为 N 的 IUPAC 代码（fuzzy 模式）
STAT_OTHER = "other"           # 映射为 [UNK] 的非规范、非 IUPAC 字符


class TokenizerError(ValueError):
    """tokenizer 错误的基类。"""


class StrictTokenizationError(TokenizerError):
    """当 ``strict=True`` 且遇到非 A/C/G/T/N 字符时抛出。"""


class DNATokenizer:
    """固定词表的单碱基 DNA tokenizer。

    词表是本模块的常量；该类的存在是为了让 tokenizer 实例（连同其
    词表/配置）可以随模型 checkpoint 一起序列化，并确定性地重新
    加载。
    """

    def __init__(self) -> None:
        self.vocab: List[str] = list(VOCAB)
        self.special_tokens: List[str] = list(SPECIAL_TOKENS)
        self.bases: List[str] = list(BASES)
        self.version: int = TOKENIZER_VERSION

    # -- id -----------------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_token_id(self) -> int:
        return PAD_ID

    @property
    def bos_token_id(self) -> int:
        return BOS_ID

    @property
    def eos_token_id(self) -> int:
        return EOS_ID

    @property
    def unk_token_id(self) -> int:
        return UNK_ID

    @property
    def n_token_id(self) -> int:
        return N_ID

    @property
    def base_token_ids(self) -> List[int]:
        """五个规范单碱基 token（A C G T N）的 id。"""
        return [BASE_TO_ID[b] for b in BASES]

    def token_list(self) -> List[str]:
        return list(self.vocab)

    # -- 编码 ------------------------------------------------------------
    def encode(
        self,
        sequence: str,
        add_bos: bool = False,
        add_eos: bool = False,
        strict: bool = False,
        stats: Optional[Dict[str, int]] = None,
    ) -> List[int]:
        """将 DNA 字符串编码为 token id。

        Args:
            sequence: 原始 DNA（任意大小写；此处不剥离空白字符——
                FASTA 层已经移除它们）。
            add_bos: 在前面添加 ``[BOS]``。
            add_eos: 在末尾添加 ``[EOS]``。
            strict: 对任何不在 ``A/C/G/T/N`` 中的字符（转为大写后）
                抛出 :class:`StrictTokenizationError`。
            stats: 可选的整数值 dict，会被就地累加：``ambiguous``
                （映射为 N 的 IUPAC 代码）与 ``other``（映射为 [UNK]
                的字符）。传入 ``{"ambiguous": 0, "other": 0}`` 即可
                收集计数。
        """
        seq = sequence.upper()
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_token_id)
        for ch in seq:
            bid = BASE_TO_ID.get(ch)
            if bid is not None:
                ids.append(bid)
            elif ch in IUPAC_AMBIGUOUS:
                if strict:
                    raise StrictTokenizationError(
                        f"strict mode: IUPAC ambiguity code {ch!r} (mapped to N "
                        f"only in fuzzy mode) at input position {len(ids)}"
                    )
                ids.append(N_ID)
                if stats is not None:
                    stats[STAT_AMBIGUOUS] = stats.get(STAT_AMBIGUOUS, 0) + 1
            else:
                if strict:
                    raise StrictTokenizationError(
                        f"strict mode: character {ch!r} (U+{ord(ch):04X}) is "
                        f"not a canonical DNA base at input position {len(ids)}"
                    )
                ids.append(self.unk_token_id)
                if stats is not None:
                    stats[STAT_OTHER] = stats.get(STAT_OTHER, 0) + 1
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def encode_sequence(
        self,
        sequence: str,
        strict: bool = False,
        stats: Optional[Dict[str, int]] = None,
    ) -> List[int]:
        """不带特殊 token 的 :meth:`encode` 别名。"""
        return self.encode(sequence, strict=strict, stats=stats)

    # -- 解码 ------------------------------------------------------------
    def decode(self, ids: List[int], skip_special: bool = False) -> str:
        """将 id 解码回字符串。

        除非 ``skip_special=True``，否则特殊 id 会渲染为其占位文本
        （``[PAD]`` 等）。未知/越界的 id 解码为 ``[UNK]``（当
        ``skip_special=True`` 时则被丢弃）。
        """
        out: List[str] = []
        for i in ids:
            if i in ID_TO_BASE:
                out.append(ID_TO_BASE[i])
            elif i in ID_TO_SPECIAL:
                if not skip_special:
                    out.append(ID_TO_SPECIAL[i])
            else:
                if not skip_special:
                    out.append(UNK)
        return "".join(out)

    def decode_bases(self, ids: List[int]) -> str:
        """将 id 解码为纯 ACGTN 字符串，丢弃特殊 token。"""
        return self.decode(ids, skip_special=True)

    # -- 序列化 -------------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return {
            "class": "DNATokenizer",
            "version": self.version,
            "vocab": list(self.vocab),
            "special_tokens": list(self.special_tokens),
            "bases": list(self.bases),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "DNATokenizer":
        expected = list(VOCAB)
        got = list(data.get("vocab", []))
        if got != expected:
            raise TokenizerError(
                f"vocabulary mismatch: checkpoint has {got}, code expects {expected}"
            )
        return cls()

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, sort_keys=True)
            fh.write("\n")

    @classmethod
    def from_json(cls, path: str) -> "DNATokenizer":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    # -- 杂项 ----------------------------------------------------------------
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DNATokenizer):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __repr__(self) -> str:  # pragma: no cover - 调试辅助
        return (
            f"DNATokenizer(vocab_size={self.vocab_size}, "
            f"bases={''.join(self.bases)}, version={self.version})"
        )


def build_tokenizer(config: Optional[Dict[str, object]] = None) -> DNATokenizer:
    """根据（可选的）模型配置构建固定的单碱基 tokenizer。

    单碱基词表是本模块的常量，因此接受 *config* 只是为了与 checkpoint
    重载代码保持 API 兼容，但并不会读取其内容。若某个配置请求了
    不同的 tokenization family（例如 k-mers），
    则会被拒绝。
    """
    if isinstance(config, dict):
        family = config.get("tokenizer_family") or config.get("tokenizer")
        if family is not None and family not in ("single_base", "single-base", "char"):
            raise TokenizerError(
                f"unsupported tokenizer family {family!r}: only the fixed "
                "single-base vocabulary is implemented"
            )
    return DNATokenizer()


__all__ = [
    "PAD",
    "BOS",
    "EOS",
    "UNK",
    "SPECIAL_TOKENS",
    "BASES",
    "VOCAB",
    "VOCAB_SIZE",
    "PAD_ID",
    "BOS_ID",
    "EOS_ID",
    "UNK_ID",
    "N_ID",
    "BASE_TO_ID",
    "ID_TO_BASE",
    "SPECIAL_TO_ID",
    "ID_TO_SPECIAL",
    "IUPAC_AMBIGUOUS",
    "TOKENIZER_VERSION",
    "TokenizerError",
    "StrictTokenizationError",
    "DNATokenizer",
    "build_tokenizer",
]
