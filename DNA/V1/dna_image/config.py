"""配置加载辅助函数（YAML -> dataclasses）。"""

from __future__ import annotations

from typing import Any, Dict

import yaml

from dna_image.constraints import ConstraintsConfig
from dna_image.search import SearchConfig

__all__ = ["load_yaml", "load_codec_config", "ConstraintsConfig", "SearchConfig"]


def load_yaml(path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_codec_config(path: str = "configs/codec_v1.yaml") -> Dict[str, Any]:
    return load_yaml(path)


def search_config_from_codec(cfg: Dict[str, Any], **overrides) -> SearchConfig:
    """从 codec_v1.yaml 的 ``search:`` 块构建 SearchConfig。"""
    block = dict(cfg.get("search", {}))
    block.update(overrides)
    return SearchConfig.from_dict(block)


def constraints_from_codec(cfg: Dict[str, Any], **overrides) -> ConstraintsConfig:
    block = dict(cfg.get("constraints", {}))
    block.update(overrides)
    return ConstraintsConfig.from_dict(block)
