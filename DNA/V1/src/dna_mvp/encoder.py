"""暴露 MVP DNA 编码器的兼容模块。"""
from .codec import DNAEncoder, RangeCodec, CodecError, encode
__all__ = ["DNAEncoder", "RangeCodec", "CodecError", "encode"]
