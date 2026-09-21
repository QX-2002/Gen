"""暴露 MVP DNA 解码器的兼容模块。"""
from .codec import DNADecoder, RangeCodec, CodecError, decode

__all__ = ["DNADecoder", "RangeCodec", "CodecError", "decode"]
