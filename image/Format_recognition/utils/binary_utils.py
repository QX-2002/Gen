"""
Binary stream processing utilities.
Handles reading, converting, and analyzing raw binary data from image files.
"""

import numpy as np
import struct
from typing import Tuple, Optional


# ==================== File format signatures (Magic Numbers) ====================
MAGIC_BYTES = {
    'jpeg': bytes([0xFF, 0xD8, 0xFF]),       # JPEG SOI marker
    'png':  bytes([0x89, 0x50, 0x4E, 0x47]),  # PNG signature
    'bmp':  bytes([0x42, 0x4D]),               # 'BM'
}

# BMP header size for 24-bit color images (14 file header + 40 DIB header)
BMP_HEADER_SIZE = 54


def read_raw_bytes(filepath: str, max_len: Optional[int] = None) -> bytes:
    """
    Read file as raw bytes without any decoding.

    Args:
        filepath: Path to the file
        max_len: Maximum number of bytes to read (None = entire file)

    Returns:
        Raw bytes content
    """
    with open(filepath, 'rb') as f:
        if max_len is not None:
            return f.read(max_len)
        return f.read()


def format_from_bytes(raw_bytes: bytes) -> str:
    """
    Identify image format by checking magic bytes (ground-truth oracle).

    Uses file headers to determine format. Useful for verifying
    the classifier's predictions.

    Args:
        raw_bytes: Raw binary data

    Returns:
        'jpeg', 'png', 'bmp', or 'unknown'
    """
    for fmt, magic in MAGIC_BYTES.items():
        if raw_bytes[:len(magic)] == magic:
            return fmt
    return 'unknown'


def bytes_to_numpy(raw_bytes: bytes, max_len: int) -> np.ndarray:
    """
    Convert raw bytes to numpy array of uint8, with padding/truncation.

    Args:
        raw_bytes: Raw binary data
        max_len: Target length for the array

    Returns:
        numpy array of shape (max_len,) with values in [0, 255]
    """
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if len(arr) >= max_len:
        return arr[:max_len]
    else:
        padding = np.zeros(max_len - len(arr), dtype=np.uint8)
        return np.concatenate([arr, padding])


def bytes_to_bits(raw_bytes: bytes) -> np.ndarray:
    """
    Convert bytes to bit representation (0/1 array).
    Each byte becomes 8 bits.

    Returns:
        numpy array of shape (len(raw_bytes) * 8,) with values 0 or 1
    """
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bits = np.unpackbits(arr)
    return bits


def strip_bmp_header(bmp_bytes: bytes) -> Optional[bytes]:
    """
    Remove BMP header to extract pixel data.

    Standard BMP header is 54 bytes for 24-bit color images.
    (14-byte file header + 40-byte DIB header)

    Args:
        bmp_bytes: Raw BMP file bytes

    Returns:
        Pixel data bytes, or None if file is too short
    """
    if len(bmp_bytes) <= BMP_HEADER_SIZE:
        return None
    return bmp_bytes[BMP_HEADER_SIZE:]


def get_bmp_info(bmp_bytes: bytes) -> Tuple[int, int, int]:
    """
    Extract BMP image dimensions and bit depth from header.

    Returns:
        (width, height, bit_depth)
    """
    if len(bmp_bytes) < 54:
        raise ValueError("BMP file too short for header")

    # DIB header starts at byte 14
    # Width at offset 18 (4 bytes, little-endian)
    width = struct.unpack('<I', bmp_bytes[18:22])[0]
    # Height at offset 22 (4 bytes, little-endian)
    height = struct.unpack('<I', bmp_bytes[22:26])[0]
    # Bit depth at offset 28 (2 bytes, little-endian)
    bit_depth = struct.unpack('<H', bmp_bytes[28:30])[0]

    return width, height, bit_depth


def bytes_to_image_shape(bytes_len: int, channels: int = 3) -> Tuple[int, int]:
    """
    Given the length of raw pixel bytes (after header),
    estimate the closest H x W shape that matches.

    Used for reshaping 1D byte streams back to 2D grid for visualization.

    Args:
        bytes_len: Number of bytes in pixel data
        channels: Number of color channels (3 for RGB, 1 for grayscale)

    Returns:
        (height, width) tuple
    """
    total_pixels = bytes_len // channels
    side = int(np.sqrt(total_pixels))
    while side > 0:
        if side * side * channels <= bytes_len:
            break
        side -= 1
    return side, side


def pad_to_multiple(data: np.ndarray, multiple: int = 4, pad_value: int = 0) -> np.ndarray:
    """
    Pad data to be a multiple of `multiple`.
    BMP rows are padded to multiples of 4 bytes.
    """
    remainder = len(data) % multiple
    if remainder == 0:
        return data
    padding = np.zeros(multiple - remainder, dtype=data.dtype) + pad_value
    return np.concatenate([data, padding])


def compute_byte_statistics(raw_bytes: bytes) -> dict:
    """
    Compute statistical properties of byte stream.
    Useful for analyzing format differences without relying on magic bytes.

    Returns:
        Dictionary with mean, std, entropy, histogram of byte values
    """
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)

    # Basic statistics
    stats = {
        'length': len(arr),
        'mean': float(np.mean(arr)),
        'std': float(np.std(arr)),
        'min': int(np.min(arr)),
        'max': int(np.max(arr)),
    }

    # Entropy
    if len(arr) > 0:
        hist, _ = np.histogram(arr, bins=256, range=(0, 256))
        hist = hist / hist.sum()
        hist = hist[hist > 0]
        stats['entropy'] = float(-np.sum(hist * np.log2(hist)))
    else:
        stats['entropy'] = 0.0

    return stats
