"""GF(256) 上自包含的 Reed-Solomon（字节级）ECC。

本模块不依赖任何遗留包。它实现系统化 RS 码，本原多项式为
0x11d (x^8 + x^4 + x^3 + x^2 + 1)，生成元为 2。码字为 255 字节，
其中 nsym 个为校验字节，与 dna_mvp.frame 使用的分块组帧一致。

伴随式使用 S_k = c(alpha^k)，k = 0 .. nsym-1，因此有效码字的伴随式
全为零。解码用 Berlekamp-Massey 求错误定位多项式，用 Chien 搜索定位
错误，并求解所得的 Vandermonde 方程组得到错误幅值。插入和删除不在
处理范围内。
"""
from __future__ import annotations

from typing import Iterable, Tuple

PRIMITIVE_POLY = 0x11D
BLOCK_SIZE = 255
MAX_PARITY = 254

_EXP = [0] * 512
_LOG = [0] * 256
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= PRIMITIVE_POLY
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]


def gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _EXP[_LOG[a] + _LOG[b]]


def gf_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("division by zero in GF(256)")
    if a == 0:
        return 0
    return _EXP[(_LOG[a] - _LOG[b]) % 255]


def gf_pow(a: int, power: int) -> int:
    if power == 0:
        return 1
    if a == 0:
        return 0
    return _EXP[(_LOG[a] * power) % 255]


def gf_inverse(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("zero has no inverse")
    return _EXP[(255 - _LOG[a]) % 255]


def _poly_mul(p: Iterable[int], q: Iterable[int]) -> list:
    a = list(p)
    b = list(q)
    out = [0] * (len(a) + len(b) - 1)
    for i, av in enumerate(a):
        if av == 0:
            continue
        for j, bv in enumerate(b):
            out[i + j] ^= gf_mul(av, bv)
    return out


def _poly_eval(poly: list, x: int) -> int:
    y = 0
    for coef in poly:
        y = gf_mul(y, x) ^ coef
    return y


def _poly_add(a: list, b: list) -> list:
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(len(a)):
        out[n - len(a) + i] ^= a[i]
    for i in range(len(b)):
        out[n - len(b) + i] ^= b[i]
    return out


def _poly_scale(a: list, s: int) -> list:
    return [gf_mul(x, s) for x in a]


def rs_generator(nsym: int) -> list:
    """返回 RS 生成多项式系数（最高次项在前）。"""
    if not 1 <= nsym <= MAX_PARITY:
        raise ValueError("nsym must be in 1..254")
    g = [1]
    for i in range(nsym):
        g = _poly_mul(g, [1, gf_pow(2, i)])
    return g


def rs_encode(data: bytes, nsym: int) -> bytes:
    """将数据（长度 <= 255-nsym）系统化编码为 255 字节块。"""
    msg = bytes(data)
    if not 1 <= nsym <= MAX_PARITY:
        raise ValueError("nsym must be in 1..254")
    if len(msg) > BLOCK_SIZE - nsym:
        raise ValueError("message too long for a single RS block")
    gen = rs_generator(nsym)
    out = list(msg) + [0] * nsym
    for i in range(len(msg)):
        coef = out[i]
        if coef:
            for j in range(1, len(gen)):
                if gen[j]:
                    out[i + j] ^= gf_mul(gen[j], coef)
    # 除法也会扰动数据位置；系统化输出将原始消息保留在高位字节中。
    out[:len(msg)] = msg
    return bytes(out)


def rs_syndromes(block: bytes, nsym: int) -> list:
    return [_poly_eval(list(block), gf_pow(2, k)) for k in range(nsym)]


def _berlekamp_massey(syndromes: list) -> list:
    """返回错误定位多项式（最高次项在前）。"""
    err_loc = [1]
    old_loc = [1]
    for i in range(len(syndromes)):
        delta = syndromes[i]
        for j in range(1, len(err_loc)):
            delta ^= gf_mul(err_loc[-(j + 1)], syndromes[i - j])
        old_loc = old_loc + [0]
        if delta != 0:
            if len(old_loc) > len(err_loc):
                new_loc = _poly_scale(old_loc, delta)
                old_loc = _poly_scale(err_loc, gf_inverse(delta))
                err_loc = new_loc
            err_loc = _poly_add(err_loc, _poly_scale(old_loc, delta))
    while len(err_loc) and err_loc[0] == 0:
        err_loc.pop(0)
    return err_loc


def _solve_gf(mat: list, rhs: list, n: int) -> list | None:
    """对 n x n 方程组在 GF(256) 上做高斯消元。"""
    a = [row[:] + [rhs[i]] for i, row in enumerate(mat[:n])]
    for col in range(n):
        pivot = None
        for row in range(col, n):
            if a[row][col]:
                pivot = row
                break
        if pivot is None:
            return None
        a[col], a[pivot] = a[pivot], a[col]
        inv = gf_inverse(a[col][col])
        a[col] = [gf_mul(x, inv) for x in a[col]]
        for row in range(n):
            if row != col and a[row][col]:
                factor = a[row][col]
                a[row] = [a[row][k] ^ gf_mul(factor, a[col][k]) for k in range(n + 1)]
    return [a[i][n] for i in range(n)]


def rs_decode(block: bytes, nsym: int) -> Tuple[bool, bytes]:
    """解码一个 255 字节的 RS 块，最多纠正 nsym//2 个字节错误。

    返回 (ok, message)，当块无法纠正时 ok 为 False。
    消息长度为 255-nsym。
    """
    r = bytes(block)
    if len(r) != BLOCK_SIZE:
        raise ValueError("RS block must be exactly 255 bytes")
    if not 1 <= nsym <= MAX_PARITY:
        raise ValueError("nsym must be in 1..254")
    msg_out = list(r)
    synd = rs_syndromes(r, nsym)
    if max(synd) == 0:
        return True, bytes(msg_out[: BLOCK_SIZE - nsym])
    err_loc = _berlekamp_massey(synd)
    ne = len(err_loc) - 1
    if ne == 0 or 2 * ne > nsym:
        return False, bytes(msg_out[: BLOCK_SIZE - nsym])
    positions = []
    for i in range(BLOCK_SIZE):
        x = gf_pow(2, (-i) % 255)
        if _poly_eval(err_loc, x) == 0:
            positions.append(BLOCK_SIZE - 1 - i)
    if len(positions) != ne:
        return False, bytes(msg_out[: BLOCK_SIZE - nsym])
    positions.sort()
    xs = [gf_pow(2, BLOCK_SIZE - 1 - p) for p in positions]
    mat = [[gf_pow(xs[i], k) for i in range(ne)] for k in range(ne)]
    vals = _solve_gf(mat, synd[:ne], ne)
    if vals is None:
        return False, bytes(msg_out[: BLOCK_SIZE - nsym])
    for p, e in zip(positions, vals):
        msg_out[p] ^= e
    if max(rs_syndromes(bytes(msg_out), nsym)) != 0:
        return False, bytes(msg_out[: BLOCK_SIZE - nsym])
    return True, bytes(msg_out[: BLOCK_SIZE - nsym])


def rs_split_encode(data: bytes, nsym: int) -> bytes:
    """将任意字节编码为 255 字节的 RS 块（末块补零）。"""
    if not 1 <= nsym <= MAX_PARITY:
        raise ValueError("nsym must be in 1..254")
    payload = bytes(data)
    capacity = BLOCK_SIZE - nsym
    out = bytearray()
    if not payload:
        return bytes(out)
    for i in range(0, len(payload), capacity):
        chunk = payload[i:i + capacity]
        if len(chunk) < capacity:
            chunk = chunk + b"\x00" * (capacity - len(chunk))
        out.extend(rs_encode(chunk, nsym))
    return bytes(out)


def rs_split_decode(encoded: bytes, nsym: int, message_length: int) -> Tuple[bool, bytes]:
    """解码 rs_split_encode 生成的块，并截断到 message_length。"""
    blob = bytes(encoded)
    if not 1 <= nsym <= MAX_PARITY:
        raise ValueError("nsym must be in 1..254")
    if len(blob) % BLOCK_SIZE:
        raise ValueError("encoded ECC payload must be a multiple of 255 bytes")
    if message_length < 0:
        raise ValueError("message_length must be non-negative")
    if message_length == 0:
        return (len(blob) == 0), b""
    out = bytearray()
    all_ok = True
    for i in range(0, len(blob), BLOCK_SIZE):
        ok, msg = rs_decode(blob[i:i + BLOCK_SIZE], nsym)
        all_ok = all_ok and ok
        out.extend(msg)
    if len(out) < message_length:
        return False, bytes(out[:message_length])
    return all_ok, bytes(out[:message_length])



def rs_short_encode(data: bytes, nsym: int) -> bytes:
    """系统化缩短 RS 码字：消息后接 nsym 个校验字节。

    返回 len(data)+nsym 字节（不填充到 255 字节），要求数据长度
    <= 255-nsym。这是逐块 codec 使用的紧凑形式。
    """
    return rs_encode(data, nsym)


def rs_short_syndromes(block: bytes, nsym: int) -> list:
    return [_poly_eval(list(block), gf_pow(2, k)) for k in range(nsym)]


def rs_short_decode(block: bytes, nsym: int) -> Tuple[bool, bytes]:
    """解码任意长度 n <= 255 的缩短系统化 RS 码字。

    返回 (ok, message)，消息长度为 n-nsym。最多纠正 nsym//2 个字节错误。
    与 rs_decode 不同，它不要求完整的 255 字节块。
    """
    r = bytes(block)
    n = len(r)
    if not 1 <= nsym <= MAX_PARITY:
        raise ValueError("nsym must be in 1..254")
    if n <= nsym or n > BLOCK_SIZE:
        raise ValueError("shortened block length out of range")
    synd = rs_short_syndromes(r, nsym)
    if max(synd) == 0:
        return True, r[: n - nsym]
    err_loc = _berlekamp_massey(synd)
    ne = len(err_loc) - 1
    if ne == 0 or 2 * ne > nsym:
        return False, r[: n - nsym]
    positions = []
    for p in range(n):
        x = gf_pow(2, (-(n - 1 - p)) % 255)
        if _poly_eval(err_loc, x) == 0:
            positions.append(p)
    if len(positions) != ne:
        return False, r[: n - nsym]
    msg = list(r)
    xs = [gf_pow(2, (n - 1 - p) % 255) for p in positions]
    mat = [[gf_pow(xs[i], k) for i in range(ne)] for k in range(ne)]
    vals = _solve_gf(mat, synd[:ne], ne)
    if vals is None:
        return False, r[: n - nsym]
    for p, e in zip(positions, vals):
        msg[p] ^= e
    if max(rs_short_syndromes(bytes(msg), nsym)) != 0:
        return False, r[: n - nsym]
    return True, bytes(msg[: n - nsym])


__all__ = [
    "PRIMITIVE_POLY", "BLOCK_SIZE", "MAX_PARITY", "gf_mul", "gf_div", "gf_pow",
    "gf_inverse", "rs_generator", "rs_encode", "rs_decode", "rs_split_encode",
    "rs_split_decode", "rs_short_encode", "rs_short_decode",
]
