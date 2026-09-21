"""自包含的 GF(2^8) 上的 Reed-Solomon，parity 可配置。

仅用于可选的替换噪声阶段（ECC 默认**关闭**）。
RS 面向字节：它保护 *frame bytes*；DNA 中的替换错误
在解码后会翻转 base map，变成字节错误。插入/删除错误
会破坏 4-nt frame 对齐，**不**由 RS 覆盖（按规范
报告为不支持）。

约定：本原多项式 0x11D（x^8+x^4+x^3+x^2+1），生成元 2；
生成多项式 ``g(x) = prod_{j=0}^{2t-1} (x - alpha^j)``；系统
编码；伴随式 ``S_j = r(alpha^j)``；decoder = Berlekamp-Massey +
Chien search + Forney。块格式 ``RS(255, 255-2t)``；更长的消息
拆分为块（最后一块补零；解码时去掉 padding）。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

__all__ = [
    "gf_mul",
    "gf_pow",
    "gf_inv",
    "rs_encode_block",
    "rs_decode_block",
    "rs_split_encode",
    "rs_split_decode",
]

# ---------------------------------------------------------------------------
# GF(256) 表（本原多项式 0x11D，生成元 2）
# ---------------------------------------------------------------------------

_PP = 0x11D
_EXP = [0] * 512
_LOG = [0] * 256
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= _PP
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]


def gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _EXP[_LOG[a] + _LOG[b]]


def gf_pow(a: int, n: int) -> int:
    if a == 0:
        return 0 if n > 0 else 1
    return _EXP[(_LOG[a] * n) % 255]


def gf_inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("0 在 GF(256) 中无逆元")
    return _EXP[255 - _LOG[a]]


def _poly_mul(p: List[int], q: List[int]) -> List[int]:
    r = [0] * (len(p) + len(q) - 1)
    for i, pi in enumerate(p):
        if pi == 0:
            continue
        for j, qj in enumerate(q):
            if qj:
                r[i + j] ^= gf_mul(pi, qj)
    return r


def _poly_eval(p: List[int], x: int) -> int:
    # p 升幂排列：p(x) = sum p[i] * x^i
    y = 0
    for c in reversed(p):
        y = gf_mul(y, x) ^ c
    return y


def _poly_scale(p: List[int], s: int) -> List[int]:
    return [gf_mul(c, s) if c else 0 for c in p]


def _poly_add(a: List[int], b: List[int]) -> List[int]:
    n = max(len(a), len(b))
    r = [0] * n
    for i in range(n):
        r[i] = (a[i] if i < len(a) else 0) ^ (b[i] if i < len(b) else 0)
    while len(r) > 1 and r[-1] == 0:
        r.pop()
    return r


def _scale_shift(B: List[int], m: int, d: int, b: int) -> List[int]:
    """返回 x^m * (d/b) * B(x)。"""
    s = gf_mul(d, gf_inv(b))
    return [0] * m + _poly_scale(B, s)


# ---------------------------------------------------------------------------
# 编码器 / 解码器
# ---------------------------------------------------------------------------


def _generator(t: int) -> List[int]:
    g: List[int] = [1]
    for i in range(t):
        g = _poly_mul(g, [1, gf_pow(2, i)])
    return g


def rs_encode_block(msg: List[int], parity: int) -> List[int]:
    """系统 RS 编码：返回 ``msg || parity``（长度 255）。"""
    if not (1 <= parity <= 255):
        raise ValueError(f"parity 必须在 1..255，got {parity}")
    if len(msg) + parity > 255:
        raise ValueError(f"消息 {len(msg)} + parity {parity} 超过 255")
    gen = _generator(parity)
    k = len(msg)
    res = list(msg) + [0] * parity
    for i in range(k):
        coef = res[i]
        if coef != 0:
            for j in range(1, len(gen)):
                res[i + j] ^= gf_mul(gen[j], coef)
    for i in range(k):
        res[i] = msg[i]
    return res


def rs_decode_block(codeword: List[int], parity: int) -> Tuple[bool, List[int]]:
    """解码一个 RS(255, 255-parity) 块；返回 (ok, message)。"""
    if len(codeword) != 255:
        raise ValueError(f"RS 块长度必须为 255，实际 {len(codeword)}")
    k = 255 - parity

    # 伴随式 S_j = r(alpha^j)，j = 0..parity-1；encoder 以最高次项
    # 在前存储 codeword，因此对反转后的数组求值
    rrev = list(reversed(codeword))
    synd = [_poly_eval(rrev, gf_pow(2, j)) for j in range(parity)]
    if all(s == 0 for s in synd):
        return True, list(codeword[:k])

    # Berlekamp-Massey
    C: List[int] = [1]
    B: List[int] = [1]
    L = 0
    m = 1
    b = 1
    for nidx in range(parity):
        d = synd[nidx]
        for i in range(1, L + 1):
            if i < len(C):
                d ^= gf_mul(C[i], synd[nidx - i])
        if d == 0:
            m += 1
        elif 2 * L <= nidx:
            T = list(C)
            C = _poly_add(C, _scale_shift(B, m, d, b))
            L = nidx + 1 - L
            B = T
            b = d
            m = 1
        else:
            C = _poly_add(C, _scale_shift(B, m, d, b))
            m += 1
    if 2 * L > parity:
        return False, list(codeword[:k])

    # Chien search。encoder 的系统除法从最高次项为
    # codeword 数组建立索引（res[0] = x^254 系数），因此数组
    # 索引 i 处的错误具有 locator X = alpha^(254-i)；Lambda(X^-1) = 0，
    # 其中 X^-1 = alpha^(i+1)（mod 255）。在 0..254 中寻找 i。
    err_pos = []
    for i in range(255):
        if _poly_eval(C, gf_pow(2, (i + 1) % 255)) == 0:
            err_pos.append(i)
    if len(err_pos) != L:
        return False, list(codeword[:k])

    # Omega(x) = S(x) * Lambda(x) mod x^parity
    Omega = [0] * parity
    for j in range(parity):
        if synd[j] == 0:
            continue
        for i in range(len(C)):
            if i + j < parity:
                Omega[i + j] ^= gf_mul(synd[j], C[i])

    # Lambda'(x)
    Cp = [0] * max(len(C) - 1, 1)
    for i in range(1, len(C)):
        if i % 2 == 1:
            Cp[i - 1] = C[i]

    out = list(codeword)
    for pos in err_pos:
        X = gf_pow(2, (254 - pos) % 255)   # 定位子 alpha^(254-pos)
        Xinv = gf_pow(2, (pos + 1) % 255)  # alpha^(pos+1)
        OmegaX = _poly_eval(Omega, Xinv)
        CpX = _poly_eval(Cp, Xinv)
        if CpX == 0:
            return False, list(codeword[:k])
        mag = gf_mul(X, gf_mul(OmegaX, gf_inv(CpX)))  # Forney（根从 alpha^0 开始）
        out[pos] ^= mag

    out_rev = list(reversed(out))
    if all(_poly_eval(out_rev, gf_pow(2, j)) == 0 for j in range(parity)):
        return True, list(out[:k])
    return False, list(out[:k])


# ---------------------------------------------------------------------------
# 消息级辅助函数
# ---------------------------------------------------------------------------


def rs_split_encode(data: bytes, parity: int) -> bytes:
    """将任意字节编码为 RS(255, 255-parity) 块（带 padding）。"""
    k = 255 - parity
    if k < 1:
        raise ValueError(f"parity {parity} 过大")
    out = bytearray()
    if not data:
        data = b"\x00"
    for i in range(0, len(data), k):
        blk = list(data[i : i + k]) + [0] * (k - min(k, len(data) - i))
        out.extend(rs_encode_block(blk, parity))
    return bytes(out)


def rs_split_decode(
    data: bytes, parity: int, original_len: Optional[int] = None
) -> Tuple[bool, bytes]:
    """将 RS 块解码回字节；返回 (ok, recovered)。"""
    k = 255 - parity
    if len(data) % 255 != 0:
        return False, b""
    out = bytearray()
    ok = True
    for i in range(0, len(data), 255):
        block_ok, msg = rs_decode_block(list(data[i : i + 255]), parity)
        ok = ok and block_ok
        out.extend(msg)
    if original_len is not None:
        out = out[:original_len]
    return ok, bytes(out)


if __name__ == "__main__":
    msg = list(range(223))
    code = rs_encode_block(msg, 32)
    for bad in ([5], [5, 100], [5, 100, 200]):
        c = list(code)
        for p in bad:
            c[p] ^= 0xFF
        ok, dec = rs_decode_block(c, 32)
        print(f"errors={bad}: ok={ok} match={dec == msg}")
