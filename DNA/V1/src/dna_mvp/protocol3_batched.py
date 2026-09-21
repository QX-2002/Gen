"""批量 P3 codec：每一步用一次 GPU 前向编码多个 payload。

单序列 BlockCodec3 仍是可移植的参考实现。这里每个 payload 的每个块都被
展平成一个同步的算术批次，因此 DNA LM 以较大的 batch size 运行，加速器
得到充分利用。与 MVP2 批量 codec 一样，编码和解码必须使用相同的批次构造。

为跨设备可移植性使用较粗的 total frequency（256）；默认的 65536 在
CPU/GPU 之间不可移植（见 MVP3_REPORT.md 第 3.3 节）。
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from .protocol2 import BatchedStreamCodec
from .protocol3 import (
    ERR_ECC, ERR_PARAMS, ERR_VERSION, P3_GLOBAL, P3_GLOBAL_SIZE, P3_MAGIC,
    P3_PREAMBLE_ID, BlockCodec3, BlockDecodeError, Codec3Error, P3DecodeResult,
    P3Params, PAD_BASE,
)


class BatchedBlockCodec3:
    def __init__(self, model, params: P3Params, calibration=None, constraint=None,
                 constraints: Optional[Sequence] = None, device: Optional[str] = None,
                 context_window: Optional[int] = None):
        self.params = params
        self.framer = BlockCodec3(None, params, constraint)
        self.stream = BatchedStreamCodec(
            model, calibration=calibration, constraint=constraint, constraints=constraints,
            total=params.total, source_bytes=params.source_bytes, device=device,
            context_window=context_window)

    def encode_payloads(self, payloads: Sequence[bytes], nonces: Sequence[int],
                        flags: Optional[Sequence[int]] = None) -> List[str]:
        all_sources: List[bytes] = []
        counts: List[int] = []
        for k, (payload, nonce) in enumerate(zip(payloads, nonces)):
            fl = int(flags[k]) if flags is not None else 0
            srcs, _n = self.framer.build_sources(payload, nonce=nonce, flags=fl)
            all_sources.extend(srcs)
            counts.append(len(srcs))
        inner = self.stream.encode(all_sources)
        L = self.params.dna_block_len
        blocks: List[str] = []
        for s in inner:
            if len(s) > L:
                raise Codec3Error("block does not fit in dna_block_len")
            blocks.append(self.framer.outer_encode(s + PAD_BASE * (L - len(s))))
        out: List[str] = []
        k = 0
        for n in counts:
            out.append("".join(blocks[k:k + n]))
            k += n
        return out

    def decode_payloads(self, dnas: Sequence[str]) -> List[P3DecodeResult]:
        B = self.params.block_dna_len
        chunks: List[str] = []
        layout: List = []
        for dna in dnas:
            n = len(dna) // B
            layout.append((n, len(dna) % B))
            for i in range(n):
                chunks.append(dna[i * B:(i + 1) * B])
        inner: List[Optional[bytes]] = [None] * len(chunks)
        idx: List[int] = []
        for i, ch in enumerate(chunks):
            try:
                inner[i] = self.framer.outer_decode(ch)
                idx.append(i)
            except BlockDecodeError:
                inner[i] = None
        if idx:
            dec = self.stream.decode_padded([inner[i] for i in idx])
            for j, i in enumerate(idx):
                inner[i] = dec[j]
        out: List[P3DecodeResult] = []
        k = 0
        for n, rem in layout:
            res = P3DecodeResult(n_blocks=n, truncated=bool(rem))
            data = {}
            preamble = None
            for i in range(k, k + n):
                src = inner[i]
                if src is None:
                    res.block_status.append(ERR_ECC)
                    res.block_ids.append(-1)
                    continue
                try:
                    bid, pay, _salt = self.framer.parse_block_body(src)
                except BlockDecodeError as exc:
                    res.block_status.append(exc.kind)
                    res.block_ids.append(-1)
                    continue
                res.block_status.append("ok")
                res.block_ids.append(bid)
                res.block_payloads[int(bid)] = pay
                if bid == P3_PREAMBLE_ID:
                    preamble = pay
                else:
                    data[bid] = pay
            self._finalize(res, data, preamble)
            out.append(res)
            k += n
        return out

    def _finalize(self, res: P3DecodeResult, data_blocks, preamble_payload) -> None:
        n_expected = 0
        if preamble_payload is not None and len(preamble_payload) >= P3_GLOBAL_SIZE:
            try:
                magic, version, codec_id, flags, count, total, nonce, P, L, ei, eo, sb, _ = \
                    P3_GLOBAL.unpack(preamble_payload[:P3_GLOBAL_SIZE])
                if magic != P3_MAGIC:
                    raise BlockDecodeError(ERR_VERSION, "bad magic")
                if version != self.params.version:
                    raise BlockDecodeError(ERR_VERSION, "version")
                if (P, L, ei, eo, sb) != (self.params.block_payload_bytes, self.params.dna_block_len,
                                          self.params.ecc_inner, self.params.ecc_outer,
                                          self.params.salt_bytes):
                    raise BlockDecodeError(ERR_PARAMS, "preamble params mismatch")
                res.preamble_ok = True
                res.params_ok = True
                res.nonce = int(nonce)
                res.flags = int(flags)
                res.payload_bytes = int(total)
                n_expected = int(count)
            except Exception:
                res.preamble_ok = False
                n_expected = (max(data_blocks) + 1) if data_blocks else 0
                res.payload_bytes = sum(len(v) for v in data_blocks.values())
        else:
            n_expected = (max(data_blocks) + 1) if data_blocks else 0
            res.payload_bytes = sum(len(v) for v in data_blocks.values())
        buf = bytearray()
        for i in range(n_expected):
            buf.extend(data_blocks.get(i, b""))
        res.payload = bytes(buf[:res.payload_bytes]) if res.payload_bytes else bytes(buf)


__all__ = ["BatchedBlockCodec3"]
