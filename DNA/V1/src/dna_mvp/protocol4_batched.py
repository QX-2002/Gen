"""批量 P4 codec：每一步用一次 GPU 前向编码多个 payload。

单序列 BlockCodec4 仍是可移植的参考实现。这里每个 payload 的每个块都被
展平成一个同步的算术批次，因此 DNA LM 以较大的 batch size 运行。数据区
以及（可选的）模型编码校验区各自用一个 BatchedStreamCodec 编码，编码与
解码顺序相同。

使用可移植的 total frequency 256。编码和解码必须使用相同的批次构造以及
相同的逐行约束。
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from .protocol2 import BatchedStreamCodec
from .protocol3 import ERR_ECC, ERR_RANGE, PAD_BASE, BlockDecodeError
from .protocol4 import (
    P4_GLOBAL, P4_GLOBAL_SIZE, P4_MAGIC, P4_PROB_FLOOR, P3_PREAMBLE_ID,
    BlockCodec4, Codec4Error, P4DecodeResult, P4Params, bases_to_bytes,
    bytes_to_bases,
)
from .ecc import rs_short_decode, rs_short_encode


class BatchedBlockCodec4:
    def __init__(self, model, params: P4Params, calibration=None, constraint=None,
                 constraints: Optional[Sequence] = None, device: Optional[str] = None,
                 context_window: Optional[int] = None, prob_floor: float = P4_PROB_FLOOR):
        self.params = params
        self.framer = BlockCodec4(None, params, constraint, prob_floor=prob_floor)
        common = dict(total=params.total, device=device, context_window=context_window,
                      prob_floor=prob_floor, tail_fix=True)
        self.stream = BatchedStreamCodec(
            model, calibration=calibration, constraint=constraint,
            constraints=constraints, source_bytes=params.source_bytes, **common)
        self.parity_stream = None
        if params.ecc_outer and params.parity_modeled:
            self.parity_stream = BatchedStreamCodec(
                model, calibration=calibration, constraint=constraint,
                source_bytes=params.ecc_outer, **common)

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
        data_blocks: List[str] = []
        for s in inner:
            if len(s) > L:
                raise Codec4Error("block does not fit in dna_block_len")
            data_blocks.append(s + PAD_BASE * (L - len(s)))
        if self.params.ecc_outer:
            parity_bytes: List[bytes] = []
            for d in data_blocks:
                db = bases_to_bytes(d)
                parity_bytes.append(rs_short_encode(db, self.params.ecc_outer)[len(db):])
            if self.params.parity_modeled:
                coded = self.parity_stream.encode(parity_bytes)
                Pd = self.params.parity_dna_len
                parity_dna: List[str] = []
                for s in coded:
                    if len(s) > Pd:
                        raise Codec4Error("parity does not fit in parity_dna_len")
                    parity_dna.append(s + PAD_BASE * (Pd - len(s)))
            else:
                parity_dna = [bytes_to_bases(pb) for pb in parity_bytes]
            blocks = [d + p for d, p in zip(data_blocks, parity_dna)]
        else:
            blocks = data_blocks
        out: List[str] = []
        k = 0
        for n in counts:
            out.append("".join(blocks[k:k + n]))
            k += n
        return out

    def decode_payloads(self, dnas: Sequence[str]) -> List[P4DecodeResult]:
        B = self.params.block_dna_len
        chunks: List[str] = []
        layout: List = []
        for dna in dnas:
            n = len(dna) // B
            layout.append((n, len(dna) % B))
            for i in range(n):
                chunks.append(dna[i * B:(i + 1) * B])
        data_parts = [ch[:self.params.dna_block_len] for ch in chunks]
        parity_parts = [ch[self.params.dna_block_len:] for ch in chunks]
        parity_ok = [True] * len(chunks)
        sources: List[Optional[bytes]] = [None] * len(chunks)
        decoded_regions: List[Optional[str]] = [None] * len(chunks)
        if self.params.ecc_outer:
            if self.params.parity_modeled:
                pbytes = self.parity_stream.decode_padded(parity_parts)
            else:
                pbytes = []
                for p in parity_parts:
                    try:
                        out = bases_to_bytes(p)
                        pbytes.append(out if len(out) == self.params.ecc_outer else None)
                    except BlockDecodeError:
                        pbytes.append(None)
            for i, (d, p) in enumerate(zip(data_parts, pbytes)):
                if p is None:
                    parity_ok[i] = False
                    decoded_regions[i] = d
                    continue
                try:
                    ok, msg = rs_short_decode(bases_to_bytes(d) + p, self.params.ecc_outer)
                except BlockDecodeError:
                    ok = False
                if ok:
                    decoded_regions[i] = bytes_to_bases(msg)
                else:
                    decoded_regions[i] = d
        else:
            for i in range(len(chunks)):
                decoded_regions[i] = data_parts[i]
        idx = [i for i, r in enumerate(decoded_regions) if r is not None]
        dec = self.stream.decode_padded([decoded_regions[i] for i in idx]) if idx else []
        for j, i in enumerate(idx):
            sources[i] = dec[j]

        out: List[P4DecodeResult] = []
        k = 0
        for n, rem in layout:
            res = P4DecodeResult(n_blocks=n, truncated=bool(rem))
            data = {}
            preamble = None
            for i in range(k, k + n):
                src = sources[i]
                if src is None:
                    res.block_status.append(ERR_RANGE if parity_ok[i] else ERR_ECC)
                    res.block_ids.append(-1)
                    continue
                try:
                    bid, pay, _salt = self.framer.parse_block_body(src)
                except BlockDecodeError as exc:
                    res.block_status.append(exc.kind if parity_ok[i] else ERR_ECC)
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

    def _finalize(self, res: P4DecodeResult, data_blocks, preamble_payload) -> None:
        n_expected = 0
        if preamble_payload is not None and len(preamble_payload) >= P4_GLOBAL_SIZE:
            try:
                (magic, version, codec_id, _flags, count, total, nonce, P, L, ei,
                 eo, sb, pm, pl) = P4_GLOBAL.unpack(preamble_payload[:P4_GLOBAL_SIZE])
                if magic != P4_MAGIC:
                    raise BlockDecodeError("version", "bad magic")
                if version != self.params.version:
                    raise BlockDecodeError("version", "version")
                if not self.framer._match_params(P, L, ei, eo, sb, pm, pl):
                    raise BlockDecodeError("params", "preamble params mismatch")
                res.preamble_ok = True
                res.params_ok = True
                res.nonce = int(nonce)
                res.flags = int(_flags)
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


__all__ = ["BatchedBlockCodec4"]
