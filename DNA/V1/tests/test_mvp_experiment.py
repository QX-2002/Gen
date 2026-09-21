import pytest
import torch

from dna_mvp.baselines import fixed_2bit_decode, fixed_2bit_encode
from dna_mvp.codec import CodecError
from dna_mvp.constraints import ConstraintConfig, DeadEndError
from dna_mvp.dna_lm import DNA_LM, DNA_LMConfig
from dna_mvp.experiment import (ProbabilityModelFactory, body_ideal_bits, build_frame_bytes,
                                decode_payload, encode_payload, parse_frame_indices)
from dna_mvp.frame import CRCError, unpack_frame
from dna_mvp.range_coder import RangeEncoder, RangeDecoder
from dna_mvp.probability import quantize_probs


@pytest.fixture(scope="module")
def tiny_factory(tmp_path_factory):
    torch.manual_seed(0)
    cfg = DNA_LMConfig(num_layers=1, hidden_size=16, num_attention_heads=2,
                       intermediate_size=32, context_length=128, dropout=0.0)
    model = DNA_LM(cfg)
    path = tmp_path_factory.mktemp("lm") / "tiny.pt"
    model.save_checkpoint(path)
    return ProbabilityModelFactory("dna_lm_range", lm_checkpoint=str(path), device="cpu")


def test_fixed_2bit_roundtrip_and_rate():
    payload = bytes(range(64))
    dna = fixed_2bit_encode(payload)
    assert fixed_2bit_decode(dna) == payload
    assert len(dna) == 4 * len(payload)


def test_toy_range_coder_roundtrip():
    tables = [quantize_probs([1, 1, 1, 1])] * 20
    symbols = ["A", "C", "G", "T"] * 5
    encoded = RangeEncoder().encode(symbols, tables)
    assert RangeDecoder(encoded).decode(len(symbols), tables) == symbols


def test_lm_range_roundtrip_is_model_symmetric(tiny_factory):
    payload = b"mvp-payload"
    dna = encode_payload(payload, "dna_lm_range", tiny_factory)
    assert decode_payload(dna, "dna_lm_range", tiny_factory) == payload
    # 由同一冻结 checkpoint 新建的 decoder 必须得到一致结果。
    assert decode_payload(dna, "dna_lm_range", tiny_factory) == payload


def test_mutation_changes_dna_and_decodes_to_its_own_payload(tiny_factory):
    first = encode_payload(b"aaaa", "dna_lm_range", tiny_factory)
    second = encode_payload(b"bbbb", "dna_lm_range", tiny_factory)
    assert first != second
    assert decode_payload(second, "dna_lm_range", tiny_factory) == b"bbbb"


def test_truncation_and_illegal_dna_fail(tiny_factory):
    dna = encode_payload(b"hello", "dna_lm_range", tiny_factory)
    with pytest.raises(CodecError):
        decode_payload(dna[:-1], "dna_lm_range", tiny_factory)
    with pytest.raises(CodecError):
        decode_payload(dna + "A", "dna_lm_range", tiny_factory)
    with pytest.raises(CodecError):
        decode_payload(dna[:10] + "N" + dna[11:], "dna_lm_range", tiny_factory)


def test_constraint_encoder_decoder_consistency(tiny_factory):
    constraints = ConstraintConfig(max_homopolymer=2)
    payload = b"constrained"
    dna = encode_payload(payload, "dna_lm_range", tiny_factory, constraints)
    assert decode_payload(dna, "dna_lm_range", tiny_factory, constraints) == payload
    for i in range(len(dna) - 2):
        assert not (dna[i] == dna[i + 1] == dna[i + 2])


def test_constraint_dead_end_is_explicit():
    from dna_mvp.baselines import UniformModel
    from dna_mvp.codec import DNAEncoder
    encoder = DNAEncoder(UniformModel(), ConstraintConfig(banned_motifs=("A", "C", "G", "T")))
    with pytest.raises(DeadEndError):
        encoder.encode(b"x")


def test_frame_crc_and_ecc_roundtrip():
    indices = torch.arange(64, dtype=torch.long).reshape(8, 8)
    raw = build_frame_bytes(indices, image_id=5)
    frame, parsed = parse_frame_indices(raw)
    assert frame.image_id == 5 and torch.equal(parsed, indices)
    corrupted = bytearray(raw)
    corrupted[-1] ^= 0xFF
    with pytest.raises((CRCError, ValueError)):
        parse_frame_indices(bytes(corrupted))
    protected = build_frame_bytes(indices, image_id=5, ecc_parity=8)
    damaged = bytearray(protected)
    damaged[30] ^= 0x33
    frame2, parsed2 = parse_frame_indices(bytes(damaged), ecc_parity=8)
    assert torch.equal(parsed2, indices)


def test_body_ideal_bits(tiny_factory):
    dna = encode_payload(bytes(range(8)), "dna_lm_range", tiny_factory)
    stats = body_ideal_bits(tiny_factory.create(), dna, None)
    assert stats["bases"] > 0 and stats["bits_per_nt"] > 0


def test_unsupported_frame_version_fails():
    from dna_mvp.frame import FrameError, HEADER_SIZE, MAGIC
    raw = bytearray(build_frame_bytes(torch.zeros(8, 8, dtype=torch.long)))
    raw[4] = 99  # version 字节
    with pytest.raises(FrameError):
        parse_frame_indices(bytes(raw))


def test_integer_frequencies_are_bit_exact_across_processes():
    import hashlib
    import subprocess
    import sys

    from dna_mvp.quantization import quantize_frequencies
    from dna_mvp.range_coder import RangeEncoder

    symbols = ["A", "C", "G", "T"] * 8
    tables = [quantize_probs([0.1, 0.2, 0.3, 0.4])] * len(symbols)
    local = hashlib.sha256(RangeEncoder().encode(symbols, tables)).hexdigest()
    code = (
        "import sys, hashlib; sys.path.insert(0, '.');"
        "from dna_mvp.quantization import quantize_frequencies;"
        "from dna_mvp.probability import quantize_probs;"
        "from dna_mvp.range_coder import RangeEncoder;"
        "s=['A','C','G','T']*8;"
        "t=[quantize_probs([0.1,0.2,0.3,0.4])]*len(s);"
        "print(hashlib.sha256(RangeEncoder().encode(s,t)).hexdigest())"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == local
