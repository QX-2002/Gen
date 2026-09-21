import pytest
from dna_mvp import *
from dna_mvp.probability import quantize_probs, FrequencyTable, ProbabilityError
from dna_mvp.codec import CodecError, RangeCodec


def test_quantization_deterministic_and_exact():
    a=quantize_probs([1,1,1,1]); b=quantize_probs([1,1,1,1])
    assert a.frequencies == (16384,)*4 and a == b
    assert sum(a.frequencies)==1<<16
    assert quantize_frequencies([0,1,0,0]) == [0,1<<16,0,0]


def test_frequency_table_zero_bins():
    t=FrequencyTable((0,65536,0,0))
    with pytest.raises(ProbabilityError): t.index("A")
    assert t.symbol_at(42)=="C"


def test_fixed_2bit_roundtrip():
    payload=bytes(range(256)); assert fixed_2bit_decode(fixed_2bit_encode(payload))==payload
    with pytest.raises(ValueError): fixed_2bit_decode("A")


def test_range_roundtrip_empty_leading_zero_and_mutation_reject():
    c=RangeCodec()
    for payload in (b"", b"\0", b"\0abc", bytes(range(32))):
        dna=c.encode(payload); assert c.decode(dna)==payload
    with pytest.raises(CodecError): c.decode(c.encode(b"hello")[:-1])
    with pytest.raises(CodecError): c.decode(c.encode(b"hello")+"A")


def test_markov_and_constraints_are_symmetric():
    model=MarkovModel("ACGT"*100, order=2)
    cfg=ConstraintConfig(max_homopolymer=2, banned_motifs=("AAA",))
    c=RangeCodec(model,cfg)
    payload=b"deterministic"
    dna=c.encode(payload); assert c.decode(dna)==payload
    assert "AAA" not in dna and "GGG" not in dna and "CCC" not in dna and "TTT" not in dna


def test_constraint_dead_end():
    cfg=ConstraintConfig(max_homopolymer=1,banned_motifs=("A","C","G","T"))
    with pytest.raises(DeadEndError): allowed_base_renormalization({b:.25 for b in "ACGT"},"",cfg)


def test_frame_crc_and_roundtrip():
    raw=build_frame(b"payload", image_id=7, width=32, height=32)
    f=parse_frame(raw); assert f.payload==b"payload" and f.image_id==7
    with pytest.raises(FrameError): parse_frame(raw[:-1])
    c=RangeCodec(); dna=c.encode(b"payload", frame=True, image_id=7, width=32, height=32)
    assert c.decode(dna, frame=True).payload == b"payload"
