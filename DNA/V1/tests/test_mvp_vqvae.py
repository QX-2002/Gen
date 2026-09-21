import numpy as np
import pytest
import torch
from dna_mvp.cifar import rgb_to_gray, load_image_gray, verify_dataset
from dna_mvp.vqvae import VQVAE
from dna_mvp.image_payload import pack_payload, unpack_payload
from dna_mvp.codec import RangeCodec


def test_cifar_and_integer_gray():
    assert verify_dataset()['test'] == 10000
    rgb=np.array([[[255,0,0],[0,255,0],[0,0,255]]],dtype=np.uint8)
    assert rgb_to_gray(rgb,height=1,width=3).tolist()==[[76,150,29]]


def test_vqvae_shape_stats_checkpoint(tmp_path):
    torch.manual_seed(1); model=VQVAE().eval(); x=torch.rand(2,1,32,32)
    with torch.no_grad(): idx=model.encode(x); recon=model.decode(idx)
    assert idx.shape==(2,8,8) and recon.shape==(2,1,32,32)
    stats=model.codebook_stats(idx); assert stats['used_codes']+stats['dead_codes']==256
    path=tmp_path/'vq.pt'; model.save_checkpoint(path); loaded=VQVAE.load_checkpoint(path).eval()
    with torch.no_grad(): assert torch.equal(idx,loaded.encode(x))


def test_latent_frame_range_roundtrip_and_crc():
    idx=torch.arange(64,dtype=torch.long).reshape(8,8); raw=pack_payload(idx,image_id=7)
    codec=RangeCodec(); dna=codec.encode(raw); recovered=codec.decode(dna); parsed=unpack_payload(recovered)
    assert torch.equal(parsed.indices,idx) and parsed.image_id==7
    bad=bytearray(raw); bad[-1]^=1
    with pytest.raises(ValueError,match='CRC'): unpack_payload(bad)


def test_one_real_cifar_latent_exact():
    model=VQVAE().eval(); gray=load_image_gray('test',0)
    x=torch.from_numpy(gray.astype('float32')/255).unsqueeze(0).unsqueeze(0)
    with torch.no_grad(): idx=model.encode(x)[0]
    raw=pack_payload(idx,image_id=0); recovered=RangeCodec().decode(RangeCodec().encode(raw))
    assert torch.equal(unpack_payload(recovered).indices,idx)
