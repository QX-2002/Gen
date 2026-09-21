"""dna_lm.model 的单元测试（CPU，以及在可用时的 torch.cuda/DCU API）。"""

from __future__ import annotations

import math
import os

import pytest
import torch
import torch.nn.functional as F

from dna_lm import CausalDNAModel, DNAConfig

# 本机将 torch 默认设为 128 个 CPU 线程，这在测试所用的微型模型上会造成
# 剧烈抖动（比 8 线程慢约 60 倍）。因此限制线程数。
torch.set_num_threads(min(8, (os.cpu_count() or 1)))

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda:0")


def tiny_config(**overrides) -> DNAConfig:
    base = dict(
        vocab_size=9,
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        intermediate_size=128,
        context_length=32,
        dropout=0.0,
    )
    base.update(overrides)
    return DNAConfig(**base)


def random_ids(shape, vocab=9, device="cpu"):
    return torch.randint(0, vocab, shape, dtype=torch.long, device=device)


# ---------------------------------------------------------------------------
# Config 序列化
# ---------------------------------------------------------------------------


def test_config_json_roundtrip(tmp_path):
    cfg = tiny_config()
    text = cfg.to_json()
    cfg2 = DNAConfig.from_json(text)
    assert cfg2 == cfg
    p = tmp_path / "config.json"
    cfg.save(p)
    cfg3 = DNAConfig.load(p)
    assert cfg3 == cfg


def test_config_ignores_unknown_keys():
    cfg = DNAConfig.from_dict({"vocab_size": 5, "learning_rate": 3e-4, "unknown": 1})
    assert cfg.vocab_size == 5
    assert cfg.num_layers == 6  # 保留默认值


def test_config_rejects_invalid():
    with pytest.raises(ValueError):
        tiny_config(hidden_size=63, num_attention_heads=4)  # 不可整除
    with pytest.raises(ValueError):
        tiny_config(hidden_size=60, num_attention_heads=4)  # head_dim 为奇数
    with pytest.raises(ValueError):
        tiny_config(position_encoding="learned")
    with pytest.raises(ValueError):
        tiny_config(context_length=0)
    with pytest.raises(ValueError):
        tiny_config(attention_backend="flash")  # 仅支持 auto|eager|sdpa


# ---------------------------------------------------------------------------
# Attention 后端（eager 手工 attention vs SDPA）—— 因果一致性
# ---------------------------------------------------------------------------

BACKENDS = ["auto", "eager", "sdpa"]


def test_attention_backend_config_roundtrip():
    for backend in BACKENDS:
        cfg = tiny_config(attention_backend=backend)
        assert DNAConfig.from_json(cfg.to_json()).attention_backend == backend
        assert cfg.attention_backend == backend
    # 不含该 key 的旧 checkpoint 保留安全默认值
    cfg = tiny_config()
    cfg2 = DNAConfig.from_dict({"model_type": "causal_transformer"})
    assert cfg2.attention_backend == "auto"
    assert cfg.attention_backend == "auto"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_attention_backend_causal_no_future_leak(device, backend):
    """两种 attention 实现都必须满足因果 mask。"""
    cfg = tiny_config(attention_backend=backend)
    model = CausalDNAModel(cfg).to(device).eval()
    seq = random_ids((1, 24), vocab=cfg.vocab_size, device=device)
    with torch.no_grad():
        logits_a = model(seq).logits
        for pos in (5, 15):
            seq_b = seq.clone()
            seq_b[0, pos] = (seq_b[0, pos] + 1) % cfg.vocab_size
            logits_b = model(seq_b).logits
            torch.testing.assert_close(
                logits_a[0, :pos], logits_b[0, :pos], rtol=0, atol=0
            )
            assert not torch.equal(logits_a[0, pos], logits_b[0, pos])


@pytest.mark.parametrize("device", DEVICES)
def test_attention_backend_logits_and_grads_consistent(device):
    """eager 与 sdpa 必须产生（几乎）相同的 logits 和梯度。"""
    torch.manual_seed(0)
    cfg = tiny_config(dropout=0.0, attention_backend="eager")
    eager = CausalDNAModel(cfg).to(device)
    sdpa = CausalDNAModel(cfg).to(device)
    sdpa.load_state_dict(eager.state_dict())
    ids = random_ids((3, 20), vocab=cfg.vocab_size, device=device)
    labels = random_ids((3, 20), vocab=cfg.vocab_size, device=device)
    # 前向：fp32 -> 严格容差（两条路径执行相同的 fp32 运算）
    out_e = eager(ids, labels=labels)
    out_s = sdpa(ids, labels=labels)
    torch.testing.assert_close(
        out_e.logits, out_s.logits, rtol=1e-4, atol=1e-5
    )
    torch.testing.assert_close(out_e.loss, out_s.loss, rtol=1e-4, atol=1e-6)
    # 反向：每个可训练参数的梯度必须一致
    out_e.loss.backward()
    out_s.loss.backward()
    for (n1, p1), (n2, p2) in zip(
        eager.named_parameters(), sdpa.named_parameters()
    ):
        assert n1 == n2
        if p1.grad is None or p2.grad is None:
            assert p1.grad is None and p2.grad is None
            continue
        torch.testing.assert_close(
            p1.grad, p2.grad, rtol=1e-3, atol=1e-5,
            msg=f"grad mismatch on {n1}",
        )


@pytest.mark.parametrize("device", DEVICES)
def test_attention_backend_auto_resolves_safely(device):
    """'auto' 必须在每个设备上产生可用的模型（eager 或 sdpa），
    且 sdpa 必须与显式 additive-mask 的 SDPA 调用完全一致。"""
    cfg = tiny_config(attention_backend="auto")
    model = CausalDNAModel(cfg).to(device).eval()
    ids = random_ids((2, 16), vocab=cfg.vocab_size, device=device)
    with torch.no_grad():
        logits = model(ids).logits
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert torch.isfinite(logits).all()
    # 内核级原始检查：is_causal == additive 上三角 mask
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    q = torch.randn(2, 4, 16, head_dim, device=device)
    k = torch.randn(2, 4, 16, head_dim, device=device)
    v = torch.randn(2, 4, 16, head_dim, device=device)
    mask = torch.triu(
        torch.full((16, 16), float("-inf"), device=device), diagonal=1
    )
    o1 = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    o2 = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    torch.testing.assert_close(o1, o2, rtol=0, atol=0)


def test_attention_backend_consistent_under_bf16_autocast():
    """真实训练场景（autocast bf16）下 eager == sdpa 的 logits/梯度，
    误差仅限 bf16 舍入。仅限 DCU：CPU 上这些 matmul 没有
    fp32->bf16 的 autocast 路径。"""
    if not torch.cuda.is_available():
        pytest.skip("bf16 autocast check requires the DCU/CUDA device")
    device = torch.device("cuda:0")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("bf16 not supported on this device")
    torch.manual_seed(0)
    cfg = tiny_config(dropout=0.0, attention_backend="eager")
    eager = CausalDNAModel(cfg).to(device)
    sdpa = CausalDNAModel(cfg).to(device)
    sdpa.load_state_dict(eager.state_dict())
    ids = random_ids((3, 20), vocab=cfg.vocab_size, device=device)
    labels = random_ids((3, 20), vocab=cfg.vocab_size, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_e = eager(ids, labels=labels)
        out_s = sdpa(ids, labels=labels)
    # bf16 kernel（flash 与 rocBLAS）的舍入不同：相对误差约 1e-2
    torch.testing.assert_close(out_e.logits, out_s.logits, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out_e.loss, out_s.loss, rtol=2e-2, atol=1e-2)
    out_e.loss.backward()
    out_s.loss.backward()
    for (n1, p1), (n2, p2) in zip(
        eager.named_parameters(), sdpa.named_parameters()
    ):
        assert n1 == n2
        if p1.grad is None or p2.grad is None:
            assert p1.grad is None and p2.grad is None
            continue
        torch.testing.assert_close(
            p1.grad, p2.grad, rtol=5e-2, atol=5e-2, msg=f"grad mismatch on {n1}"
        )



# ---------------------------------------------------------------------------
# 前向 / 权重绑定 / RoPE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_forward_shape_and_tying(device):
    cfg = tiny_config()
    model = CausalDNAModel(cfg).to(device)
    ids = random_ids((2, 16), vocab=cfg.vocab_size, device=device)
    out = model(ids)
    assert out.logits.shape == (2, 16, cfg.vocab_size)
    assert out.loss is None
    if cfg.tie_input_output_embeddings:
        assert model.lm_head.weight is model.token_embedding.weight
    # 非绑定路径
    cfg2 = tiny_config(tie_input_output_embeddings=False)
    model2 = CausalDNAModel(cfg2)
    assert model2.lm_head.weight is not model2.token_embedding.weight


@pytest.mark.parametrize("device", DEVICES)
def test_rope_distinguishes_positions(device):
    """RoPE 必须让不同位置上的相同 token 可区分。"""
    cfg = tiny_config()
    model = CausalDNAModel(cfg).to(device).eval()
    ids = torch.full((1, 8), 4, dtype=torch.long, device=device)  # 全部为 'A'
    with torch.no_grad():
        logits = model(ids).logits[0]  # (8, V)
    rows = logits.tolist()
    assert any(
        rows[i] != rows[j] for i in range(8) for j in range(i + 1, 8)
    ), "RoPE should make positional logits differ"


@pytest.mark.parametrize("device", DEVICES)
def test_causal_no_future_leak(device):
    """改变未来 token 不得改变更早位置的 logits。"""
    cfg = tiny_config()
    model = CausalDNAModel(cfg).to(device).eval()
    seq = random_ids((1, 24), vocab=cfg.vocab_size, device=device)
    with torch.no_grad():
        logits_a = model(seq).logits
        for pos in (5, 15):
            seq_b = seq.clone()
            seq_b[0, pos] = (seq_b[0, pos] + 1) % cfg.vocab_size
            logits_b = model(seq_b).logits
            # 位置 < pos 的 logits 必须完全相同
            torch.testing.assert_close(
                logits_a[0, :pos], logits_b[0, :pos], rtol=0, atol=0
            )
            # 改变位置本身的 logits 必须不同（大概率如此，因为该 token
            # 的 embedding 变了）
            assert not torch.equal(logits_a[0, pos], logits_b[0, pos])


@pytest.mark.parametrize("device", DEVICES)
def test_context_length_violation(device):
    model = CausalDNAModel(tiny_config(context_length=8)).to(device)
    with pytest.raises(ValueError, match="context_length"):
        model(random_ids((1, 9), device=device))


# ---------------------------------------------------------------------------
# Loss / 忽略 PAD
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_pad_ignore_loss(device):
    cfg = tiny_config()
    model = CausalDNAModel(cfg).to(device).eval()
    pad = cfg.pad_token_id
    B, L = 3, 16
    ids = random_ids((B, L), vocab=cfg.vocab_size, device=device)
    labels = random_ids((B, L), vocab=cfg.vocab_size, device=device)
    # 在某些目标位置插入 PAD
    labels[0, 5] = pad
    labels[0, 10] = pad
    labels[2, 2] = pad
    with torch.no_grad():
        out = model(ids, labels=labels)
        loss = out.loss
        logits = out.logits
    lgt = logits.reshape(-1, cfg.vocab_size)
    tgt = labels.reshape(-1)
    # (a) 与 compute_loss 完全相同的代码路径 -> 位级接近
    ref_same_path = F.cross_entropy(lgt, tgt, ignore_index=pad)
    torch.testing.assert_close(loss, ref_same_path, rtol=1e-6, atol=1e-7)
    # (b) 语义：仅对非 PAD 目标取均值（kernel 路径可能相差约 1e-3，
    # 因此使用宽松容差）
    valid = tgt != pad
    ref_manual = F.cross_entropy(lgt[valid], tgt[valid])
    torch.testing.assert_close(loss, ref_manual, rtol=1e-3, atol=1e-3)
    # (c) PAD 目标不得有任何贡献：将其替换为任意合法 token 都必须
    # 改变 loss
    labels_alt = labels.clone()
    labels_alt[0, 10] = (labels_alt[0, 10] + 1) % cfg.vocab_size  # 原为 pad
    with torch.no_grad():
        loss_alt = model(ids, labels=labels_alt).loss
    assert float(loss_alt) != float(loss)
    # 全 PAD 标签 -> loss 0
    all_pad = torch.full((B, L), pad, dtype=torch.long, device=device)
    out2 = model(ids, labels=all_pad)
    assert float(out2.loss) == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_loss_aligned_with_right_shifted_targets(device):
    """Dataset 约定：input=x[0:L]，target=x[1:L+1]；loss 是对齐的
    next-token CE，即 CE(logits[t], target[t]) —— 正是 trainer 的
    compute_loss 所计算的内容。内部不再施加（双重）shift。"""
    cfg = tiny_config()
    model = CausalDNAModel(cfg).to(device).eval()
    # 长度为 L+1 的真实序列，拆分为 input / 右移目标
    seq = random_ids((2, cfg.context_length + 1), vocab=cfg.vocab_size, device=device)
    input_ids = seq[:, :-1]   # x[0:L]
    target = seq[:, 1:]       # x[1:L+1]（右移）
    with torch.no_grad():
        out = model(input_ids, labels=target)
        logits = out.logits
    assert logits.shape[:2] == target.shape
    # (a) 与 trainer 的对齐 CE 完全相同（同一代码路径）
    ref = F.cross_entropy(
        logits.reshape(-1, cfg.vocab_size),
        target.reshape(-1),
        ignore_index=cfg.pad_token_id,
    )
    torch.testing.assert_close(out.loss, ref, rtol=1e-6, atol=1e-7)
    # (b) 这确实是预测下一个碱基；再施加一次（双重）shift 会得到
    # 不同的数值
    ref_double_shift = F.cross_entropy(
        logits[:, :-1].reshape(-1, cfg.vocab_size),
        target[:, 1:].reshape(-1),  # x[t+2] —— 双重 shift
        ignore_index=cfg.pad_token_id,
    )
    assert float(out.loss) != float(ref_double_shift)


@pytest.mark.parametrize("device", DEVICES)
def test_optimizer_step(device):
    """一次 optimizer step：loss 有限且参数发生变化。"""
    torch.manual_seed(0)
    cfg = tiny_config()
    model = CausalDNAModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    ids = random_ids((4, 16), vocab=cfg.vocab_size, device=device)
    labels = random_ids((4, 16), vocab=cfg.vocab_size, device=device)
    before = [p.detach().clone() for p in model.parameters()]
    out = model(ids, labels=labels)
    loss = out.loss
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    opt.zero_grad()
    after = [p.detach() for p in model.parameters()]
    assert any(not torch.equal(a, b) for a, b in zip(before, after))


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_checkpoint_save_load(device, tmp_path):
    cfg = tiny_config()
    model = CausalDNAModel(cfg).to(device)
    model.save_pretrained(tmp_path)
    assert (tmp_path / "config.json").exists()
    assert (tmp_path / "pytorch_model.bin").exists()
    loaded = CausalDNAModel.from_pretrained(tmp_path, map_location=device)
    ids = random_ids((2, 12), vocab=cfg.vocab_size, device=device)
    with torch.no_grad():
        l1 = model(ids).logits
        l2 = loaded(ids).logits
    torch.testing.assert_close(l1, l2, rtol=0, atol=0)
    # map_location 将模型移动到请求的设备
    if torch.cuda.is_available():
        loaded_cuda = CausalDNAModel.from_pretrained(tmp_path, map_location="cuda:0")
        assert next(loaded_cuda.parameters()).device.type == "cuda"


def test_num_parameters_counts_tied_once():
    cfg = tiny_config()
    model = CausalDNAModel(cfg)
    n = model.num_parameters()
    emb = model.token_embedding.weight.numel()
    head = model.lm_head.weight.numel()
    assert emb == head  # 绑定
    # parameters() 已对绑定权重去重；num_parameters 与之一致
    assert n == sum(p.numel() for p in model.parameters())
    # 计入重复项后，原始计数多一个 embedding 的大小
    raw = sum(p.numel() for _, p in model.named_parameters(remove_duplicate=False))
    assert raw == n + emb


# ---------------------------------------------------------------------------
# 参考实现 vs. 手工计算的概率（对数学本身的冒烟测试）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_logits_are_valid_probabilities(device):
    model = CausalDNAModel(tiny_config()).to(device).eval()
    ids = random_ids((2, 10), vocab=model.config.vocab_size, device=device)
    with torch.no_grad():
        logits = model(ids).logits
    probs = F.softmax(logits, dim=-1)
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones_like(probs.sum(-1)), atol=1e-5, rtol=1e-5)
    assert torch.isfinite(logits).all()
