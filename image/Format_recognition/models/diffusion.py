"""
扩散模型图像重建 — 条件 DDPM/DDIM。

核心组件:
  - NoiseScheduler: 前向加噪 / 反向去噪调度
  - TimeEmbedding: 时间步的正弦位置编码
  - UNetDenoiser: 以字节编码为条件的 UNet 噪声预测器

训练: 标准 DDPM — 采样 t，加噪声 ε，预测 ε，MSE loss
采样: 支持 DDPM (T 步) 和 DDIM (子步快速采样)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from models.encoder import ByteStreamEncoder


class NoiseScheduler:
    """
    DDPM/DDIM 噪声调度器。

    预计算所有 alpha/beta 数组，
    支持 add_noise() 和 step() 单步去噪。
    """

    def __init__(
        self,
        T: int = Config.DIFF_T,
        beta_start: float = Config.DIFF_BETA_START,
        beta_end: float = Config.DIFF_BETA_END,
        device: str = Config.DEVICE,
    ):
        self.T = T
        self.device = device

        # 线性 beta 调度
        betas = torch.linspace(beta_start, beta_end, T, device=device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor):
        """
        前向加噪: x_t = sqrt(ᾱ_t) * x0 + sqrt(1-ᾱ_t) * ε
        """
        sqrt_ac = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_ac = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        return sqrt_ac * x0 + sqrt_one_minus_ac * noise

    def step_ddpm(self, model_output, t: torch.Tensor, x_t: torch.Tensor):
        """
        DDPM 单步去噪:
          x_{t-1} = 1/√α_t * (x_t - (1-α_t)/√(1-ᾱ_t) * ε_θ) + σ_t * z
        """
        t0 = t[0].item()
        beta_t = self.betas[t0]
        alpha_t = self.alphas[t0]
        alpha_cumprod_t = self.alphas_cumprod[t0]
        alpha_cumprod_prev = self.alphas_cumprod[t0 - 1] if t0 > 0 else torch.tensor(1.0)

        # 预测 x0
        pred_x0 = (x_t - self.sqrt_one_minus_alphas_cumprod[t0] * model_output) \
                  / self.sqrt_alphas_cumprod[t0]

        # DDPM 去噪
        posterior_var = beta_t * (1.0 - alpha_cumprod_prev) / (1.0 - alpha_cumprod_t)
        noise = torch.randn_like(x_t) if t0 > 1 else torch.zeros_like(x_t)
        coeff = beta_t / self.sqrt_one_minus_alphas_cumprod[t0]
        x_prev = (1.0 / math.sqrt(alpha_t)) * (x_t - coeff * model_output) \
                 + math.sqrt(posterior_var) * noise

        return x_prev, pred_x0

    def step_ddim(self, model_output, t: torch.Tensor, x_t: torch.Tensor,
                  prev_t: int, eta: float = 0.0):
        """
        DDIM 单步去噪（确定性采样，eta=0）。
        prev_t: 上一步的时间索引
        """
        t0 = t[0].item()
        ac = self.alphas_cumprod
        at = ac[t0]
        at_prev = ac[prev_t] if prev_t >= 0 else torch.tensor(1.0)

        # 预测 x0
        pred_x0 = (x_t - torch.sqrt(1.0 - at) * model_output) / torch.sqrt(at)

        # 方向项
        pred_dir = torch.sqrt(1.0 - at_prev - eta**2 * (1.0 - at_prev) / (1.0 - at) * (1.0 - at / at_prev)) \
                   * model_output if eta > 0 else torch.sqrt(1.0 - at_prev) * model_output

        # 随机噪声（DDIM 通常设为 0）
        noise = eta * torch.randn_like(x_t) * \
                torch.sqrt((1.0 - at_prev) / (1.0 - at) * (1.0 - at / at_prev))

        x_prev = torch.sqrt(at_prev) * pred_x0 + pred_dir + noise
        return x_prev, pred_x0

    def sample_timesteps(self, batch_size: int):
        """为训练采样随机时间步 t ~ Uniform(0, T-1)。"""
        return torch.randint(0, self.T, (batch_size,), device=self.device)

    def get_ddim_timesteps(self, num_steps: int):
        """获取 DDIM 采样的时间步子序列。"""
        step_ratio = self.T // num_steps
        return list(range(0, self.T, step_ratio))[::-1]


class TimeEmbedding(nn.Module):
    """
    时间步的正弦位置编码。

    将标量 t 映射到 embedding_dim 维向量。
    """

    def __init__(self, dim: int = 256):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor):
        """
        参数:
            t: (B,) 时间步整数

        返回:
            (B, dim) 时间嵌入
        """
        half_dim = self.dim // 2
        emb = math.log(10000.0) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t.float().unsqueeze(-1) * emb.unsqueeze(0)  # (B, half_dim)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)  # (B, dim)
        return self.mlp(emb)


class ResBlock(nn.Module):
    """
    UNet 残差块，支持 FiLM 条件注入。

    条件向量通过仿射变换调制特征图:
      h = gamma(cond) * h + beta(cond)
    """

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int = 256):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

        # FiLM: 从条件向量生成 gamma 和 beta
        self.film = nn.Linear(cond_dim, out_ch * 2)

        # 跳跃连接
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, cond):
        """
        参数:
            x: (B, in_ch, H, W)
            cond: (B, cond_dim) 条件向量（时间 + 字节编码）

        返回:
            (B, out_ch, H, W)
        """
        h = self.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))

        # FiLM 调制
        film_params = self.film(cond).unsqueeze(-1).unsqueeze(-1)  # (B, 2*out_ch, 1, 1)
        gamma, beta = film_params.chunk(2, dim=1)
        h = gamma * h + beta

        h = self.relu(h)
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """简单的自注意力层。"""

    def __init__(self, in_ch: int):
        super().__init__()
        self.qkv = nn.Conv2d(in_ch, in_ch * 3, 1)
        self.proj = nn.Conv2d(in_ch, in_ch, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(x).reshape(B, 3, C, H * W).permute(1, 0, 2, 3)  # 3, B, C, HW
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = torch.matmul(q.transpose(-2, -1), k) * (C ** -0.5)
        attn = F.softmax(attn, dim=-1)

        out = torch.matmul(v, attn.transpose(-2, -1))
        out = out.reshape(B, C, H, W)
        return self.proj(out)


class DownBlock(nn.Module):
    """UNet 下采样块。"""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, has_attn: bool = False):
        super().__init__()
        self.res = ResBlock(in_ch, out_ch, cond_dim)
        self.attn = SelfAttention(out_ch) if has_attn else nn.Identity()
        self.down = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)

    def forward(self, x, cond):
        h = self.res(x, cond)
        h = self.attn(h)
        skip = h  # 用于跳跃连接
        h = self.down(h)
        return h, skip


class UpBlock(nn.Module):
    """UNet 上采样块。"""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, has_attn: bool = False):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1)
        self.res = ResBlock(out_ch * 2, out_ch, cond_dim)
        self.attn = SelfAttention(out_ch) if has_attn else nn.Identity()

    def forward(self, x, skip, cond):
        h = self.up(x)
        h = torch.cat([h, skip], dim=1)
        h = self.res(h, cond)
        h = self.attn(h)
        return h


class UNetDenoiser(nn.Module):
    """
    以字节编码为条件的 UNet 噪声预测器。

    输入: 带噪图像 (B, C, H, W) + 时间步 t + 字节条件
    输出: 预测噪声 ε (B, C, H, W)
    """

    def __init__(
        self,
        img_channels: int = Config.IMG_CHANNELS,
        img_size: int = Config.IMG_SIZE,
        cond_dim: int = Config.DIFF_LATENT_DIM,
        time_dim: int = 256,
        channels: list = None,
    ):
        super().__init__()

        if channels is None:
            channels = [64, 128, 256]

        self.time_embed = TimeEmbedding(time_dim)

        # 条件混合: 时间嵌入 + 字节编码
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim + time_dim, cond_dim),
            nn.ReLU(),
        )

        # 输入卷积
        self.in_conv = nn.Conv2d(img_channels, channels[0], 3, padding=1)

        # Down 块
        self.down_blocks = nn.ModuleList()
        in_ch = channels[0]
        for i, out_ch in enumerate(channels):
            has_attn = (i == len(channels) - 1)  # 最深层加注意力
            self.down_blocks.append(DownBlock(in_ch, out_ch, cond_dim, has_attn))
            in_ch = out_ch

        # Middle 块
        self.mid_res1 = ResBlock(channels[-1], channels[-1], cond_dim)
        self.mid_attn = SelfAttention(channels[-1])
        self.mid_res2 = ResBlock(channels[-1], channels[-1], cond_dim)

        # Up 块
        self.up_blocks = nn.ModuleList()
        for i, out_ch in enumerate(reversed(channels)):
            has_attn = (i == 0)  # 最深层加注意力
            self.up_blocks.append(UpBlock(in_ch, out_ch, cond_dim, has_attn))
            in_ch = out_ch

        # 输出卷积
        self.out_conv = nn.Sequential(
            nn.Conv2d(channels[0], channels[0], 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels[0], img_channels, 3, padding=1),
        )

    def forward(self, x, t, cond):
        """
        参数:
            x: (B, C, H, W) 带噪图像 [0, 1]
            t: (B,) 时间步整数
            cond: (B, cond_dim) 字节条件向量

        返回:
            noise_pred: (B, C, H, W) 预测噪声
        """
        # 时间嵌入
        t_emb = self.time_embed(t)  # (B, time_dim)

        # 混合条件
        mixed_cond = self.cond_proj(torch.cat([t_emb, cond], dim=-1))  # (B, cond_dim)

        # 编码
        h = self.in_conv(x)
        skips = []
        for down in self.down_blocks:
            h, skip = down(h, mixed_cond)
            skips.append(skip)

        # Middle
        h = self.mid_res1(h, mixed_cond)
        h = self.mid_attn(h)
        h = self.mid_res2(h, mixed_cond)

        # 解码
        for up, skip in zip(self.up_blocks, reversed(skips)):
            h = up(h, skip, mixed_cond)

        return self.out_conv(h)


class DiffusionReconstructor(nn.Module):
    """
    扩散模型图像重建器 — 封装 UNet + ByteStreamEncoder + 采样。
    """

    def __init__(
        self,
        unet: nn.Module = None,
        encoder: nn.Module = None,
        scheduler: NoiseScheduler = None,
        img_channels: int = Config.IMG_CHANNELS,
        img_size: int = Config.IMG_SIZE,
    ):
        super().__init__()

        self.img_channels = img_channels
        self.img_size = img_size
        self.encoder = encoder or ByteStreamEncoder(
            latent_dim=Config.DIFF_LATENT_DIM,
        )
        self.unet = unet or UNetDenoiser()
        self.scheduler = scheduler or NoiseScheduler()

    def forward(self, x):
        """
        参数:
            x: (B, 1, max_bytes) 字节流

        返回:
            img: (B, C, H, W) 重建图像
        """
        return self.sample(x)

    @torch.no_grad()
    def sample(self, byte_tensor, num_steps=None, method='ddim', eta=0.0):
        """
        从字节流采样重建图像。

        参数:
            byte_tensor: (B, 1, max_bytes) 或 (1, max_bytes)
            num_steps: 采样步数（默认用 DDIM 步数）
            method: 'ddpm' 或 'ddim'
            eta: DDIM 随机系数（0 = 确定性）

        返回:
            (B, C, H, W) 重建图像 [0, 1]
        """
        if byte_tensor.dim() == 2:
            byte_tensor = byte_tensor.unsqueeze(0)

        self.eval()

        # 编码条件
        cond = self.encoder(byte_tensor.float())

        B = byte_tensor.size(0)
        if num_steps is None:
            num_steps = Config.DIFF_SAMPLE_STEPS

        # 从纯噪声开始
        x = torch.randn(B, self.img_channels, self.img_size, self.img_size,
                        device=cond.device)

        if method == 'ddim':
            timesteps = self.scheduler.get_ddim_timesteps(num_steps)
            for i, t in enumerate(timesteps):
                t_batch = torch.full((B,), t, device=cond.device, dtype=torch.long)
                noise_pred = self.unet(x, t_batch, cond)
                prev_t = timesteps[i + 1] if i < len(timesteps) - 1 else -1
                x, _ = self.scheduler.step_ddim(noise_pred, t_batch, x, prev_t, eta)
        else:
            # DDPM
            for t in reversed(range(self.scheduler.T)):
                t_batch = torch.full((B,), t, device=cond.device, dtype=torch.long)
                noise_pred = self.unet(x, t_batch, cond)
                x, _ = self.scheduler.step_ddpm(noise_pred, t_batch, x)

        return torch.clamp(x, 0, 1)

    @torch.no_grad()
    def reconstruct(self, byte_tensor):
        """
        单图像重建接口（与 BMPReconstructor.reconstruct 兼容）。
        """
        return self.sample(byte_tensor).squeeze(0)


if __name__ == '__main__':
    # 测试组件
    scheduler = NoiseScheduler(T=50)

    # 测试 UNet
    unet = UNetDenoiser()
    print(f"UNetDenoiser 参数量: {sum(p.numel() for p in unet.parameters()):,}")

    x = torch.randn(2, 3, 32, 32)
    t = torch.randint(0, 50, (2,))
    cond = torch.randn(2, 256)
    noise_pred = unet(x, t, cond)
    print(f"UNet 输入: {x.shape}, t: {t.shape}, cond: {cond.shape}")
    print(f"UNet 输出: {noise_pred.shape}")

    # 测试 DiffusionReconstructor
    dr = DiffusionReconstructor()
    print(f"\nDiffusionReconstructor 总参数量: {sum(p.numel() for p in dr.parameters()):,}")

    bytes_in = torch.randn(2, 1, Config.MAX_BYTES)
    out = dr.sample(bytes_in, num_steps=10, method='ddim')
    print(f"采样输入: {bytes_in.shape} -> 输出: {out.shape}")

    # 测试噪声调度
    x0 = torch.randn(2, 3, 32, 32)
    noise = torch.randn_like(x0)
    t = torch.randint(0, 50, (2,))
    xt = scheduler.add_noise(x0, noise, t)
    print(f"\n加噪: x0={x0.shape} -> xt={xt.shape}")

    print("\n所有扩散模型测试通过!")
