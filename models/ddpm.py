import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

class SinusoidalPositionEmbeddings(nn.Module):
    """时间步的正弦位置编码"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = np.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class Block(nn.Module):
    """基础卷积块"""
    def __init__(self, in_ch, out_ch, time_emb_dim, up=False):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        if up:
            self.conv1 = nn.Conv2d(2*in_ch, out_ch, 3, padding=1)
            self.transform = nn.ConvTranspose2d(out_ch, out_ch, 4, 2, 1)
        else:
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
            self.transform = nn.Conv2d(out_ch, out_ch, 4, 2, 1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bnorm1 = nn.BatchNorm2d(out_ch)
        self.bnorm2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()

    def forward(self, x, t):
        # 第一个卷积
        h = self.bnorm1(self.relu(self.conv1(x)))
        # 时间嵌入
        time_emb = self.relu(self.time_mlp(t))
        time_emb = time_emb[(..., ) + (None, ) * 2]
        # 加上时间嵌入
        h = h + time_emb
        # 第二个卷积
        h = self.bnorm2(self.relu(self.conv2(h)))
        # 下采样或上采样
        return self.transform(h)

class SimpleUNet(nn.Module):
    """简化的UNet架构用于DDPM"""
    def __init__(self, image_channels=3, down_channels=(64, 128, 256, 512, 1024),
                 up_channels=(1024, 512, 256, 128, 64), time_emb_dim=256):
        super().__init__()

        # 时间嵌入
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU()
        )

        # 初始卷积
        self.conv0 = nn.Conv2d(image_channels, down_channels[0], 3, padding=1)

        # 下采样
        self.downs = nn.ModuleList([Block(down_channels[i], down_channels[i+1], time_emb_dim)
                                    for i in range(len(down_channels)-1)])

        # 上采样
        self.ups = nn.ModuleList([Block(up_channels[i], up_channels[i+1], time_emb_dim, up=True)
                                  for i in range(len(up_channels)-1)])

        # 输出层
        self.output = nn.Conv2d(up_channels[-1], image_channels, 1)

    def forward(self, x, timestep):
        # 时间嵌入
        t = self.time_mlp(timestep)
        # 初始卷积
        x = self.conv0(x)
        # UNet
        residual_inputs = []
        for down in self.downs:
            x = down(x, t)
            residual_inputs.append(x)
        for up in self.ups:
            residual_x = residual_inputs.pop()
            x = torch.cat((x, residual_x), dim=1)
            x = up(x, t)
        return self.output(x)

class DDPM(nn.Module):
    """DDPM扩散模型"""
    def __init__(self, model, timesteps=1000, beta_start=0.0001, beta_end=0.02,
                 image_size=32, device='cuda'):
        super().__init__()
        self.model = model
        self.timesteps = timesteps
        self.image_size = image_size
        self.device = device

        # 定义beta schedule
        self.betas = torch.linspace(beta_start, beta_end, timesteps).to(device)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

        # 用于前向扩散
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)

        # 用于后向去噪
        self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)

    def forward_diffusion(self, x_0, t, noise=None):
        """前向扩散过程：添加噪声"""
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]

        # q(x_t | x_0)
        return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise, noise

    def get_loss(self, x_0, t):
        """计算训练损失"""
        x_noisy, noise = self.forward_diffusion(x_0, t)
        noise_pred = self.model(x_noisy, t)
        return F.mse_loss(noise, noise_pred)

    @torch.no_grad()
    def sample_timestep(self, x, t):
        """单步去噪"""
        betas_t = self.betas[t][:, None, None, None]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        sqrt_recip_alphas_t = self.sqrt_recip_alphas[t][:, None, None, None]

        # 预测噪声
        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * self.model(x, t) / sqrt_one_minus_alphas_cumprod_t
        )

        if t[0] == 0:
            return model_mean
        else:
            posterior_variance_t = self.posterior_variance[t][:, None, None, None]
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def sample(self, batch_size, num_inference_steps=200):
        """完整的采样过程"""
        # 从纯噪声开始
        img = torch.randn((batch_size, 3, self.image_size, self.image_size), device=self.device)

        # 选择采样的时间步
        timesteps = torch.linspace(self.timesteps - 1, 0, num_inference_steps, dtype=torch.long, device=self.device)

        for i in tqdm(range(len(timesteps)), desc='Sampling', leave=False):
            t = timesteps[i]
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            img = self.sample_timestep(img, t_batch)

        return img

def create_ddpm(image_size=32, device='cuda'):
    """创建DDPM模型"""
    model = SimpleUNet(
        image_channels=3,
        down_channels=(64, 128, 256, 512, 1024),
        up_channels=(1024, 512, 256, 128, 64),
        time_emb_dim=256
    ).to(device)

    ddpm = DDPM(
        model=model,
        timesteps=1000,
        beta_start=0.0001,
        beta_end=0.02,
        image_size=image_size,
        device=device
    )

    return ddpm
