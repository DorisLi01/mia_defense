"""
使用 Hugging Face Diffusers 官方组件的 DDPM
"""
import os
import torch
import torch.nn as nn
from tqdm import tqdm
from diffusers import UNet2DModel, DDPMScheduler

class DDPMPretrained(nn.Module):
    """使用 Hugging Face 预训练 UNet 和官方 Scheduler 的 DDPM"""

    def __init__(self, image_size=32, device='cuda', pretrained_path=None):
        super().__init__()
        self.image_size = image_size
        self.device = device

        # 使用预训练模型
        if pretrained_path:
            print(f"从本地加载预训练模型: {pretrained_path}")
            self.model = UNet2DModel.from_pretrained(
                pretrained_path,
                local_files_only=True
            ).to(device)
            print("✅ 预训练模型加载成功!")
        else:
            # 创建标准 CIFAR-10 模型
            print("创建标准 DDPM 模型...")
            self.model = UNet2DModel(
                sample_size=32,
                in_channels=3,
                out_channels=3,
                layers_per_block=2,
                block_out_channels=(128, 256, 256, 256),
                down_block_types=(
                    "DownBlock2D",
                    "AttnDownBlock2D",
                    "DownBlock2D",
                    "DownBlock2D",
                ),
                up_block_types=(
                    "UpBlock2D",
                    "UpBlock2D",
                    "AttnUpBlock2D",
                    "UpBlock2D",
                ),
            ).to(device)
            print("✅ 模型创建成功!")

        # 使用官方的 DDPM Scheduler（匹配预训练模型的配置）
        self.scheduler = DDPMScheduler(
            num_train_timesteps=1000,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="linear",
            prediction_type="epsilon",
            clip_sample=False  # 不裁剪，保持原始输出
        )

        self.timesteps = 1000

        # 暴露 alphas_cumprod 给 DDIM 采样器使用
        self.alphas_cumprod = self.scheduler.alphas_cumprod.to(device)

    def forward_diffusion(self, x_0, t, noise=None):
        """前向扩散过程"""
        if noise is None:
            noise = torch.randn_like(x_0)

        # 使用 scheduler 添加噪声
        noisy_images = self.scheduler.add_noise(x_0, noise, t)
        return noisy_images, noise

    def get_loss(self, x_0, t):
        """计算训练损失"""
        noise = torch.randn_like(x_0)
        noisy_images = self.scheduler.add_noise(x_0, noise, t)

        # 预测噪声
        noise_pred = self.model(noisy_images, t).sample

        # MSE 损失
        loss = torch.nn.functional.mse_loss(noise_pred, noise)
        return loss

    @torch.no_grad()
    def sample(self, batch_size=64, num_inference_steps=1000):
        """使用官方 scheduler 采样"""
        # 从纯噪声开始
        image = torch.randn(
            (batch_size, 3, self.image_size, self.image_size),
            device=self.device
        )

        # 设置采样步数
        self.scheduler.set_timesteps(num_inference_steps)

        # 逐步去噪
        for t in tqdm(self.scheduler.timesteps, desc='Sampling', leave=False):
            # 预测噪声
            model_output = self.model(image, t).sample

            # 使用 scheduler 计算前一步的图像
            image = self.scheduler.step(model_output, t, image).prev_sample

        return image


def create_ddpm_pretrained(image_size=32, device='cuda', use_pretrained=True):
    """创建 DDPM 模型"""
    if use_pretrained:
        pretrained_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "pretrained_hf_official"  # 使用新下载的官方模型
        )
    else:
        pretrained_path = None

    ddpm = DDPMPretrained(
        image_size=image_size,
        device=device,
        pretrained_path=pretrained_path
    )

    return ddpm
