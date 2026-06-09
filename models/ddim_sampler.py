import torch
import numpy as np
from tqdm import tqdm

class DDIMSampler:
    """
    DDIM (Denoising Diffusion Implicit Models) 采样器

    比 DDPM 更快，质量更好，FID 更低
    """

    def __init__(self, ddpm_model):
        """
        Args:
            ddpm_model: 训练好的 DDPM 模型
        """
        self.model = ddpm_model.model
        self.device = ddpm_model.device
        self.image_size = ddpm_model.image_size

        # 使用 DDPM 的噪声调度
        self.alphas_cumprod = ddpm_model.alphas_cumprod
        self.timesteps = ddpm_model.timesteps

    @torch.no_grad()
    def sample(self, batch_size, num_inference_steps=50, eta=0.0):
        """
        DDIM 采样

        Args:
            batch_size: 批次大小
            num_inference_steps: 采样步数（DDIM 可以用很少的步数）
            eta: 随机性参数（0=完全确定性，1=DDPM）

        Returns:
            生成的图像
        """
        # 从纯噪声开始
        img = torch.randn((batch_size, 3, self.image_size, self.image_size), device=self.device)

        # 选择采样的时间步（均匀间隔）
        timesteps = np.linspace(self.timesteps - 1, 0, num_inference_steps, dtype=np.int64)

        for i in tqdm(range(len(timesteps)), desc='DDIM Sampling', leave=False):
            t = int(timesteps[i])
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)

            # 预测噪声
            noise_pred = self.model(img, t_batch)
            if hasattr(noise_pred, 'sample'):
                noise_pred = noise_pred.sample

            # 获取 alpha 值
            alpha_t = self.alphas_cumprod[t].to(self.device)

            # 获取前一个时间步的 alpha
            if i < len(timesteps) - 1:
                t_prev = int(timesteps[i + 1])
                alpha_t_prev = self.alphas_cumprod[t_prev].to(self.device)
            else:
                alpha_t_prev = torch.tensor(1.0, device=self.device)

            # DDIM 更新公式
            # 预测 x0
            pred_x0 = (img - torch.sqrt(1 - alpha_t) * noise_pred) / torch.sqrt(alpha_t)
            pred_x0 = torch.clamp(pred_x0, -1, 1)  # 限制范围

            # 计算方向
            dir_xt = torch.sqrt(1 - alpha_t_prev - eta**2 * (1 - alpha_t_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_t_prev)) * noise_pred

            # 更新 x
            img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

            # 添加随机噪声（如果 eta > 0）
            if eta > 0 and i < len(timesteps) - 1:
                noise = torch.randn_like(img)
                sigma_t = eta * torch.sqrt((1 - alpha_t_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_t_prev))
                img = img + sigma_t * noise

        return img


def add_ddim_sampler(ddpm_model):
    """
    给 DDPM 模型添加 DDIM 采样方法

    Args:
        ddpm_model: DDPM 模型

    Returns:
        添加了 sample_ddim 方法的模型
    """
    ddim_sampler = DDIMSampler(ddpm_model)
    ddpm_model.sample_ddim = ddim_sampler.sample
    return ddpm_model
