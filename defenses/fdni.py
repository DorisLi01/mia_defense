import torch
import torch.nn as nn
import torch.fft as fft

class FDNIDefense(nn.Module):
    """
    频域噪声注入防御 (Frequency-Domain Noise Injection, FDNI)

    在频域注入噪声，破坏攻击者利用的频域特征
    """

    def __init__(self, base_model, noise_scale=0.05):
        super().__init__()
        self.base_model = base_model
        self.noise_scale = noise_scale

    def add_frequency_noise(self, x):
        """在频域添加噪声"""
        # 转换到频域
        x_freq = fft.fft2(x, dim=(-2, -1))

        # 添加频域噪声
        noise_real = torch.randn_like(x_freq.real) * self.noise_scale
        noise_imag = torch.randn_like(x_freq.imag) * self.noise_scale

        x_freq_noisy = torch.complex(
            x_freq.real + noise_real,
            x_freq.imag + noise_imag
        )

        # 转换回空域
        x_noisy = fft.ifft2(x_freq_noisy, dim=(-2, -1)).real

        return x_noisy

    def forward(self, x, timestep):
        """前向传播时在频域添加噪声"""
        if self.training:
            # 训练时不添加噪声
            return self.base_model(x, timestep)
        else:
            # 推理时添加频域噪声
            x_noisy = self.add_frequency_noise(x)
            return self.base_model(x_noisy, timestep)

def apply_fdni_defense(ddpm_model, noise_scale=0.05):
    """
    应用FDNI防御到DDPM模型

    Args:
        ddpm_model: DDPM模型
        noise_scale: 频域噪声强度

    Returns:
        defended_model: 添加了防御的模型
    """
    ddpm_model.model = FDNIDefense(ddpm_model.model, noise_scale)
    return ddpm_model
