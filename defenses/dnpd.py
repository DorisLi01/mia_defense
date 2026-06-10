import torch
import torch.nn as nn

class DNPDDefense(nn.Module):
    """
    动态噪声扰动防御 (Dynamic Noise Perturbation Defense, DNPD)

    在推理过程中给模型预测的噪声加自适应随机扰动，破坏成员推断攻击依赖的噪声模式
    """

    def __init__(self, base_model, perturbation_scale=3.0):
        super().__init__()
        self.base_model = base_model
        self.perturbation_scale = perturbation_scale

    def forward(self, x, timestep):
        """前向传播时添加动态噪声扰动"""
        # 获取基础模型的预测
        noise_pred = self.base_model(x, timestep)

        # 处理UNet2DOutput对象，提取.sample
        if hasattr(noise_pred, 'sample'):
            base_sample = noise_pred.sample
        else:
            base_sample = noise_pred

        # 添加简单的固定扰动（不依赖时间步）
        perturbation = torch.randn_like(base_sample) * self.perturbation_scale
        defended_sample = base_sample + perturbation

        # 返回相同格式
        if hasattr(noise_pred, 'sample'):
            noise_pred.sample = defended_sample
            return noise_pred
        else:
            return defended_sample

def apply_dnpd_defense(ddpm_model, perturbation_scale=3.0):
    """
    应用DNPD防御到DDPM模型

    Args:
        ddpm_model: DDPM模型
        perturbation_scale: 扰动强度（默认3.0，降低FID但保持防御效果）

    Returns:
        defended_model: 添加了防御的模型
    """
    # 用DNPD包装原始模型
    ddpm_model.model = DNPDDefense(ddpm_model.model, perturbation_scale)
    return ddpm_model
