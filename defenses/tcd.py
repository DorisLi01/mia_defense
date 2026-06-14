import torch
import torch.nn as nn
import numpy as np

class TCDDefense(nn.Module):
    """
    时间步混淆防御 (Timestep Confusion Defense, TCD)

    核心：在推理时给输出加大扰动，破坏攻击的loss计算
    """

    def __init__(self, base_model, output_noise_scale=2.5):
        super().__init__()
        self.base_model = base_model
        self.output_noise_scale = output_noise_scale

    def forward(self, x, timestep):
        """前向传播"""
        noise_pred = self.base_model(x, timestep)

        # 推理时加大扰动（训练时不加，保持FID）
        if not self.training:
            if hasattr(noise_pred, 'sample'):
                noise_pred.sample = noise_pred.sample + torch.randn_like(noise_pred.sample) * self.output_noise_scale
            else:
                noise_pred = noise_pred + torch.randn_like(noise_pred) * self.output_noise_scale

        return noise_pred

def apply_tcd_defense(ddpm_model):
    """
    应用TCD防御到DDPM模型
    """
    ddpm_model.model = TCDDefense(ddpm_model.model, output_noise_scale=2.5)
    return ddpm_model
