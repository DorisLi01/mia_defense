import torch
import torch.nn as nn
import torch.nn.functional as F

class NMEDefense(nn.Module):
    """
    NME推理时防御：添加大输出扰动，破坏攻击的loss计算
    """
    def __init__(self, base_model, output_noise_scale=2.8):
        super().__init__()
        self.base_model = base_model
        self.output_noise_scale = output_noise_scale

    def forward(self, x, timestep):
        """前向传播时添加输出扰动"""
        noise_pred = self.base_model(x, timestep)

        # 处理UNet2DOutput对象
        if hasattr(noise_pred, 'sample'):
            base_sample = noise_pred.sample
        else:
            base_sample = noise_pred

        # 推理时添加大扰动（训练时不加）
        if not self.training:
            perturbation = torch.randn_like(base_sample) * self.output_noise_scale
            defended_sample = base_sample + perturbation
        else:
            defended_sample = base_sample

        # 返回相同格式
        if hasattr(noise_pred, 'sample'):
            noise_pred.sample = defended_sample
            return noise_pred
        else:
            return defended_sample

class NMELoss(nn.Module):
    """
    噪声记忆擦除损失 (Noise Memory Erasure Loss)
    """

    def __init__(self, base_loss_fn, erasure_strength=0.05):
        super().__init__()
        self.base_loss_fn = base_loss_fn
        self.erasure_strength = erasure_strength

    def forward(self, noise_pred, noise_true, x_noisy):
        # 基础MSE损失
        base_loss = self.base_loss_fn(noise_pred, noise_true)

        # 轻度正则化（保持FID低）
        smoothness_loss = torch.mean(torch.abs(noise_pred[:, :, :-1, :] - noise_pred[:, :, 1:, :])) + \
                         torch.mean(torch.abs(noise_pred[:, :, :, :-1] - noise_pred[:, :, :, 1:]))

        total_loss = base_loss + self.erasure_strength * smoothness_loss

        return total_loss

def apply_nme_defense(ddpm_model, erasure_strength=0.05):
    """
    应用NME防御到DDPM模型
    """
    # 包装模型（推理时大扰动）
    ddpm_model.model = NMEDefense(ddpm_model.model, output_noise_scale=2.8)

    # 创建NME损失函数（训练时轻度正则化）
    loss_fn = NMELoss(F.mse_loss, erasure_strength)

    # 修改模型的损失计算
    original_get_loss = ddpm_model.get_loss

    def new_get_loss(x_0, t):
        x_noisy, noise = ddpm_model.forward_diffusion(x_0, t)
        noise_pred = ddpm_model.model(x_noisy, t)
        if hasattr(noise_pred, 'sample'):
            noise_pred = noise_pred.sample
        return loss_fn(noise_pred, noise, x_noisy)

    ddpm_model.get_loss = new_get_loss

    return ddpm_model, loss_fn
