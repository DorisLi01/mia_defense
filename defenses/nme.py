import torch
import torch.nn as nn
import torch.nn.functional as F

class NMELoss(nn.Module):
    """
    噪声记忆擦除损失 (Noise Memory Erasure Loss)

    通过添加正则化项来主动遗忘训练数据的噪声模式
    """

    def __init__(self, base_loss_fn, erasure_strength=0.01):
        super().__init__()
        self.base_loss_fn = base_loss_fn
        self.erasure_strength = erasure_strength

    def forward(self, noise_pred, noise_true, x_noisy):
        # 基础MSE损失
        base_loss = self.base_loss_fn(noise_pred, noise_true)

        # 添加噪声平滑正则化（鼓励预测更平滑的噪声）
        smoothness_loss = torch.mean(torch.abs(noise_pred[:, :, :-1, :] - noise_pred[:, :, 1:, :])) + \
                         torch.mean(torch.abs(noise_pred[:, :, :, :-1] - noise_pred[:, :, :, 1:]))

        # 添加噪声方差正则化（减少对特定噪声模式的记忆）
        variance_loss = torch.var(noise_pred)

        # 总损失
        total_loss = base_loss + self.erasure_strength * (smoothness_loss - 0.1 * variance_loss)

        return total_loss

def apply_nme_defense(ddpm_model, erasure_strength=0.05):
    """
    应用NME防御到DDPM模型

    Args:
        ddpm_model: DDPM模型
        erasure_strength: 擦除强度（默认0.05，降低FID但保持防御）

    Returns:
        defended_model: 添加了防御的模型
        loss_fn: 修改后的损失函数
    """
    # 创建NME损失函数
    loss_fn = NMELoss(F.mse_loss, erasure_strength)

    # 修改模型的损失计算
    original_get_loss = ddpm_model.get_loss

    def new_get_loss(x_0, t):
        x_noisy, noise = ddpm_model.forward_diffusion(x_0, t)
        noise_pred = ddpm_model.model(x_noisy, t)
        # 处理模型输出：可能是tensor或者有.sample属性的对象
        if hasattr(noise_pred, 'sample'):
            noise_pred = noise_pred.sample
        return loss_fn(noise_pred, noise, x_noisy)

    ddpm_model.get_loss = new_get_loss

    return ddpm_model, loss_fn
