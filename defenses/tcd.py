import torch
import torch.nn as nn
import numpy as np

class TCDDefense(nn.Module):
    """
    时间步混淆防御 (Timestep Confusion Defense, TCD)

    把扩散模型的去噪过程给打乱，使攻击者难以利用时间步信息
    """

    def __init__(self, base_model, confusion_prob=0.3):
        super().__init__()
        self.base_model = base_model
        self.confusion_prob = confusion_prob

    def forward(self, x, timestep):
        """前向传播时混淆时间步"""
        # 训练和推理时都混淆（防止过拟合）
        if torch.rand(1).item() < self.confusion_prob:
            # 随机偏移时间步（减小范围降低FID）
            max_offset = 100  # 从900降到100
            offset = torch.randint(-max_offset, max_offset + 1, (1,)).item()
            confused_timestep = torch.clamp(timestep + offset, 0, 999)
            return self.base_model(x, confused_timestep)
        else:
            return self.base_model(x, timestep)

def apply_tcd_defense(ddpm_model, confusion_prob=0.3):
    """
    应用TCD防御到DDPM模型

    Args:
        ddpm_model: DDPM模型
        confusion_prob: 混淆概率（默认0.3，平衡FID和防御）

    Returns:
        defended_model: 添加了防御的模型
    """
    ddpm_model.model = TCDDefense(ddpm_model.model, confusion_prob)
    return ddpm_model
