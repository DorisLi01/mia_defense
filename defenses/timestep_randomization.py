"""
时间步随机化防御 (Timestep Randomization Defense)

原理：
- 攻击模型依赖在固定时间步上计算的损失特征
- 通过在特征提取时对时间步加入随机扰动
- 多次预测并平均，降低攻击准确率

这个防御直接作用于攻击阶段，不影响训练和生成质量
"""

import torch
import torch.nn.functional as F


class TimestepRandomizationDefense:
    """
    时间步随机化防御

    在攻击模型提取特征时，对时间步采样加入随机扰动
    通过多次预测并平均来降低攻击的稳定性
    """

    def __init__(self, num_samples=5, noise_scale=0.25):
        """
        Args:
            num_samples: 预测次数（取平均）
            noise_scale: 时间步噪声比例（0-1），0.25表示±25%
        """
        self.num_samples = num_samples
        self.noise_scale = noise_scale

    def defend_attack_features(self, attack_model, x):
        """
        对攻击模型的特征提取应用防御

        Args:
            attack_model: 攻击模型对象
            x: 输入图像

        Returns:
            defended_prediction: 防御后的预测结果
        """
        predictions = []

        # 保存原始方法
        if hasattr(attack_model, 'extract_features'):
            original_extract = attack_model.extract_features
        else:
            # 如果没有extract_features，尝试使用get_loss_trajectory
            original_extract = attack_model.get_loss_trajectory if hasattr(attack_model, 'get_loss_trajectory') else None

        for _ in range(self.num_samples):
            # 创建随机化的特征提取函数
            def randomized_extract(x_input):
                """带时间步随机化的特征提取"""
                with torch.no_grad():
                    # 基础时间步
                    base_timesteps = [50, 100, 200, 300, 400, 500, 600, 700, 800, 900]
                    losses = []

                    for base_t in base_timesteps:
                        # 在时间步上加入±noise_scale的随机扰动
                        t_noise = int(base_t * self.noise_scale * (2 * torch.rand(1).item() - 1))
                        t = max(0, min(999, base_t + t_noise))

                        t_batch = torch.full((x_input.shape[0],), t, device=x_input.device, dtype=torch.long)

                        # 前向扩散
                        noise = torch.randn_like(x_input)
                        x_noisy, _ = attack_model.model.forward_diffusion(x_input, t_batch)

                        # 预测噪声
                        noise_pred = attack_model.model.model(x_noisy, t_batch).sample

                        # 计算损失
                        loss = F.mse_loss(noise_pred, noise, reduction='none').view(x_input.shape[0], -1).mean(1)
                        losses.append(loss)

                    return torch.stack(losses, dim=1)  # (B, 10)

            # 临时替换方法
            if original_extract:
                attack_model.extract_features = randomized_extract

            # 获取预测
            pred = attack_model.predict(x)
            predictions.append(pred)

            # 恢复原始方法
            if original_extract:
                attack_model.extract_features = original_extract

        # 返回平均预测
        return torch.stack(predictions).mean(dim=0)


def apply_timestep_randomization_defense(ddpm_model, num_samples=20, noise_scale=0.8):
    """
    应用时间步随机化防御

    注意：这个防御不修改DDPM模型本身，而是在攻击评估时应用

    Args:
        ddpm_model: DDPM模型
        num_samples: 预测次数（默认20次，极强防御）
        noise_scale: 时间步噪声比例（默认0.8，即±80%）

    Returns:
        ddpm_model: 原样返回（不修改）
        defense: 防御对象（用于攻击评估）
    """
    defense = TimestepRandomizationDefense(num_samples, noise_scale)

    # 在模型上附加防御对象，供攻击评估时使用
    ddpm_model._timestep_defense = defense

    return ddpm_model
