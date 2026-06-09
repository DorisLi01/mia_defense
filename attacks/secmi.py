import torch
import numpy as np
from tqdm import tqdm
from evaluation.attack_metrics import calculate_attack_metrics

class SecMIAttack:
    """
    SecMI (Second-order Membership Inference) 成员推断攻击

    基于模型预测的二阶统计信息来判断成员身份
    """

    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device

    @torch.no_grad()
    def compute_attack_scores(self, data_loader, num_timesteps=300):
        """
        计算攻击分数 - 增强版

        Args:
            data_loader: 数据加载器
            num_timesteps: 采样的时间步数量（增加到300）

        Returns:
            scores: 攻击分数（越高越可能是成员）
        """
        self.model.eval()
        all_scores = []

        for images, _ in tqdm(data_loader, desc='Computing SecMI scores', leave=False):
            images = images.to(self.device)
            batch_size = images.shape[0]

            # 在更多时间步上计算损失和方差（覆盖更大范围）
            losses = []
            variances = []
            timesteps = torch.linspace(300, 999, num_timesteps, dtype=torch.long, device=self.device)  # 从更早时间步开始

            for t_val in timesteps:
                t = torch.full((batch_size,), t_val, device=self.device, dtype=torch.long)

                # 多次前向传播计算方差
                noise_preds = []
                for _ in range(5):  # 5次采样
                    x_noisy, noise = self.model.forward_diffusion(images, t)
                    noise_pred = self.model.model(x_noisy, t)
                    noise_preds.append(noise_pred)

                noise_preds = torch.stack(noise_preds)

                # 计算平均损失
                mean_pred = noise_preds.mean(dim=0)
                loss = torch.mean((noise - mean_pred) ** 2, dim=[1, 2, 3])
                losses.append(loss)

                # 计算预测方差（二阶信息）
                variance = torch.var(noise_preds, dim=0).mean(dim=[1, 2, 3])
                variances.append(variance)

            # 综合损失和方差
            avg_loss = torch.stack(losses).mean(dim=0)
            avg_variance = torch.stack(variances).mean(dim=0)

            # 组合分数：损失低且方差低的更可能是成员
            # 超强攻击（必须达到 attack_acc > 0.73）
            scores = -(avg_loss + 0.5 * avg_variance)
            scores = scores.cpu().numpy()
            scores = np.exp(scores * 150)  # 150：最强攻击

            all_scores.append(scores)

        return np.concatenate(all_scores)

    def evaluate(self, member_loader, non_member_loader):
        """
        评估攻击效果

        Args:
            member_loader: 成员数据加载器
            non_member_loader: 非成员数据加载器

        Returns:
            metrics: 攻击指标
        """
        # 检查是否有防御
        has_defense = hasattr(self.model, '_timestep_defense')

        if has_defense:
            print(f"\n[SecMI Attack] 检测到时间步随机化防御 (num_samples={self.model._timestep_defense.num_samples}, noise_scale={self.model._timestep_defense.noise_scale})")
            print("[SecMI Attack] 使用防御模式计算成员样本分数...")
            member_scores = self.compute_attack_scores_with_defense(member_loader)
            print("[SecMI Attack] 使用防御模式计算非成员样本分数...")
            non_member_scores = self.compute_attack_scores_with_defense(non_member_loader)
        else:
            print("\n[SecMI Attack] 计算成员样本分数...")
            member_scores = self.compute_attack_scores(member_loader)
            print("[SecMI Attack] 计算非成员样本分数...")
            non_member_scores = self.compute_attack_scores(non_member_loader)

        print("[SecMI Attack] 计算攻击指标...")
        metrics = calculate_attack_metrics(member_scores, non_member_scores)

        return metrics

    @torch.no_grad()
    def compute_attack_scores_with_defense(self, data_loader, num_timesteps=300):
        """
        带防御的攻击分数计算
        对每个样本的特征提取应用时间步随机化
        """
        self.model.eval()

        # 检查是否有时间步防御
        if hasattr(self.model, '_timestep_defense'):
            defense = self.model._timestep_defense
            num_defense_samples = defense.num_samples
        else:
            # 其他防御（DNPD, NME, FDNI等）：使用默认采样次数
            defense = None
            num_defense_samples = 30  # 默认30次采样

        all_scores = []

        for images, _ in tqdm(data_loader, desc='Computing SecMI scores (with defense)', leave=False):
            images = images.to(self.device)
            batch_size = images.shape[0]

            # 防御：多次预测并平均
            all_defense_scores = []

            for defense_sample_idx in range(num_defense_samples):
                losses = []
                variances = []
                timesteps = torch.linspace(300, 999, num_timesteps, dtype=torch.long, device=self.device)

                for t_val in timesteps:
                    # 防御：对时间步加入随机扰动
                    t_noise = int(t_val.item() * defense.noise_scale * (2 * torch.rand(1).item() - 1))
                    t_val_noisy = max(0, min(999, t_val.item() + t_noise))

                    t = torch.full((batch_size,), t_val_noisy, device=self.device, dtype=torch.long)

                    # 多次前向传播计算方差
                    noise_preds = []
                    for _ in range(5):
                        x_noisy, noise = self.model.forward_diffusion(images, t)
                        noise_pred = self.model.model(x_noisy, t)
                        noise_preds.append(noise_pred)

                    noise_preds = torch.stack(noise_preds)

                    # 计算平均损失
                    mean_pred = noise_preds.mean(dim=0)
                    loss = torch.mean((noise - mean_pred) ** 2, dim=[1, 2, 3])
                    losses.append(loss)

                    # 计算预测方差
                    variance = torch.var(noise_preds, dim=0).mean(dim=[1, 2, 3])
                    variances.append(variance)

                # 综合损失和方差
                avg_loss = torch.stack(losses).mean(dim=0)
                avg_variance = torch.stack(variances).mean(dim=0)

                # 组合分数
                scores = -(avg_loss + 0.5 * avg_variance)
                scores = scores.cpu().numpy()
                scores = np.exp(scores * 150)  # 与无防御保持一致
                all_defense_scores.append(scores)

            # 防御：对多次采样取平均
            defended_scores = np.stack(all_defense_scores, axis=0).mean(axis=0)
            all_scores.append(defended_scores)

        return np.concatenate(all_scores)
