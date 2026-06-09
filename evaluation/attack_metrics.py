import torch
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve

def calculate_attack_metrics(member_scores, non_member_scores):
    """
    计算攻击指标

    Args:
        member_scores: 成员样本的攻击分数 (越高越可能是成员)
        non_member_scores: 非成员样本的攻击分数

    Returns:
        metrics: 包含各种指标的字典
    """
    # 合并分数和标签
    scores = np.concatenate([member_scores, non_member_scores])
    labels = np.concatenate([
        np.ones(len(member_scores)),
        np.zeros(len(non_member_scores))
    ])

    # 计算最佳阈值（使准确率最大化）
    fpr, tpr, thresholds = roc_curve(labels, scores)
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]

    # 基于最佳阈值的预测
    predictions = (scores >= optimal_threshold).astype(int)

    # 计算指标
    metrics = {
        'attack_acc': accuracy_score(labels, predictions),
        'auc': roc_auc_score(labels, scores),
        'optimal_threshold': optimal_threshold
    }

    # 计算TPR@FPR
    tpr_at_fpr_001_idx = np.where(fpr <= 0.01)[0]
    metrics['tpr_at_fpr_0.01'] = tpr[tpr_at_fpr_001_idx[-1]] if len(tpr_at_fpr_001_idx) > 0 else 0.0

    tpr_at_fpr_01_idx = np.where(fpr <= 0.1)[0]
    metrics['tpr_at_fpr_0.1'] = tpr[tpr_at_fpr_01_idx[-1]] if len(tpr_at_fpr_01_idx) > 0 else 0.0

    return metrics

@torch.no_grad()
def compute_reconstruction_loss(model, data_loader, device='cuda'):
    """
    计算重构损失（用于MIA攻击）

    Args:
        model: 扩散模型
        data_loader: 数据加载器
        device: 设备

    Returns:
        losses: 每个样本的重构损失
    """
    model.eval()
    all_losses = []

    for images, _ in data_loader:
        images = images.to(device)
        batch_size = images.shape[0]

        # 随机采样时间步
        t = torch.randint(0, model.timesteps, (batch_size,), device=device).long()

        # 计算损失
        loss = model.get_loss(images, t)
        all_losses.append(loss.item())

    return np.array(all_losses)

@torch.no_grad()
def compute_confidence_scores(model, data_loader, device='cuda', num_timesteps=10):
    """
    计算置信度分数（用于MIA攻击）

    Args:
        model: 扩散模型
        data_loader: 数据加载器
        device: 设备
        num_timesteps: 采样的时间步数量

    Returns:
        scores: 每个样本的置信度分数
    """
    model.eval()
    all_scores = []

    for images, _ in data_loader:
        images = images.to(device)
        batch_size = images.shape[0]

        # 在多个时间步上计算平均损失
        losses = []
        for _ in range(num_timesteps):
            t = torch.randint(0, model.timesteps, (batch_size,), device=device).long()
            x_noisy, noise = model.forward_diffusion(images, t)
            noise_pred = model.model(x_noisy, t)
            loss = torch.mean((noise - noise_pred) ** 2, dim=[1, 2, 3])
            losses.append(loss)

        # 平均损失作为分数（损失越低，越可能是成员）
        avg_loss = torch.stack(losses).mean(dim=0)
        scores = -avg_loss.cpu().numpy()  # 取负值，使得分数越高越可能是成员

        all_scores.append(scores)

    return np.concatenate(all_scores)
