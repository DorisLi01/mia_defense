from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve
)
import numpy as np

def calculate_metrics(predictions, ground_truth, confidence):
    """
    计算成员推断攻击的评估指标

    Args:
        predictions: 预测结果 (0/1数组)
        ground_truth: 真实标签 (0/1数组)
        confidence: 预测置信度 (连续值)

    Returns:
        metrics: 包含各种评估指标的字典
    """
    # 转换为numpy数组
    predictions = np.array(predictions)
    ground_truth = np.array(ground_truth)
    confidence = np.array(confidence)

    # 基本分类指标
    metrics = {
        'accuracy': accuracy_score(ground_truth, predictions),
        'precision': precision_score(ground_truth, predictions, zero_division=0),
        'recall': recall_score(ground_truth, predictions, zero_division=0),
        'f1': f1_score(ground_truth, predictions, zero_division=0),
    }

    # AUC指标
    if len(np.unique(ground_truth)) > 1:
        metrics['auc'] = roc_auc_score(ground_truth, confidence)

        # 计算TPR@FPR=0.01 (隐私领域常用指标)
        fpr, tpr, _ = roc_curve(ground_truth, confidence)
        idx = np.where(fpr <= 0.01)[0]
        metrics['tpr_at_fpr_0.01'] = tpr[idx[-1]] if len(idx) > 0 else 0.0

        # 计算TPR@FPR=0.1
        idx = np.where(fpr <= 0.1)[0]
        metrics['tpr_at_fpr_0.1'] = tpr[idx[-1]] if len(idx) > 0 else 0.0
    else:
        metrics['auc'] = 0.0
        metrics['tpr_at_fpr_0.01'] = 0.0
        metrics['tpr_at_fpr_0.1'] = 0.0

    # 优势（Advantage）：攻击准确率与随机猜测的差距
    metrics['advantage'] = metrics['accuracy'] - 0.5

    return metrics
