import torch
import numpy as np
from .base_attack import BaseAttack

class MetricBasedAttack(BaseAttack):
    """
    基于度量的成员推断攻击

    支持多种度量方式：
    - confidence: 预测置信度
    - entropy: 预测熵
    - modified_entropy: 修正熵
    """

    def train(self, shadow_data=None):
        """基于度量的攻击不需要训练"""
        pass

    def infer(self, data, labels):
        """
        执行成员推断

        Args:
            data: 待推断的数据
            labels: 对应的真实标签

        Returns:
            predictions: 成员预测结果 (0/1)
            confidence: 预测置信度
        """
        metric = self.config.get('metric', 'confidence')

        # 获取模型预测
        predictions_probs = self._get_predictions(data)
        labels_np = labels.numpy()

        if metric == 'confidence':
            # 使用预测置信度
            scores = np.array([
                predictions_probs[i, labels_np[i]]
                for i in range(len(labels_np))
            ])
        elif metric == 'entropy':
            # 使用预测熵（熵越小，越可能是成员）
            epsilon = 1e-10
            entropy = -np.sum(predictions_probs * np.log(predictions_probs + epsilon), axis=1)
            scores = -entropy  # 取负值，使得熵小的样本得分高
        elif metric == 'modified_entropy':
            # 修正熵：考虑真实标签的置信度
            epsilon = 1e-10
            entropy = -np.sum(predictions_probs * np.log(predictions_probs + epsilon), axis=1)
            confidence = np.array([
                predictions_probs[i, labels_np[i]]
                for i in range(len(labels_np))
            ])
            scores = confidence - entropy
        else:
            raise ValueError(f"不支持的度量方式: {metric}")

        # 归一化到[0, 1]
        scores_normalized = (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)

        # 基于阈值判断
        threshold = self.config.get('threshold', 0.5)
        predictions = (scores_normalized > threshold).astype(int)

        return predictions, scores_normalized
