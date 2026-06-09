import torch
import numpy as np
from .base_attack import BaseAttack

class ThresholdAttack(BaseAttack):
    """
    基于阈值的成员推断攻击

    原理：如果模型对某个样本的预测置信度高于阈值，则判断为成员
    """

    def train(self, shadow_data=None):
        """阈值攻击不需要训练"""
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
        threshold = self.config.get('threshold', 0.5)

        # 获取模型预测
        predictions_probs = self._get_predictions(data)

        # 提取真实标签对应的置信度
        labels_np = labels.numpy()
        confidence = np.array([
            predictions_probs[i, labels_np[i]]
            for i in range(len(labels_np))
        ])

        # 基于阈值判断
        predictions = (confidence > threshold).astype(int)

        return predictions, confidence
