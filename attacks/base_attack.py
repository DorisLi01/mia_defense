from abc import ABC, abstractmethod
import torch
import numpy as np

class BaseAttack(ABC):
    """成员推断攻击基类"""

    def __init__(self, target_model, config):
        """
        Args:
            target_model: 目标模型
            config: 攻击配置字典
        """
        self.target_model = target_model
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @abstractmethod
    def train(self, shadow_data=None):
        """
        训练攻击模型（如果需要）

        Args:
            shadow_data: 影子数据加载器（可选）
        """
        pass

    @abstractmethod
    def infer(self, data, labels):
        """
        执行成员推断

        Args:
            data: 待推断的数据 (Tensor)
            labels: 对应的真实标签 (Tensor)

        Returns:
            predictions: 成员预测结果 (0/1数组)
            confidence: 预测置信度 (连续值数组)
        """
        pass

    def get_name(self):
        """返回攻击方法名称"""
        return self.__class__.__name__

    def _get_predictions(self, data):
        """
        获取目标模型的预测结果

        Args:
            data: 输入数据

        Returns:
            predictions: 预测概率分布
        """
        self.target_model.eval()
        with torch.no_grad():
            data = data.to(self.device)
            outputs = self.target_model(data)
            predictions = torch.softmax(outputs, dim=1)
        return predictions.cpu().numpy()
