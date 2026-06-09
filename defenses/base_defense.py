from abc import ABC, abstractmethod
import torch

class BaseDefense(ABC):
    """防御方法基类"""

    def __init__(self, config):
        """
        Args:
            config: 防御配置字典
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @abstractmethod
    def apply(self, model, train_loader, val_loader):
        """
        应用防御方法训练模型

        Args:
            model: 待训练的模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器

        Returns:
            trained_model: 训练后的模型
            training_info: 训练信息字典
        """
        pass

    def get_name(self):
        """返回防御方法名称"""
        return self.__class__.__name__

    def _evaluate(self, model, data_loader):
        """
        评估模型性能

        Args:
            model: 待评估的模型
            data_loader: 数据加载器

        Returns:
            accuracy: 准确率
            loss: 平均损失
        """
        model.eval()
        correct = 0
        total = 0
        total_loss = 0
        criterion = torch.nn.CrossEntropyLoss()

        with torch.no_grad():
            for data, labels in data_loader:
                data, labels = data.to(self.device), labels.to(self.device)
                outputs = model(data)
                loss = criterion(outputs, labels)

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        accuracy = 100. * correct / total
        avg_loss = total_loss / len(data_loader)

        return accuracy, avg_loss
