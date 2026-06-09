import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from .base_attack import BaseAttack
from models.target_model import create_model

class ShadowModelAttack(BaseAttack):
    """
    基于影子模型的成员推断攻击

    原理：训练多个影子模型，使用影子模型的输出训练攻击分类器
    """

    def __init__(self, target_model, config):
        super().__init__(target_model, config)
        self.shadow_models = []
        self.attack_model = None

    def train(self, shadow_data=None):
        """
        训练影子模型和攻击模型

        Args:
            shadow_data: 影子数据加载器
        """
        if shadow_data is None:
            raise ValueError("影子模型攻击需要影子数据")

        num_shadow = self.config.get('num_shadow_models', 3)
        print(f"\n训练 {num_shadow} 个影子模型...")

        # 训练多个影子模型
        for i in range(num_shadow):
            print(f"\n训练影子模型 {i+1}/{num_shadow}")
            shadow_model = self._train_shadow_model(shadow_data, i)
            self.shadow_models.append(shadow_model)

        # 训练攻击模型
        print("\n训练攻击分类器...")
        self._train_attack_model(shadow_data)

    def _train_shadow_model(self, shadow_data, model_idx):
        """训练单个影子模型"""
        # 创建影子模型（与目标模型相同架构）
        model_config = {
            'architecture': 'resnet18',
            'num_classes': 10,
            'pretrained': False
        }
        shadow_model = create_model(model_config).to(self.device)

        optimizer = optim.SGD(shadow_model.parameters(),
                            lr=self.config.get('shadow_lr', 0.01),
                            momentum=0.9)
        criterion = nn.CrossEntropyLoss()

        epochs = self.config.get('shadow_epochs', 30)
        for epoch in range(epochs):
            shadow_model.train()
            total_loss = 0
            correct = 0
            total = 0

            for data, labels in shadow_data:
                data, labels = data.to(self.device), labels.to(self.device)

                optimizer.zero_grad()
                outputs = shadow_model(data)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

            if (epoch + 1) % 10 == 0:
                acc = 100. * correct / total
                print(f"  Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(shadow_data):.4f}, Acc: {acc:.2f}%")

        return shadow_model

    def _train_attack_model(self, shadow_data):
        """训练攻击分类器"""
        # 收集影子模型的输出作为训练数据
        attack_train_data = []
        attack_train_labels = []

        for shadow_model in self.shadow_models:
            shadow_model.eval()
            with torch.no_grad():
                for data, labels in shadow_data:
                    data = data.to(self.device)
                    outputs = shadow_model(data)
                    probs = torch.softmax(outputs, dim=1)

                    # 提取真实标签对应的置信度作为特征
                    for i in range(len(labels)):
                        confidence = probs[i, labels[i]].item()
                        attack_train_data.append([confidence])
                        attack_train_labels.append(1)  # 影子模型的训练数据标记为成员

        # 简单的攻击分类器（逻辑回归）
        attack_train_data = torch.tensor(attack_train_data, dtype=torch.float32)
        attack_train_labels = torch.tensor(attack_train_labels, dtype=torch.float32)

        self.attack_model = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        ).to(self.device)

        optimizer = optim.Adam(self.attack_model.parameters(), lr=0.001)
        criterion = nn.BCELoss()

        # 训练攻击模型
        for epoch in range(50):
            self.attack_model.train()
            optimizer.zero_grad()

            inputs = attack_train_data.to(self.device)
            targets = attack_train_labels.to(self.device)

            outputs = self.attack_model(inputs).squeeze()
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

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
        if self.attack_model is None:
            raise ValueError("攻击模型未训练，请先调用train()方法")

        # 获取目标模型预测
        predictions_probs = self._get_predictions(data)

        # 提取真实标签对应的置信度
        labels_np = labels.numpy()
        target_confidences = np.array([
            predictions_probs[i, labels_np[i]]
            for i in range(len(labels_np))
        ])

        # 使用攻击模型进行推断
        self.attack_model.eval()
        with torch.no_grad():
            features = torch.tensor(target_confidences.reshape(-1, 1),
                                  dtype=torch.float32).to(self.device)
            confidence = self.attack_model(features).squeeze().cpu().numpy()

        predictions = (confidence > 0.5).astype(int)

        return predictions, confidence
