import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from .base_defense import BaseDefense

class BaselineDefense(BaseDefense):
    """
    基线防御方法（标准训练，无特殊防御）

    用于对比实验，展示未加防御时的成员推断攻击效果
    """

    def apply(self, model, train_loader, val_loader):
        """
        使用标准训练方法训练模型

        Args:
            model: 待训练的模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器

        Returns:
            trained_model: 训练后的模型
            training_info: 训练信息字典
        """
        model = model.to(self.device)

        # 优化器和损失函数
        optimizer = optim.SGD(
            model.parameters(),
            lr=self.config.get('lr', 0.01),
            momentum=self.config.get('momentum', 0.9),
            weight_decay=self.config.get('weight_decay', 0.0005)
        )
        criterion = nn.CrossEntropyLoss()

        epochs = self.config.get('epochs', 50)
        best_val_acc = 0
        training_history = []

        print(f"\n开始训练 (Baseline)...")
        for epoch in range(epochs):
            # 训练阶段
            model.train()
            train_loss = 0
            correct = 0
            total = 0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            for data, labels in pbar:
                data, labels = data.to(self.device), labels.to(self.device)

                optimizer.zero_grad()
                outputs = model(data)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                pbar.set_postfix({
                    'loss': f'{train_loss/len(train_loader):.4f}',
                    'acc': f'{100.*correct/total:.2f}%'
                })

            train_acc = 100. * correct / total

            # 验证阶段
            val_acc, val_loss = self._evaluate(model, val_loader)

            # 记录训练历史
            training_history.append({
                'epoch': epoch + 1,
                'train_loss': train_loss / len(train_loader),
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc
            })

            if val_acc > best_val_acc:
                best_val_acc = val_acc

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")

        print(f"训练完成！最佳验证准确率: {best_val_acc:.2f}%")

        training_info = {
            'best_val_acc': best_val_acc,
            'final_train_acc': train_acc,
            'final_val_acc': val_acc,
            'epochs': epochs,
            'history': training_history
        }

        return model, training_info
