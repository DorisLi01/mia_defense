# 成员推断攻击实验框架

这是一个用于研究成员推断攻击（Membership Inference Attack, MIA）和防御方法的实验框架。

## 目录结构

```
mia_framework/
├── attacks/              # 攻击方法
│   ├── base_attack.py           # 攻击基类
│   ├── threshold_attack.py      # 阈值攻击
│   ├── shadow_model_attack.py   # 影子模型攻击
│   └── metric_based_attack.py   # 基于度量的攻击
├── defenses/             # 防御方法
│   ├── base_defense.py          # 防御基类
│   └── baseline.py              # 基线防御（无防御）
├── data/                 # 数据加载
│   └── data_loader.py           # 数据加载器
├── models/               # 模型定义
│   └── target_model.py          # 目标模型
├── evaluation/           # 评估指标
│   └── metrics.py               # 评估指标计算
├── experiments/          # 实验运行
│   └── runner.py                # 实验运行器
├── utils/                # 工具类
│   └── logger.py                # 日志记录器
├── config/               # 配置文件
│   └── experiment_config.yaml   # 实验配置
├── main.py               # 主入口
└── requirements.txt      # 依赖包
```

## 安装

```bash
# 安装依赖
pip install -r requirements.txt
```

## 快速开始

```bash
# 运行实验
python main.py

# 指定数据集
python main.py --dataset cifar10

# 指定设备
python main.py --device cuda
```

## 已实现的攻击方法

1. **ThresholdAttack**: 基于阈值的攻击，如果模型对样本的预测置信度高于阈值，则判断为成员
2. **MetricBasedAttack**: 基于度量的攻击，支持多种度量方式（置信度、熵、修正熵）
3. **ShadowModelAttack**: 基于影子模型的攻击，训练多个影子模型来学习成员特征

## 添加新的防御方法

1. 在 `defenses/` 目录下创建新文件，例如 `your_defense.py`
2. 继承 `BaseDefense` 类并实现 `apply()` 方法
3. 在 `main.py` 中导入并添加到 `defenses` 列表

示例:

```python
# defenses/your_defense.py
from defenses.base_defense import BaseDefense

class YourDefense(BaseDefense):
    def apply(self, model, train_loader, val_loader):
        # 实现你的防御训练逻辑
        # ...
        return model, training_info
```

```python
# main.py
from defenses import YourDefense

defenses = [
    BaselineDefense(config['defenses']['baseline']),
    YourDefense(config['defenses']['your_defense']),
]
```

## 配置文件

在 `config/experiment_config.yaml` 中可以配置:
- 数据集参数（数据集类型、大小、批次大小等）
- 模型参数（架构、类别数等）
- 防御方法参数
- 攻击方法参数
- 实验参数（随机种子、输出目录等）

## 评估指标

框架会自动计算以下指标:
- **Accuracy**: 攻击准确率
- **Precision**: 精确率
- **Recall**: 召回率
- **F1-Score**: F1分数
- **AUC**: ROC曲线下面积
- **TPR@FPR=0.01**: 假阳性率为0.01时的真阳性率
- **Advantage**: 攻击准确率与随机猜测的差距

## 实验结果

实验结果会保存在 `results/` 目录下，包括:
- JSON格式的详细结果
- CSV格式的对比表格
- 热力图可视化

## 支持的数据集

- CIFAR-10
- CIFAR-100
- MNIST

## 注意事项

- ShadowModelAttack 训练时间较长，建议在GPU上运行
- 首次运行会自动下载数据集
- 实验结果会自动保存，每次运行会创建新的时间戳目录
