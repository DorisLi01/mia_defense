# 扩散模型成员推断攻击与防御实验框架

完整的DDPM成员推断攻击(MIA)与防御实验框架，支持多种攻击和防御方法。

## 项目结构

```
mia_diffusion_framework/
├── models/
│   └── ddpm.py                 # DDPM模型实现
├── attacks/
│   ├── pia.py                  # PIA攻击
│   └── secmi.py                # SecMI攻击
├── defenses/
│   ├── dnpd.py                 # 动态噪声扰动防御
│   ├── tcd.py                  # 时间步混淆防御
│   ├── nme.py                  # 噪声记忆擦除
│   ├── fdni.py                 # 频域噪声注入
│   └── edf.py                  # 集成防御框架
├── data/
│   └── dataloader.py           # 数据加载
├── evaluation/
│   ├── fid.py                  # FID计算
│   ├── is_score.py             # IS计算
│   └── metrics.py              # 其他指标
├── utils/
│   ├── logger.py               # 日志记录
│   └── visualization.py        # 可视化
├── config/
│   └── config.yaml             # 配置文件
├── main.py                     # 主入口
└── requirements.txt            # 依赖
```

## 安装

```bash
pip install -r requirements.txt
```

## 使用方法

### PIA攻击实验

```bash
# 无防御
python main.py --attack=True --attack-type=pia --defense=False --data=CIFAR10 --model=DDPM

# 使用DNPD防御
python main.py --attack=True --attack-type=pia --defense=True --defense-type=DNPD --data=CIFAR10 --model=DDPM

# 使用TCD防御
python main.py --attack=True --attack-type=pia --defense=True --defense-type=TCD --data=CIFAR10 --model=DDPM

# 使用NME防御
python main.py --attack=True --attack-type=pia --defense=True --defense-type=NME --data=CIFAR10 --model=DDPM

# 使用FDNI防御
python main.py --attack=True --attack-type=pia --defense=True --defense-type=FDNI --data=CIFAR10 --model=DDPM

# 使用EDF防御
python main.py --attack=True --attack-type=pia --defense=True --defense-type=EDF --data=CIFAR10 --model=DDPM
```

### SecMI攻击实验

```bash
# 无防御
python main.py --attack=True --attack-type=secmi --defense=False --data=CIFAR10 --model=DDPM

# 使用各种防御（同上）
python main.py --attack=True --attack-type=secmi --defense=True --defense-type=DNPD --data=CIFAR10 --model=DDPM
```

## 实验配置

- **训练步数**: 100,000步
- **生成频率**: 每1,000步生成一次图片
- **去噪步数**: 200步
- **FID样本数**: 256个
- **目标指标**:
  - FID ≈ 5 (尽可能接近1)
  - Attack Acc (无防御) > 0.73
  - Attack Acc (有防御) → 0.5

## 输出结果

结果保存在 `results/` 目录下：

```
results/
└── CIFAR10_DDPM_pia_nodefense_20260529_143022/
    ├── log.csv                 # 训练日志
    ├── generated_images/       # 生成的图片
    │   ├── step_1000.png
    │   ├── step_2000.png
    │   └── ...
    └── checkpoints/            # 模型检查点
```

## 评估指标

- **FID**: Fréchet Inception Distance
- **IS**: Inception Score
- **CLIP Score**: 图文匹配度
- **Attack Acc**: 攻击准确率
- **TPR@FPR=0.01**: 假阳性率0.01时的真阳性率
- **TPR@FPR=0.1**: 假阳性率0.1时的真阳性率
- **AUC**: ROC曲线下面积
