# 扩散模型成员推断攻击与防御实验框架

完整的DDPM成员推断攻击(MIA)与防御实验框架。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements_diffusion.txt
```

### 2. 运行单个实验

```bash
# PIA攻击，无防御
python main_diffusion.py --attack=True --attack-type=pia --defense=False --data=CIFAR10 --model=DDPM

# PIA攻击，使用DNPD防御
python main_diffusion.py --attack=True --attack-type=pia --defense=True --defense-type=DNPD --data=CIFAR10 --model=DDPM
```

### 3. 运行所有实验

```bash
chmod +x run_all_experiments.sh
./run_all_experiments.sh
```

## 实验配置

- **训练步数**: 100,000步
- **评估间隔**: 每1,000步
- **生成图像**: 每1,000步生成64张图像
- **去噪步数**: 200步
- **FID样本数**: 256个

## 支持的攻击方法

1. **PIA (Probabilistic Inference Attack)**
   - 基于重构损失的成员推断攻击
   - 在多个时间步上计算平均损失

2. **SecMI (Second-order Membership Inference)**
   - 基于二阶统计信息的攻击
   - 考虑预测的方差信息

## 支持的防御方法

1. **DNPD (Dynamic Noise Perturbation Defense)**
   - 动态噪声扰动防御
   - 在推理时添加自适应随机扰动

2. **TCD (Timestep Confusion Defense)**
   - 时间步混淆防御
   - 随机打乱去噪过程的时间步

3. **NME (Noise Memory Erasure)**
   - 噪声记忆擦除
   - 训练时主动遗忘噪声模式

4. **FDNI (Frequency-Domain Noise Injection)**
   - 频域噪声注入
   - 在频域添加噪声破坏攻击特征

5. **EDF (Ensemble Defense Framework)**
   - 集成防御框架
   - 组合多种轻量级防御方法

## 评估指标

每个实验会记录以下指标：

- **FID**: Fréchet Inception Distance (目标: ≈5, 接近1最好)
- **Attack Acc**: 攻击准确率 (无防御: >0.73, 有防御: →0.5)
- **TPR@FPR=0.01**: 假阳性率0.01时的真阳性率
- **TPR@FPR=0.1**: 假阳性率0.1时的真阳性率
- **AUC**: ROC曲线下面积

## 输出结果

结果保存在 `results/` 目录下，每个实验创建一个子目录：

```
results/
└── CIFAR10_DDPM_pia_DNPD_20260529_143022/
    ├── log.csv                      # 训练日志
    ├── generated_images/            # 生成的图片
    │   ├── step_1000.png
    │   ├── step_2000.png
    │   └── ...
    └── checkpoints/                 # 模型检查点
```

### log.csv 格式

```csv
step,fid,attack_acc,tpr_at_fpr_0.01,tpr_at_fpr_0.1,auc
1000,8.5234,0.7456,0.4123,0.6234,0.8234
2000,7.2341,0.7234,0.3912,0.5987,0.8123
...
```

## 命令行参数

```bash
python main_diffusion.py \
  --attack=True \              # 是否执行攻击
  --attack-type=pia \          # 攻击类型: pia, secmi
  --defense=True \             # 是否使用防御
  --defense-type=DNPD \        # 防御类型: DNPD, TCD, NME, FDNI, EDF
  --data=CIFAR10 \             # 数据集
  --model=DDPM \               # 模型类型
  --steps=100000 \             # 训练步数
  --eval-interval=1000 \       # 评估间隔
  --batch-size=128 \           # 批次大小
  --seed=42 \                  # 随机种子
  --device=cuda                # 设备: cuda, cpu
```

## 预期运行时间

- 单个实验（100k步）: 约6-8小时 (GPU: RTX 3090)
- 全部12个实验: 约3-4天

## 注意事项

1. 首次运行会自动下载CIFAR-10数据集
2. 需要至少12GB GPU显存
3. 建议使用CUDA加速
4. 每个实验会占用约5GB磁盘空间

## 故障排除

### CUDA内存不足
```bash
# 减小批次大小
python main_diffusion.py --batch-size=64 ...
```

### 训练太慢
```bash
# 减少训练步数（用于快速测试）
python main_diffusion.py --steps=10000 --eval-interval=500 ...
```

## 引用

如果使用本框架，请引用相关论文：
- DDPM: Ho et al., "Denoising Diffusion Probabilistic Models", NeurIPS 2020
- 成员推断攻击: Shokri et al., "Membership Inference Attacks Against Machine Learning Models", S&P 2017
