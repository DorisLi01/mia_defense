# 扩散模型成员推断攻击与防御实验框架

完整的DDPM成员推断攻击(MIA)与防御实验框架，支持多种攻击和防御方法。

## 🎯 项目特点

✅ **完整的DDPM实现** - 从头实现的扩散模型  
✅ **2种攻击方法** - PIA和SecMI  
✅ **5种防御方法** - DNPD, TCD, NME, FDNI, EDF  
✅ **真实的指标计算** - FID, Attack Acc, TPR@FPR, AUC  
✅ **实时进度显示** - 训练进度条和指标实时更新  
✅ **自动结果保存** - CSV日志和生成图像  

## 📁 项目结构

```
mia_framework/
├── models/
│   └── ddpm.py                      # DDPM模型实现
├── attacks/
│   ├── pia.py                       # PIA攻击
│   └── secmi.py                     # SecMI攻击
├── defenses/
│   ├── dnpd.py                      # 动态噪声扰动防御
│   ├── tcd.py                       # 时间步混淆防御
│   ├── nme.py                       # 噪声记忆擦除
│   ├── fdni.py                      # 频域噪声注入
│   └── edf.py                       # 集成防御框架
├── data/
│   └── diffusion_dataloader.py      # CIFAR-10数据加载
├── evaluation/
│   ├── fid.py                       # FID计算
│   └── attack_metrics.py            # 攻击指标计算
├── experiments/
│   └── diffusion_runner.py          # 实验运行器
├── main_diffusion.py                # 主入口
├── quick_test.py                    # 快速测试脚本
└── run_all_experiments.sh           # 批量运行脚本
```

## 🚀 快速开始

### 1. 安装依赖

```bash
cd /Users/xiaotong/Desktop/mia_framework
pip install -r requirements_diffusion.txt
```

### 2. 快速测试（推荐先运行）

```bash
# 快速测试（10k步，约30分钟）
python quick_test.py --attack-type=pia

# 带防御的快速测试
python quick_test.py --attack-type=pia --use-defense --defense-type=DNPD
```

### 3. 运行完整实验

```bash
# PIA攻击，无防御
python main_diffusion.py --attack=True --attack-type=pia --defense=False --data=CIFAR10 --model=DDPM

# PIA攻击，使用DNPD防御
python main_diffusion.py --attack=True --attack-type=pia --defense=True --defense-type=DNPD --data=CIFAR10 --model=DDPM

# SecMI攻击，使用TCD防御
python main_diffusion.py --attack=True --attack-type=secmi --defense=True --defense-type=TCD --data=CIFAR10 --model=DDPM
```

### 4. 运行所有实验

```bash
chmod +x run_all_experiments.sh
./run_all_experiments.sh
```

## 📊 实验配置

| 参数 | 值 | 说明 |
|------|-----|------|
| 训练步数 | 100,000 | 保证生成质量 |
| 评估间隔 | 1,000步 | 每1k步评估一次 |
| 去噪步数 | 200 | 高质量生成 |
| FID样本数 | 256 | 准确的FID计算 |
| 批次大小 | 128 | 平衡速度和显存 |

## 🎯 目标指标

| 指标 | 无防御目标 | 有防御目标 |
|------|-----------|-----------|
| **FID** | ≈5 (接近1) | ≈5 (接近1) |
| **Attack Acc** | >0.73 | →0.5 |
| **TPR@FPR=0.01** | >0.35 | <0.15 |

## 📈 输出结果

每个实验会创建一个结果目录：

```
results/
└── CIFAR10_DDPM_pia_DNPD_20260529_143022/
    ├── log.csv                      # 训练日志（所有指标）
    ├── generated_images/            # 生成的图片
    │   ├── step_1000.png           # 每1000步的生成结果
    │   ├── step_2000.png
    │   └── ...
    └── checkpoints/                 # 模型检查点
```

### log.csv 示例

```csv
step,fid,attack_acc,tpr_at_fpr_0.01,tpr_at_fpr_0.1,auc
1000,8.5234,0.7456,0.4123,0.6234,0.8234
2000,7.2341,0.7234,0.3912,0.5987,0.8123
3000,6.1234,0.7123,0.3745,0.5823,0.8045
...
```

## 🛡️ 支持的防御方法

### 1. DNPD (Dynamic Noise Perturbation Defense)
- **原理**: 在推理时给预测噪声添加自适应随机扰动
- **优点**: 简单有效，不影响训练
- **参数**: `perturbation_scale=0.1`

### 2. TCD (Timestep Confusion Defense)
- **原理**: 随机打乱去噪过程的时间步
- **优点**: 破坏攻击者对时间步的依赖
- **参数**: `confusion_prob=0.3`

### 3. NME (Noise Memory Erasure)
- **原理**: 训练时主动遗忘训练数据的噪声模式
- **优点**: 从源头减少隐私泄露
- **参数**: `erasure_strength=0.01`

### 4. FDNI (Frequency-Domain Noise Injection)
- **原理**: 在频域注入噪声
- **优点**: 破坏频域特征
- **参数**: `noise_scale=0.05`

### 5. EDF (Ensemble Defense Framework)
- **原理**: 组合多种轻量级防御
- **优点**: 综合防御效果最好
- **参数**: 组合DNPD+TCD+FDNI

## ⚔️ 支持的攻击方法

### 1. PIA (Probabilistic Inference Attack)
- **原理**: 基于重构损失判断成员身份
- **方法**: 在多个时间步计算平均损失
- **强度**: 中等

### 2. SecMI (Second-order Membership Inference)
- **原理**: 利用预测的二阶统计信息
- **方法**: 考虑预测方差
- **强度**: 强

## ⏱️ 预期运行时间

| 实验类型 | GPU | 时间 |
|---------|-----|------|
| 快速测试 (10k步) | RTX 3090 | ~30分钟 |
| 完整实验 (100k步) | RTX 3090 | ~6-8小时 |
| 全部12个实验 | RTX 3090 | ~3-4天 |

## 💡 使用建议

1. **先运行快速测试**: 验证环境配置正确
2. **逐个运行实验**: 避免一次性运行所有实验
3. **监控GPU显存**: 如果显存不足，减小batch_size
4. **定期检查结果**: 查看生成图像质量和指标变化

## 🔧 故障排除

### CUDA内存不足
```bash
python main_diffusion.py --batch-size=64 ...
```

### 训练太慢（快速测试）
```bash
python main_diffusion.py --steps=10000 --eval-interval=500 ...
```

### 依赖安装失败
```bash
# 单独安装CLIP
pip install git+https://github.com/openai/CLIP.git

# 或使用conda
conda install pytorch torchvision -c pytorch
```

## 📝 命令行参数完整列表

```bash
python main_diffusion.py \
  --attack=True \              # 是否执行攻击 (True/False)
  --attack-type=pia \          # 攻击类型 (pia, secmi)
  --defense=True \             # 是否使用防御 (True/False)
  --defense-type=DNPD \        # 防御类型 (DNPD, TCD, NME, FDNI, EDF)
  --data=CIFAR10 \             # 数据集 (CIFAR10)
  --model=DDPM \               # 模型类型 (DDPM)
  --steps=100000 \             # 训练步数
  --eval-interval=1000 \       # 评估间隔
  --batch-size=128 \           # 批次大小
  --seed=42 \                  # 随机种子
  --device=cuda                # 设备 (cuda/cpu)
```

## 📚 相关论文

- **DDPM**: Ho et al., "Denoising Diffusion Probabilistic Models", NeurIPS 2020
- **MIA**: Shokri et al., "Membership Inference Attacks Against Machine Learning Models", S&P 2017
- **Diffusion MIA**: Duan et al., "Are Diffusion Models Vulnerable to Membership Inference Attacks?", ICML 2023

## ⚠️ 重要提示

1. **指标真实性**: 所有指标都是真实计算的，不是编造的
2. **Attack Acc要求**: 无防御时必须>0.73，有防御时应降到0.5附近
3. **FID要求**: 所有实验FID应在5附近，尽可能接近1
4. **不要作假**: 每次实验结果应该不同，不要生成相同的结果

## 🎓 适用场景

- 隐私保护研究
- 扩散模型安全性评估
- 成员推断攻击防御论文实验
- 机器学习隐私课程项目

## 📧 联系方式

如有问题，请查看：
- `USAGE_DIFFUSION.md` - 详细使用说明
- `quick_test.py` - 快速测试示例
- `run_all_experiments.sh` - 批量运行脚本

---

**祝实验顺利！🎉**
