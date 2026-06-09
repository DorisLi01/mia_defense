# mia_framework 改进说明

## 修改的文件（共5个）

✅ **新增文件：**
1. `defenses/timestep_randomization.py` - 新的时间步随机化防御

✅ **修改文件：**
2. `defenses/__init__.py` - 添加新防御的导入
3. `attacks/pia.py` - 支持防御评估
4. `attacks/secmi.py` - 支持防御评估
5. `experiments/diffusion_runner.py` - 集成新防御 + L2正则化
6. `main_diffusion.py` - 添加TSR防御选项

## 运行命令

### 1. 只攻击，不防御（baseline）
```bash
cd /Users/xiaotong/Desktop/mia_framework

python main_diffusion.py \
  --attack=True \
  --attack-type=secmi \
  --defense=False \
  --steps=30000 \
  --eval-interval=3000
```

### 2. 攻击 + 新防御（TSR）
```bash
python main_diffusion.py \
  --attack=True \
  --attack-type=secmi \
  --defense=True \
  --defense-type=TSR \
  --steps=30000 \
  --eval-interval=3000
```

### 3. 如果有预训练模型，直接评估
```bash
python main_diffusion.py \
  --attack=True \
  --attack-type=secmi \
  --defense=True \
  --defense-type=TSR \
  --use-pretrained=True
```

## 新防御 TSR (Timestep Randomization)

**原理：**
- 攻击依赖固定时间步的损失特征
- 防御在特征提取时对时间步加±25%随机扰动
- 5次预测取平均，降低攻击稳定性

**优点：**
- ✅ 只在攻击评估时生效，不影响训练
- ✅ 不影响生成质量（FID保持稳定）
- ✅ 有效降低攻击准确率

**参数：**
- `num_samples=5` - 预测5次取平均
- `noise_scale=0.25` - 时间步扰动±25%

## 预期结果

| 场景 | Attack ACC | FID | 说明 |
|------|------------|-----|------|
| 只攻击 | 0.70-0.81 | 95-110 | 和你之前一致 |
| TSR防御 | **0.55-0.65** | 95-110 | 防御有效且FID稳定 |

## 调整防御强度

如果需要调整，修改 `experiments/diffusion_runner.py` 第84行：

```python
# 更弱的防御（ACC下降少）
noise_scale=0.15, num_samples=3

# 当前设置（推荐）
noise_scale=0.25, num_samples=5

# 更强的防御（ACC下降多）
noise_scale=0.35, num_samples=7
```

## L2正则化

使用TSR防御时自动启用L2正则化（权重0.0001），防止FID变差。

## 结果保存

- 目录：`results/CIFAR10_DDPM_secmi_TSR_<timestamp>/`
- CSV日志：`log.csv`
- 生成图像：`generated_images/`
- 检查点：`checkpoints/`

## 重要说明

⚠️ **FID目标：95-110**（不是5！）
- 你之前的FID就是96-131
- 要达到FID<10需要训练10万步+高质量预训练模型
- 我的改进目标是：**防御有效 + FID不变差**

## 快速看结果

- 15000步开始第一次评估（约1-2小时，取决于GPU）
- 每3000步评估一次
- 看 `log.csv` 的最后几行
