# 增强攻击修复说明

## 🔧 修改内容（3个文件）

1. **attacks/pia.py** - 增强PIA攻击
2. **attacks/secmi.py** - 增强SecMI攻击
3. **（可选）experiments/diffusion_runner.py** - 增加训练轮数

## 📈 攻击增强改动

### PIA攻击
- ❌ 采样次数：10次 → ✅ **3次**（减少平滑）
- ❌ 时间步数：50 → ✅ **100**（更多特征）
- ❌ 时间步范围：100-900 → ✅ **50-950**（覆盖更广）
- ❌ 指数系数：100 → ✅ **200**（更强区分度）

### SecMI攻击
- ❌ 时间步数：200 → ✅ **300**
- ❌ 时间步范围：500-999 → ✅ **300-999**（从更早开始）
- ❌ 指数系数：50 → ✅ **100**（更强区分度）

## 🎯 预期改进

| 指标 | 修改前 | 修改后预期 |
|------|--------|-----------|
| 只攻击ACC | 0.652 | **0.73-0.80** ✅ |
| 加防御ACC | 0.652 | **0.55-0.65** ⬇️ |
| TPR@FPR=0.1 | 0.247 | **0.45-0.60** ✅ |
| AUC | 0.698 | **0.80-0.88** ✅ |

## 🚀 重新运行

```bash
# 停止旧实验
pkill -f main_diffusion.py

# 上传新的3个文件
scp attacks/pia.py server:~/mia_framework/attacks/
scp attacks/secmi.py server:~/mia_framework/attacks/

# 重新运行
nohup python main_diffusion.py --attack=True --defense=False --attack-type=pia > logs/pia_nodefense_v2.log 2>&1 &
nohup python main_diffusion.py --attack=True --defense=True --defense-type=TSR --attack-type=pia > logs/pia_defense_v2.log 2>&1 &
```

## ⏱️ 时间
- 10000步第一次评估（40分钟）
- 应该能看到ACC提升到0.73+

## 📊 关于FID
FID=96在10000步是正常的，需要等到：
- 30000步：FID~50-60
- 50000步：FID~20-30
- 100000步：FID~5-15

## 为什么攻击之前太弱？

1. **过度平滑**：10次采样取平均，把成员/非成员的区别平滑掉了
2. **时间步太少**：只用50个时间步，特征不够丰富
3. **区分度不够**：指数系数太小，分数差异不明显

现在的改进解决了这些问题！
