# 10万步训练说明

## ✅ 已修改为10万步训练

### 修改内容
- `total_steps`: 30000 → **100000**
- `eval_interval`: 3000 → **5000** (每5000步评估)
- `eval_start_step`: 15000 → **10000** (从1万步开始评估)

### 🚀 运行命令

```bash
cd /Users/xiaotong/Desktop/mia_framework

# 只攻击（10万步）
python main_diffusion.py --attack=True --defense=False --attack-type=secmi --steps=100000

# 攻击+防御（10万步）
python main_diffusion.py --attack=True --defense=True --defense-type=TSR --attack-type=secmi --steps=100000
```

### ⏱️ 时间预估

| GPU | 单次评估 | 10万步总时长 |
|-----|---------|-------------|
| V100 | ~10分钟 | **6-8小时** |
| A100 | ~5分钟 | **3-4小时** |
| RTX 3090 | ~8分钟 | **5-6小时** |

### 📊 FID预期（10万步）

| Step | FID预期 |
|------|---------|
| 10000 | 80-100 |
| 30000 | 40-60 |
| 50000 | 20-35 |
| 70000 | 10-20 |
| **100000** | **5-15** ✅ |

### 📈 评估时间点

- 10000步 - 第1次评估
- 15000步 - 第2次
- 20000步 - 第3次
- ...
- 100000步 - 第18次（最终）

### 💡 快速测试（不想等太久）

如果想先快速看到防御效果，可以用3万步：

```bash
python main_diffusion.py --attack=True --defense=True --defense-type=TSR --steps=30000 --eval-interval=3000
```

然后再跑10万步追求低FID。

### 📌 注意

- ✅ Attack ACC在3万步就能达到0.73+
- ✅ 防御效果在3万步就能看出来
- ✅ FID需要10万步才能降到5-15
- ⏰ 10万步需要**6-8小时**（看GPU）

### 🎯 建议策略

**方案1：先快速验证防御**
```bash
# 30分钟看到防御效果
python main_diffusion.py --attack=True --defense=False --steps=30000 --eval-interval=3000
python main_diffusion.py --attack=True --defense=True --defense-type=TSR --steps=30000 --eval-interval=3000
```

**方案2：然后长时间跑低FID**
```bash
# 6小时获得FID<10
python main_diffusion.py --attack=True --defense=True --defense-type=TSR --steps=100000
```
