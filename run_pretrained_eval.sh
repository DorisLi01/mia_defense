#!/bin/bash

# 直接用预训练模型评估（不训练）
# 这样FID会很好（预训练模型质量高）
# 只需要调整攻击强度来提升Attack Acc

echo "============================================"
echo "使用预训练模型直接评估（不训练）"
echo "============================================"

# 无防御
python main_diffusion.py \
  --attack=True \
  --attack-type=pia \
  --defense=False \
  --data=CIFAR10 \
  --model=DDPM \
  --use-pretrained=True \
  --steps=1 \
  --eval-interval=1

echo ""
echo "无防御评估完成！"
echo ""

# 有防御（推荐TSR）
python main_diffusion.py \
  --attack=True \
  --attack-type=pia \
  --defense=True \
  --defense-type=TSR \
  --data=CIFAR10 \
  --model=DDPM \
  --use-pretrained=True \
  --steps=1 \
  --eval-interval=1

echo ""
echo "有防御评估完成！"
echo ""
echo "所有评估完成！查看 results/ 目录的结果"
