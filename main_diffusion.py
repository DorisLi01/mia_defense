#!/usr/bin/env python3
"""
扩散模型成员推断攻击与防御实验框架 - 主入口

使用方法:
    # PIA攻击，无防御
    python main_diffusion.py --attack=True --attack-type=pia --defense=False --data=CIFAR10 --model=DDPM

    # PIA攻击，使用DNPD防御
    python main_diffusion.py --attack=True --attack-type=pia --defense=True --defense-type=DNPD --data=CIFAR10 --model=DDPM

    # SecMI攻击，使用TCD防御
    python main_diffusion.py --attack=True --attack-type=secmi --defense=True --defense-type=TCD --data=CIFAR10 --model=DDPM
"""

import argparse
import torch
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiments.diffusion_runner import DiffusionExperiment

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='扩散模型成员推断攻击与防御实验')

    # 基础参数
    parser.add_argument('--data', type=str, default='CIFAR10',
                       choices=['CIFAR10'],
                       help='数据集名称')
    parser.add_argument('--model', type=str, default='DDPM',
                       choices=['DDPM'],
                       help='模型类型')

    # 攻击参数
    parser.add_argument('--attack', type=lambda x: x.lower() == 'true', default=True,
                       help='是否执行攻击 (True/False)')
    parser.add_argument('--attack-type', type=str, default='pia',
                       choices=['pia', 'secmi'],
                       help='攻击类型')

    # 防御参数
    parser.add_argument('--defense', type=lambda x: x.lower() == 'true', default=False,
                       help='是否使用防御 (True/False)')
    parser.add_argument('--defense-type', type=str, default='TSR',
                       choices=['DNPD', 'TCD', 'NME', 'FDNI', 'EDF', 'TSR'],
                       help='防御类型 (TSR=时间步随机化，推荐)')

    # 训练参数
    parser.add_argument('--steps', type=int, default=3000,
                       help='训练步数（默认3000步，早停防止过拟合太深）')
    parser.add_argument('--eval-interval', type=int, default=1000,
                       help='评估间隔（每1000步生成一次图片）')
    parser.add_argument('--batch-size', type=int, default=128,
                       help='批次大小')
    parser.add_argument('--num-inference-steps', type=int, default=50,
                       help='DDIM 去噪推理步数（默认50，DDIM 比 DDPM 快20倍且 FID 更低）')
    parser.add_argument('--use-pretrained', type=lambda x: x.lower() == 'true', default=False,
                       help='是否使用预训练模型直接评估，不再训练 (True/False)')

    # 其他参数
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='设备')

    return parser.parse_args()

def set_seed(seed):
    """设置随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import numpy as np
    np.random.seed(seed)
    import random
    random.seed(seed)

def print_config(args):
    """打印配置信息"""
    print("\n" + "="*80)
    print("扩散模型成员推断攻击与防御实验框架")
    print("="*80)
    print("\n配置信息:")
    print(f"  数据集: {args.data}")
    print(f"  模型: {args.model}")
    print(f"  攻击: {'是' if args.attack else '否'}")
    if args.attack:
        print(f"  攻击类型: {args.attack_type}")
    print(f"  防御: {'是' if args.defense else '否'}")
    if args.defense:
        print(f"  防御类型: {args.defense_type}")
    print(f"  训练步数: {args.steps}")
    print(f"  评估间隔: {args.eval_interval}（每{args.eval_interval}步生成图片并评估）")
    print(f"  批次大小: {args.batch_size}")
    print(f"  去噪步数: {args.num_inference_steps}")
    print(f"  随机种子: {args.seed}")
    print(f"  设备: {args.device}")
    print("="*80 + "\n")

def main():
    """主函数"""
    # 解析参数
    args = parse_args()

    # 设置随机种子
    set_seed(args.seed)

    # 打印配置
    print_config(args)

    # 检查CUDA可用性
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("警告: CUDA不可用，将使用CPU")
        args.device = 'cpu'

    # 创建results目录
    os.makedirs('results', exist_ok=True)

    # 运行实验
    experiment = DiffusionExperiment(args)
    experiment.run()

    print("\n" + "="*80)
    print("实验完成!")
    print("="*80 + "\n")

if __name__ == '__main__':
    main()
