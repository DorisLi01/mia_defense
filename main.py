#!/usr/bin/env python3
"""
成员推断攻击实验框架 - 主入口

使用方法:
    python main.py
"""

import yaml
import argparse
from data import load_data
from attacks import ThresholdAttack, ShadowModelAttack, MetricBasedAttack
from defenses import BaselineDefense
from experiments import ExperimentRunner

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='成员推断攻击实验框架')
    parser.add_argument('--config', type=str, default='config/experiment_config.yaml',
                       help='配置文件路径')
    parser.add_argument('--dataset', type=str, default=None,
                       help='数据集名称 (覆盖配置文件)')
    parser.add_argument('--device', type=str, default=None,
                       help='设备 (cuda/cpu, 覆盖配置文件)')
    return parser.parse_args()

def main():
    """主函数"""
    # 解析参数
    args = parse_args()

    # 加载配置
    print("="*60)
    print("成员推断攻击实验框架")
    print("="*60)
    print(f"\n加载配置文件: {args.config}")

    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 命令行参数覆盖配置文件
    if args.dataset:
        config['data']['dataset'] = args.dataset
    if args.device:
        config['experiment']['device'] = args.device

    print(f"数据集: {config['data']['dataset']}")
    print(f"设备: {config['experiment']['device']}")

    # 加载数据
    print("\n" + "="*60)
    print("加载数据...")
    print("="*60)
    data = load_data(config['data'])
    print(f"训练集大小: {config['data']['train_size']}")
    print(f"测试集大小: {config['data']['test_size']}")
    print(f"影子集大小: {config['data']['shadow_size']}")
    print(f"类别数量: {data['num_classes']}")

    # 更新模型配置
    config['model']['num_classes'] = data['num_classes']

    # 定义防御方法
    print("\n" + "="*60)
    print("初始化防御方法...")
    print("="*60)
    defenses = [
        BaselineDefense(config['defenses']['baseline']),
        # 在这里添加更多防御方法
        # YourDefense(config['defenses']['your_defense']),
    ]
    for defense in defenses:
        print(f"  - {defense.get_name()}")

    # 定义攻击方法
    print("\n" + "="*60)
    print("初始化攻击方法...")
    print("="*60)
    attacks = [
        ThresholdAttack(target_model=None, config=config['attacks']['threshold']),
        MetricBasedAttack(target_model=None, config=config['attacks']['metric_based']),
        # ShadowModelAttack(target_model=None, config=config['attacks']['shadow_model']),
        # 注意: ShadowModelAttack 训练时间较长，可以根据需要启用
    ]
    for attack in attacks:
        print(f"  - {attack.get_name()}")

    # 运行实验
    print("\n" + "="*60)
    print("开始实验...")
    print("="*60)
    runner = ExperimentRunner(config['experiment'])
    results = runner.run_comparison(defenses, attacks, data, config['model'])

    print("\n" + "="*60)
    print("实验完成！")
    print("="*60)
    print(f"结果已保存到: {config['experiment']['output_dir']}")
    print("\n提示: 你可以在 defenses/ 目录下添加新的防御方法")
    print("      然后在 main.py 中导入并添加到 defenses 列表中")

if __name__ == '__main__':
    main()
