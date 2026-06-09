import torch
import numpy as np
from evaluation.metrics import calculate_metrics
from utils.logger import ExperimentLogger
from models.target_model import create_model

class ExperimentRunner:
    """实验运行器"""

    def __init__(self, config):
        self.config = config
        self.logger = ExperimentLogger(config['output_dir'])
        self.device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
        self._set_seed(config['seed'])

    def _set_seed(self, seed):
        """设置随机种子以保证可复现性"""
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

    def run_experiment(self, defense, attack, data, model_config):
        """
        运行单个实验

        Args:
            defense: 防御方法实例
            attack: 攻击方法实例
            data: 数据字典 {train, val, test, shadow, train_test}
            model_config: 模型配置

        Returns:
            result: 实验结果字典
        """
        print(f"\n{'='*60}")
        print(f"实验: {defense.get_name()} vs {attack.get_name()}")
        print(f"{'='*60}")

        # 1. 使用防御方法训练目标模型
        print("\n步骤 1: 训练目标模型...")
        model = create_model(model_config)
        trained_model, train_info = defense.apply(
            model=model,
            train_loader=data['train'],
            val_loader=data['val']
        )

        # 将模型移到正确的设备
        trained_model = trained_model.to(self.device)

        # 2. 设置攻击的目标模型
        attack.target_model = trained_model

        # 3. 训练攻击模型（如果需要）
        print("\n步骤 2: 训练攻击模型...")
        attack.train(shadow_data=data.get('shadow'))

        # 4. 执行成员推断攻击
        print("\n步骤 3: 执行成员推断...")
        member_preds, member_conf = attack.infer(
            data['train_test']['data'],
            data['train_test']['labels']
        )

        # 5. 计算评估指标
        print("\n步骤 4: 计算评估指标...")
        metrics = calculate_metrics(
            predictions=member_preds,
            ground_truth=data['train_test']['membership'].numpy(),
            confidence=member_conf
        )

        # 6. 记录结果
        result = {
            'defense': defense.get_name(),
            'attack': attack.get_name(),
            'metrics': metrics,
            'train_info': train_info,
            'config': self.config
        }
        self.logger.log_result(result)

        self._print_results(metrics)
        return result

    def run_comparison(self, defenses, attacks, data, model_config):
        """
        运行对比实验

        Args:
            defenses: 防御方法列表
            attacks: 攻击方法列表
            data: 数据字典
            model_config: 模型配置

        Returns:
            results: 所有实验结果列表
        """
        results = []
        total_experiments = len(defenses) * len(attacks)
        current = 0

        for defense in defenses:
            for attack in attacks:
                current += 1
                print(f"\n\n{'#'*60}")
                print(f"进度: {current}/{total_experiments}")
                print(f"{'#'*60}")

                result = self.run_experiment(defense, attack, data, model_config)
                results.append(result)

        # 生成对比报告
        print("\n\n" + "="*60)
        print("生成对比报告...")
        print("="*60)
        self.logger.generate_comparison_report(results)

        return results

    def _print_results(self, metrics):
        """打印实验结果"""
        print(f"\n{'='*60}")
        print("实验结果:")
        print(f"{'='*60}")
        print(f"  准确率 (Accuracy):        {metrics['accuracy']:.4f}")
        print(f"  精确率 (Precision):       {metrics['precision']:.4f}")
        print(f"  召回率 (Recall):          {metrics['recall']:.4f}")
        print(f"  F1分数 (F1-Score):        {metrics['f1']:.4f}")
        print(f"  AUC:                      {metrics['auc']:.4f}")
        print(f"  TPR@FPR=0.01:             {metrics['tpr_at_fpr_0.01']:.4f}")
        print(f"  TPR@FPR=0.1:              {metrics['tpr_at_fpr_0.1']:.4f}")
        print(f"  优势 (Advantage):         {metrics['advantage']:.4f}")
        print(f"{'='*60}")
