import os
import json
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

class ExperimentLogger:
    """实验日志记录器"""

    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.exp_dir = os.path.join(output_dir, self.timestamp)
        os.makedirs(self.exp_dir, exist_ok=True)

        self.results = []
        print(f"实验结果将保存到: {self.exp_dir}")

    def log_result(self, result):
        """记录单个实验结果"""
        self.results.append(result)

        # 保存为JSON
        result_file = os.path.join(
            self.exp_dir,
            f"{result['defense']}_{result['attack']}.json"
        )
        with open(result_file, 'w') as f:
            json.dump(result, f, indent=2, default=str)

    def generate_comparison_report(self, results):
        """生成对比报告"""
        print("\n" + "="*80)
        print("实验对比报告")
        print("="*80)

        # 创建DataFrame
        data = []
        for r in results:
            row = {
                '防御方法': r['defense'],
                '攻击方法': r['attack'],
                '准确率': r['metrics']['accuracy'],
                '精确率': r['metrics']['precision'],
                '召回率': r['metrics']['recall'],
                'F1分数': r['metrics']['f1'],
                'AUC': r['metrics']['auc'],
                'TPR@FPR=0.01': r['metrics']['tpr_at_fpr_0.01']
            }
            data.append(row)

        df = pd.DataFrame(data)

        # 打印表格
        print("\n", df.to_string(index=False))

        # 保存CSV
        csv_file = os.path.join(self.exp_dir, "comparison_results.csv")
        df.to_csv(csv_file, index=False)
        print(f"\n结果已保存到: {csv_file}")

        # 生成可视化
        self._plot_comparison(df)

    def _plot_comparison(self, df):
        """生成对比图表"""
        metrics = ['准确率', 'AUC', 'F1分数', 'TPR@FPR=0.01']

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()

        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            pivot_df = df.pivot(index='防御方法', columns='攻击方法', values=metric)

            sns.heatmap(pivot_df, annot=True, fmt='.4f', cmap='RdYlGn_r',
                       ax=ax, vmin=0, vmax=1, cbar_kws={'label': metric})
            ax.set_title(f'{metric} 对比', fontsize=12, fontweight='bold')
            ax.set_xlabel('攻击方法', fontsize=10)
            ax.set_ylabel('防御方法', fontsize=10)

        plt.tight_layout()
        plot_file = os.path.join(self.exp_dir, "comparison_heatmap.png")
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"可视化图表已保存到: {plot_file}")
        plt.close()
