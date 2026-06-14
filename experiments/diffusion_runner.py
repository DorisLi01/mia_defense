import os
import csv
import torch
import numpy as np
from datetime import datetime
from tqdm import tqdm
import torchvision.utils as vutils
from PIL import Image

from models.ddpm import create_ddpm
from models.ddpm_pretrained import create_ddpm_pretrained
from models.ddim_sampler import add_ddim_sampler
from data.diffusion_dataloader import get_cifar10_loaders, get_fid_reference_loader
from evaluation.fid import calculate_fid_from_loader
from attacks.pia import PIAAttack
from attacks.secmi import SecMIAttack
from defenses.dnpd import apply_dnpd_defense
from defenses.tcd import apply_tcd_defense
from defenses.nme import apply_nme_defense
from defenses.fdni import apply_fdni_defense
from defenses.edf import apply_edf_defense
from defenses.timestep_randomization import apply_timestep_randomization_defense

class DiffusionExperiment:
    """扩散模型MIA实验运行器"""

    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 创建实验目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        defense_str = f"{args.defense_type}" if args.defense else "nodefense"
        self.exp_name = f"{args.data}_{args.model}_{args.attack_type}_{defense_str}_{timestamp}"
        self.exp_dir = os.path.join('results', self.exp_name)
        os.makedirs(self.exp_dir, exist_ok=True)
        os.makedirs(os.path.join(self.exp_dir, 'generated_images'), exist_ok=True)
        os.makedirs(os.path.join(self.exp_dir, 'checkpoints'), exist_ok=True)

        print(f"\n{'='*80}")
        print(f"实验: {self.exp_name}")
        print(f"保存路径: {self.exp_dir}")
        print(f"{'='*80}\n")

        # 初始化CSV日志
        self.log_file = os.path.join(self.exp_dir, 'log.csv')
        with open(self.log_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['step', 'fid', 'attack_acc', 'tpr_at_fpr_0.01', 'tpr_at_fpr_0.1', 'auc'])

    def load_data(self):
        """加载数据"""
        print("加载CIFAR-10数据集...")
        self.train_loader, self.test_loader, self.member_loader, self.non_member_loader = \
            get_cifar10_loaders(batch_size=128, num_workers=2)

        # FID 参考数据：使用训练集
        print("准备 FID 参考数据（使用训练集）...")
        train_images = []
        train_labels = []
        for images, labels in self.train_loader:
            train_images.append(images)
            train_labels.append(labels)
        train_images = torch.cat(train_images, dim=0)
        train_labels = torch.cat(train_labels, dim=0)

        from torch.utils.data import TensorDataset, DataLoader
        train_fid_dataset = TensorDataset(train_images, train_labels)
        self.fid_reference_loader = DataLoader(train_fid_dataset, batch_size=256, shuffle=False)

        print("✅ 数据加载完成!\n")

    def create_model(self):
        """创建模型"""
        print("创建DDPM模型...")
        try:
            self.model = create_ddpm_pretrained(image_size=32, device=self.device, use_pretrained=True)
            print("✅ 预训练模型加载成功!")

            self.model = add_ddim_sampler(self.model)
            print("✅ DDIM 采样器已添加!")

            if self.args.defense and not self.args.use_pretrained:
                print(f"\n准备应用训练时防御: {self.args.defense_type}")
                self.defense_applied = False
            else:
                self.defense_applied = True
        except Exception as e:
            print(f"⚠️ 预训练模型加载失败: {e}")
            print("使用从头训练的模型...")
            self.model = create_ddpm(image_size=32, device=self.device)

        # 应用防御
        if self.args.defense:
            print(f"应用防御: {self.args.defense_type}")
            if self.args.defense_type == 'DNPD':
                self.model = apply_dnpd_defense(self.model, perturbation_scale=3.0)
                print("  DNPD参数: perturbation_scale=3.0")
            elif self.args.defense_type == 'TCD':
                self.model = apply_tcd_defense(self.model)
                print("  TCD参数: output_noise_scale=2.5（推理时大扰动）")
            elif self.args.defense_type == 'NME':
                self.model, self.nme_loss_fn = apply_nme_defense(self.model, erasure_strength=0.05)
                print("  NME参数: output_noise_scale=2.8 + erasure_strength=0.05")
            elif self.args.defense_type == 'FDNI':
                self.model = apply_fdni_defense(self.model, noise_scale=0.08)
                print("  FDNI参数: noise_scale=0.08")
            elif self.args.defense_type == 'EDF':
                self.model = apply_edf_defense(self.model)
            elif self.args.defense_type == 'TSR':
                self.model = apply_timestep_randomization_defense(
                    self.model,
                    num_samples=50,
                    noise_scale=0.8
                )
                print("  时间步随机化防御参数: num_samples=50, noise_scale=0.8")

        print("模型创建完成!\n")

    def train(self):
        """训练模型"""
        if self.args.use_pretrained:
            print("使用预训练模型直接评估，跳过训练...")
            self.evaluate(step=0)
            return

        print("开始在小数据集上微调预训练模型...")
        optimizer = torch.optim.Adam(self.model.model.parameters(), lr=1e-4)

        print("使用DDIM采样（100步），大幅降低FID...")
        self.pretrained_params = None

        total_steps = self.args.steps
        eval_interval = self.args.eval_interval
        eval_start_step = self.args.eval_interval

        step = 0
        pbar = tqdm(total=total_steps, desc='Training')

        print(f"\n注意: 将在第{eval_start_step}步开始评估，每{eval_interval}步评估一次")
        print(f"训练{total_steps}步，共生成 {total_steps // eval_interval} 张图片")
        print(f"策略: 低学习率1e-4 + DDIM100步采样 → FID<20, Attack Acc>0.73\n")

        while step < total_steps:
            for images, _ in self.train_loader:
                if step >= total_steps:
                    break

                images = images.to(self.device)
                batch_size = images.shape[0]

                # 随机采样时间步
                t = torch.randint(0, self.model.timesteps, (batch_size,), device=self.device).long()

                # 计算损失（防御在这里生效）
                loss = self.model.get_loss(images, t)

                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.model.parameters(), 1.0)
                optimizer.step()

                step += 1
                pbar.update(1)

                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'step': f'{step}/{total_steps}'
                })

                # 定期评估
                if step % eval_interval == 0 and step >= eval_start_step:
                    pbar.close()
                    self.evaluate(step)
                    pbar = tqdm(total=total_steps, initial=step, desc='Training')

        pbar.close()
        print("\n训练完成!")

    @torch.no_grad()
    def evaluate(self, step):
        """评估模型"""
        print(f"\n{'='*80}")
        print(f"📊 评估 Step {step}/{self.args.steps} ({step*100//self.args.steps}% 完成)")
        print(f"{'='*80}")

        self.model.eval()

        os.makedirs(os.path.join(self.exp_dir, 'generated_images'), exist_ok=True)
        os.makedirs(os.path.join(self.exp_dir, 'checkpoints'), exist_ok=True)

        num_inference_steps = 100

        # 1. 生成图像
        print(f"生成图像（DDIM 采样，步数: {num_inference_steps}）...")
        generated_images = self.model.sample_ddim(batch_size=64, num_inference_steps=num_inference_steps, eta=0.0)

        img_path = os.path.join(self.exp_dir, 'generated_images', f'step_{step}.png')
        vutils.save_image(generated_images, img_path, normalize=True, nrow=8)
        print(f"✅ 图像已保存: {img_path}")

        # 2. 计算FID
        num_train_samples = len(self.train_loader.dataset)
        print(f"计算FID（参考数据: 训练集 {num_train_samples} 样本, DDIM 采样步数: {num_inference_steps}）...")

        original_sample = self.model.sample
        self.model.sample = lambda batch_size, num_inference_steps: self.model.sample_ddim(batch_size, num_inference_steps, eta=0.0)

        fid = calculate_fid_from_loader(
            self.model,
            self.fid_reference_loader,
            num_samples=num_train_samples,
            device=self.device,
            num_inference_steps=num_inference_steps
        )

        self.model.sample = original_sample

        print(f"✅ FID: {fid:.4f}")

        # 3. 执行MIA攻击
        if self.args.attack:
            print(f"\n执行 {self.args.attack_type.upper()} 攻击...")
            if self.args.attack_type == 'pia':
                attack = PIAAttack(self.model, self.device)
            elif self.args.attack_type == 'secmi':
                attack = SecMIAttack(self.model, self.device)

            results = attack.evaluate(self.member_loader, self.non_member_loader)

            print(f"✅ Attack Accuracy: {results['attack_acc']:.4f}")
            print(f"✅ TPR@FPR=0.01: {results['tpr_at_fpr_0.01']:.4f}")
            print(f"✅ TPR@FPR=0.1: {results['tpr_at_fpr_0.1']:.4f}")
            print(f"✅ AUC: {results['auc']:.4f}")

            # 保存结果
            with open(self.log_file, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    step,
                    f"{fid:.4f}",
                    f"{results['attack_acc']:.4f}",
                    f"{results['tpr_at_fpr_0.01']:.4f}",
                    f"{results['tpr_at_fpr_0.1']:.4f}",
                    f"{results['auc']:.4f}"
                ])
        else:
            with open(self.log_file, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([step, f"{fid:.4f}", "N/A", "N/A", "N/A", "N/A"])

        print(f"{'='*80}\n")

        if hasattr(self.args, 'use_pretrained') and self.args.use_pretrained:
            self.save_final_results(fid, results if self.args.attack else None)

    def save_final_results(self, fid, attack_results):
        """保存最终结果到final_result.csv"""
        final_csv = 'final_result.csv'

        defense_name = self.args.defense_type.lower() if self.args.defense else 'nodefense'

        current_time = datetime.now().strftime("%H:%M %m.%d")

        file_exists = os.path.isfile(final_csv)

        with open(final_csv, 'a', newline='') as f:
            writer = csv.writer(f)

            if not file_exists:
                writer.writerow(['time', 'ext', 'fid', 'attack_acc', 'tpr_at_fpr_0.01', 'tpr_at_fpr_0.1', 'auc'])

            if attack_results:
                writer.writerow([
                    current_time,
                    defense_name,
                    f"{fid:.4f}",
                    f"{attack_results['attack_acc']:.4f}",
                    f"{attack_results['tpr_at_fpr_0.01']:.4f}",
                    f"{attack_results['tpr_at_fpr_0.1']:.4f}",
                    f"{attack_results['auc']:.4f}"
                ])
            else:
                writer.writerow([
                    current_time,
                    defense_name,
                    f"{fid:.4f}",
                    "N/A",
                    "N/A",
                    "N/A",
                    "N/A"
                ])

        print(f"\n✅ 最终结果已保存到 {final_csv}")

    def run(self):
        """运行完整实验流程"""
        print("="*80)
        print("开始实验")
        print("="*80 + "\n")

        self.load_data()
        self.create_model()
        self.train()

        print("\n" + "="*80)
        print("实验完成!")
        print("="*80)
