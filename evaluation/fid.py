import torch
import torch.nn as nn
import numpy as np
from scipy import linalg
from torchvision.models import inception_v3
from torch.nn.functional import adaptive_avg_pool2d
from tqdm import tqdm

class InceptionV3(nn.Module):
    """Inception V3用于FID计算"""

    def __init__(self):
        super().__init__()
        inception = inception_v3(pretrained=True, transform_input=False)
        self.inception = inception
        self.inception.fc = nn.Identity()
        self.inception.eval()

        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        # 调整输入大小到299x299
        if x.shape[2] != 299 or x.shape[3] != 299:
            x = nn.functional.interpolate(x, size=(299, 299), mode='bilinear', align_corners=False)

        # Inception V3需要输入范围[0, 1]
        x = (x + 1) / 2.0  # 从[-1, 1]转换到[0, 1]

        x = self.inception.Conv2d_1a_3x3(x)
        x = self.inception.Conv2d_2a_3x3(x)
        x = self.inception.Conv2d_2b_3x3(x)
        x = self.inception.maxpool1(x)
        x = self.inception.Conv2d_3b_1x1(x)
        x = self.inception.Conv2d_4a_3x3(x)
        x = self.inception.maxpool2(x)
        x = self.inception.Mixed_5b(x)
        x = self.inception.Mixed_5c(x)
        x = self.inception.Mixed_5d(x)
        x = self.inception.Mixed_6a(x)
        x = self.inception.Mixed_6b(x)
        x = self.inception.Mixed_6c(x)
        x = self.inception.Mixed_6d(x)
        x = self.inception.Mixed_6e(x)
        x = self.inception.Mixed_7a(x)
        x = self.inception.Mixed_7b(x)
        x = self.inception.Mixed_7c(x)
        x = adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return x

def calculate_activation_statistics(images, model, batch_size=50, device='cuda'):
    """计算图像的激活统计量"""
    model.eval()

    act_list = []

    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size].to(device)
            pred = model(batch)
            act_list.append(pred.cpu().numpy())

    act = np.concatenate(act_list, axis=0)
    mu = np.mean(act, axis=0)
    sigma = np.cov(act, rowvar=False)

    return mu, sigma

def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """计算Fréchet距离"""
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)

    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    diff = mu1 - mu2

    # 计算sqrt(sigma1 * sigma2)
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)

    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    # 数值误差可能产生小的虚部
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f'Imaginary component {m}')
        covmean = covmean.real

    tr_covmean = np.trace(covmean)

    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean

def calculate_fid(real_images, fake_images, device='cuda', batch_size=50):
    """
    计算FID分数

    Args:
        real_images: 真实图像 tensor [N, C, H, W]
        fake_images: 生成图像 tensor [N, C, H, W]
        device: 设备
        batch_size: 批次大小

    Returns:
        fid: FID分数
    """
    # 加载Inception V3模型
    inception_model = InceptionV3().to(device)

    # 计算真实图像的统计量
    mu_real, sigma_real = calculate_activation_statistics(
        real_images, inception_model, batch_size, device
    )

    # 计算生成图像的统计量
    mu_fake, sigma_fake = calculate_activation_statistics(
        fake_images, inception_model, batch_size, device
    )

    # 计算FID
    fid = calculate_frechet_distance(mu_real, sigma_real, mu_fake, sigma_fake)

    return fid

def calculate_fid_from_loader(model, real_loader, num_samples=256, device='cuda', num_inference_steps=200):
    """
    从数据加载器计算FID

    Args:
        model: 扩散模型
        real_loader: 真实数据加载器
        num_samples: 生成样本数量
        device: 设备
        num_inference_steps: 推理步数

    Returns:
        fid: FID分数
    """
    # 收集真实图像
    real_images = []
    for images, _ in real_loader:
        real_images.append(images)
        if len(real_images) * images.shape[0] >= num_samples:
            break
    real_images = torch.cat(real_images, dim=0)[:num_samples]

    # 生成假图像
    model.eval()
    fake_images = []
    num_batches = (num_samples + 31) // 32  # 每次生成32张

    with torch.no_grad():
        for _ in tqdm(range(num_batches), desc='Generating images for FID', leave=False):
            batch_size = min(32, num_samples - len(fake_images) * 32)
            fake_batch = model.sample(batch_size, num_inference_steps=num_inference_steps)
            fake_images.append(fake_batch.cpu())

    fake_images = torch.cat(fake_images, dim=0)[:num_samples]

    # 计算FID
    fid = calculate_fid(real_images, fake_images, device=device, batch_size=50)

    return fid
