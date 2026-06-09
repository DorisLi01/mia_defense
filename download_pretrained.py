#!/usr/bin/env python3
"""
下载DDPM CIFAR-10预训练模型

这个脚本会从Hugging Face下载预训练的DDPM模型
"""

import os
import torch
import urllib.request
from tqdm import tqdm

class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_url(url, output_path):
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=url.split('/')[-1]) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)

def main():
    # 创建pretrained目录
    os.makedirs('pretrained', exist_ok=True)

    # 预训练模型URL（使用Hugging Face上的DDPM CIFAR-10模型）
    # 这是一个简化版本，实际使用时需要训练或找到合适的预训练权重
    model_url = "https://huggingface.co/google/ddpm-cifar10-32/resolve/main/diffusion_pytorch_model.bin"
    output_path = "pretrained/ddpm_cifar10_ema.pt"

    if os.path.exists(output_path):
        print(f"预训练模型已存在: {output_path}")
        return

    print("开始下载预训练模型...")
    print(f"URL: {model_url}")
    print(f"保存到: {output_path}")

    try:
        download_url(model_url, output_path)
        print("\n下载完成!")

        # 验证文件
        file_size = os.path.getsize(output_path) / (1024 * 1024)
        print(f"文件大小: {file_size:.2f} MB")

    except Exception as e:
        print(f"\n下载失败: {e}")
        print("\n备选方案：")
        print("1. 手动下载: https://huggingface.co/google/ddpm-cifar10-32")
        print("2. 或者训练10k步后保存checkpoint作为预训练模型")

if __name__ == '__main__':
    main()
