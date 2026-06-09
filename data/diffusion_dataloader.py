import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np

def get_cifar10_loaders(batch_size=128, num_workers=2, train_size=2000, test_size=10000):
    """
    获取CIFAR-10数据加载器

    Args:
        batch_size: 批次大小
        num_workers: 工作线程数（降低到2避免卡顿）
        train_size: 训练集大小（2000：极强过拟合，提升 Attack Acc 到 0.75+）
        test_size: 测试集大小

    Returns:
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        member_loader: 成员数据（用于MIA评估）
        non_member_loader: 非成员数据（用于MIA评估）
    """

    # 数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # 归一化到[-1, 1]
    ])

    print("正在下载/加载CIFAR-10数据集（第一次会下载约170MB）...")

    # 加载完整数据集
    full_train_dataset = datasets.CIFAR10(
        root='./datasets',
        train=True,
        download=True,
        transform=transform
    )

    print("训练集加载完成，正在加载测试集...")

    full_test_dataset = datasets.CIFAR10(
        root='./datasets',
        train=False,
        download=True,
        transform=transform
    )

    print("数据集下载完成，正在划分数据...")

    # 随机划分训练集
    np.random.seed(42)
    train_indices = np.random.permutation(len(full_train_dataset))[:train_size]

    # 创建训练集
    train_dataset = Subset(full_train_dataset, train_indices)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    # 创建测试集（非成员）
    test_indices = np.random.permutation(len(full_test_dataset))[:test_size]
    test_dataset = Subset(full_test_dataset, test_indices)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    # 为MIA评估准备成员和非成员数据
    # 成员：从训练集中随机抽取
    member_indices = np.random.choice(train_indices, size=min(2000, len(train_indices)), replace=False)
    member_dataset = Subset(full_train_dataset, member_indices)
    member_loader = DataLoader(
        member_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    # 非成员：从测试集中随机抽取
    non_member_indices = np.random.choice(test_indices, size=min(2000, len(test_indices)), replace=False)
    non_member_dataset = Subset(full_test_dataset, non_member_indices)
    non_member_loader = DataLoader(
        non_member_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    print(f"数据集加载完成:")
    print(f"  训练集大小: {len(train_dataset)}")
    print(f"  测试集大小: {len(test_dataset)}")
    print(f"  MIA成员样本: {len(member_dataset)}")
    print(f"  MIA非成员样本: {len(non_member_dataset)}")

    return train_loader, test_loader, member_loader, non_member_loader

def get_fid_reference_loader(batch_size=256, num_samples=10000):
    """
    获取用于计算FID的参考数据加载器

    Args:
        batch_size: 批次大小
        num_samples: 样本数量

    Returns:
        reference_loader: 参考数据加载器
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    full_dataset = datasets.CIFAR10(
        root='./datasets',
        train=True,
        download=True,
        transform=transform
    )

    # 随机选择样本
    indices = np.random.permutation(len(full_dataset))[:num_samples]
    reference_dataset = Subset(full_dataset, indices)

    reference_loader = DataLoader(
        reference_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,  # 降低到2避免卡顿
        pin_memory=True
    )

    return reference_loader
