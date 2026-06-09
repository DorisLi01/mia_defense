import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np

def load_data(config):
    """
    加载数据集并准备成员推断攻击所需的数据划分

    Returns:
        data: 包含以下键的字典
            - train: 目标模型训练集
            - val: 目标模型验证集
            - test: 目标模型测试集
            - shadow: 影子模型训练集
            - train_test: 用于评估的成员/非成员数据
            - num_classes: 类别数量
    """
    dataset_name = config['dataset'].lower()
    data_dir = config['data_dir']

    # 数据预处理
    if dataset_name in ['cifar10', 'cifar100']:
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
    elif dataset_name == 'mnist':
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        transform_test = transform_train
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")

    # 加载数据集
    if dataset_name == 'cifar10':
        train_dataset = datasets.CIFAR10(root=data_dir, train=True,
                                        download=True, transform=transform_train)
        test_dataset = datasets.CIFAR10(root=data_dir, train=False,
                                       download=True, transform=transform_test)
        num_classes = 10
    elif dataset_name == 'cifar100':
        train_dataset = datasets.CIFAR100(root=data_dir, train=True,
                                         download=True, transform=transform_train)
        test_dataset = datasets.CIFAR100(root=data_dir, train=False,
                                        download=True, transform=transform_test)
        num_classes = 100
    elif dataset_name == 'mnist':
        train_dataset = datasets.MNIST(root=data_dir, train=True,
                                      download=True, transform=transform_train)
        test_dataset = datasets.MNIST(root=data_dir, train=False,
                                     download=True, transform=transform_test)
        num_classes = 10

    # 数据划分
    train_size = config['train_size']
    test_size = config['test_size']
    shadow_size = config['shadow_size']
    batch_size = config['batch_size']
    num_workers = config.get('num_workers', 4)

    # 随机划分索引
    np.random.seed(42)
    total_train = len(train_dataset)
    indices = np.random.permutation(total_train)

    target_train_idx = indices[:train_size]
    shadow_train_idx = indices[train_size:train_size + shadow_size]

    test_indices = np.random.permutation(len(test_dataset))[:test_size]

    # 创建数据加载器
    target_train_loader = DataLoader(
        Subset(train_dataset, target_train_idx),
        batch_size=batch_size, shuffle=True, num_workers=num_workers
    )

    target_val_loader = DataLoader(
        Subset(test_dataset, test_indices[:test_size//2]),
        batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    target_test_loader = DataLoader(
        Subset(test_dataset, test_indices[test_size//2:]),
        batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    shadow_train_loader = DataLoader(
        Subset(train_dataset, shadow_train_idx),
        batch_size=batch_size, shuffle=True, num_workers=num_workers
    )

    # 准备成员推断评估数据
    mia_eval_data = prepare_mia_data(
        train_dataset, test_dataset,
        target_train_idx, test_indices,
        transform_test
    )

    return {
        'train': target_train_loader,
        'val': target_val_loader,
        'test': target_test_loader,
        'shadow': shadow_train_loader,
        'train_test': mia_eval_data,
        'num_classes': num_classes
    }

def prepare_mia_data(train_dataset, test_dataset, train_idx, test_idx, transform):
    """
    准备成员推断攻击的评估数据

    Returns:
        dict: 包含data, labels, membership的字典
    """
    # 成员数据（来自训练集）
    member_data = []
    member_labels = []
    for idx in train_idx[:1000]:  # 取1000个成员样本
        img, label = train_dataset[idx]
        member_data.append(img)
        member_labels.append(label)

    # 非成员数据（来自测试集）
    non_member_data = []
    non_member_labels = []
    for idx in test_idx[:1000]:  # 取1000个非成员样本
        img, label = test_dataset[idx]
        non_member_data.append(img)
        non_member_labels.append(label)

    # 合并
    all_data = torch.stack(member_data + non_member_data)
    all_labels = torch.tensor(member_labels + non_member_labels)
    membership = torch.cat([
        torch.ones(len(member_data)),
        torch.zeros(len(non_member_data))
    ])

    return {
        'data': all_data,
        'labels': all_labels,
        'membership': membership
    }
