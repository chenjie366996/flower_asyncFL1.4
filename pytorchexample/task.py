print("Loaded modified task.py successfully!")
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import Compose, Normalize, ToTensor
import numpy as np
from collections import Counter  # 新增：用于统计类别分布

class Net(nn.Module):
    """CIFAR10分类模型（保持不变）"""
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# 全局变量：缓存数据集
full_train_dataset = None
full_test_dataset = None

# 数据预处理
pytorch_transforms = Compose([
    ToTensor(),
    Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# 本地数据集根路径（请根据实际路径修改）
LOCAL_DATASET_ROOT = "D:\\FL--code\\Data\\CIFAR10\\cifar-10-python"

def load_data(partition_id: int, num_partitions: int, batch_size: int, alpha: float = 0.5):
    """
    基于Dirichlet分布的Non-IID数据划分（仅在第一轮打印验证信息）
    """
    global full_train_dataset
    # 新增全局标志：记录是否已打印过验证信息（默认未打印）
    global is_validated
    if 'is_validated' not in globals():
        is_validated = False  # 初始化标志，确保只在首次调用时为False

    # 首次加载完整训练集
    if full_train_dataset is None:
        full_train_dataset = datasets.CIFAR10(
            root=LOCAL_DATASET_ROOT,
            train=True,
            download=False,
            transform=pytorch_transforms
        )
        # 验证：打印全局数据集的类别分布（仅第一次加载时打印）
        global_labels = [label for _, label in full_train_dataset]
        #print(f"\n全局训练集类别分布：{Counter(global_labels)}")
    
    # 1. 按类别分组
    num_classes = 10
    class_indices = [[] for _ in range(num_classes)]
    for idx, (_, label) in enumerate(full_train_dataset):
        class_indices[label].append(idx)
    
    # 2. 生成Dirichlet分布
    np.random.seed(42)
    dirichlet_dist = np.random.dirichlet(alpha=[alpha]*num_classes, size=num_partitions)
    client_dist = dirichlet_dist[partition_id]
    
    # 3. 分配样本
    client_indices = []
    total_samples = len(full_train_dataset) // num_partitions
    for cls in range(num_classes):
        num_samples = int(total_samples * client_dist[cls])
        if num_samples <= 0:
            continue
        num_samples = min(num_samples, len(class_indices[cls]))
        selected = np.random.choice(class_indices[cls], size=num_samples, replace=False)
        client_indices.extend(selected)
        class_indices[cls] = [idx for idx in class_indices[cls] if idx not in selected]
    
    # 4. 划分训练集和测试集
    np.random.seed(42 + partition_id)
    client_indices = np.array(client_indices)
    np.random.shuffle(client_indices)
    partition_size = len(client_indices)
    test_size = int(0.2 * partition_size)
    test_indices = client_indices[:test_size]
    train_indices = client_indices[test_size:]
    
    # 5. 验证Non-IID效果：仅在第一轮（未验证过）且是客户端0时打印
    if partition_id == 0 and not is_validated:
        # 统计当前客户端训练集的类别分布
        client_train_labels = [full_train_dataset[idx][1] for idx in train_indices]
        print(f"\n客户端{partition_id}的训练集类别分布（alpha={alpha}）：{Counter(client_train_labels)}")
        # 打印该客户端的类别比例（与Dirichlet分布对应）
        print(f"客户端{partition_id}的类别分配比例：{client_dist.round(3)}")  # 保留3位小数
        is_validated = True  # 标记为已验证，后续不再打印
    
    # 6. 创建DataLoader
    train_subset = Subset(full_train_dataset, train_indices)
    test_subset = Subset(full_train_dataset, test_indices)
    trainloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    testloader = DataLoader(test_subset, batch_size=batch_size)
    
    return trainloader, testloader

# 以下函数保持不变
def load_centralized_dataset():
    global full_test_dataset
    if full_test_dataset is None:
        full_test_dataset = datasets.CIFAR10(
            root=LOCAL_DATASET_ROOT,
            train=False,
            download=False,
            transform=pytorch_transforms
        )
    return DataLoader(full_test_dataset, batch_size=128)

def train(net, trainloader, epochs, lr, device):
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    net.train()
    running_loss = 0.0
    for _ in range(epochs):
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(net(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
    return running_loss / len(trainloader)

def test(net, testloader, device):
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
    return loss / len(testloader), correct / len(testloader.dataset)

def calculate_communication_latency(
    model_size: int,  # 模型参数大小（字节）
    downlink_bw: int,  # 下行带宽（Hz）
    uplink_bw: int,    # 上行带宽（Hz）
    downlink_snr: float,  # 下行信噪比（dB）
    uplink_snr: float     # 上行信噪比（dB）
) -> float:
    """参考文档1公式(4)：计算双向通信时延（下载+上传）"""
    # 信噪比转换（dB→线性值）
    snr_d_linear = 10 **(downlink_snr / 10)
    snr_u_linear = 10** (uplink_snr / 10)
    
    # 下载时延（服务器→客户端）
    downlink_capacity = downlink_bw * math.log2(1 + snr_d_linear)  # 信道容量（bps）
    download_latency = model_size * 8 / downlink_capacity  # 字节→比特
    
    # 上传时延（客户端→服务器，假设增量为模型大小的1/10）
    upload_data_size = model_size / 10
    uplink_capacity = uplink_bw * math.log2(1 + snr_u_linear)
    upload_latency = upload_data_size * 8 / uplink_capacity
    
    return download_latency + upload_latency  # 总通信时延

def calculate_compute_latency(
    fpo_per_batch: int,  # 每batch浮点运算量（FLOPs）
    client_flops: float, # 客户端算力（GFLOPs）
    data_size: int,      # 本地数据集大小（样本数）
    batch_size: int,     # 批大小
    local_epochs: int,        # 本地训练轮次（新增参数）
    jitter_factor: float = 0.5,  # 抖动因子
    
) -> float:
    """修复后：确保算力越大，总时延越小"""
    # 1. 计算单轮训练的批次数
    num_batches_per_epoch = math.ceil(data_size / batch_size)

    # 2. 计算总批次数（多轮训练：每轮都要遍历所有批次）
    total_batches = num_batches_per_epoch * local_epochs  # 核心修正：乘以local_epochs

    # 3. 客户端算力转换（GFLOPs → FLOPs/s）
    client_flops_per_sec = client_flops * 1e9  # GFLOPs→FLOPs/s


    # 4. 单batch基础时间（理论最小时间，不含抖动）
    min_batch_time = fpo_per_batch / client_flops_per_sec  
    
    # 5. 生成所有批次的抖动时间（与基础时间成比例，确保高算力抖动也小）
    np.random.seed(int(client_flops) % (2**32 - 1))  # 固定种子，保证可复现性
    exponential_samples = np.random.exponential(scale=1/jitter_factor, size=total_batches)
    batch_jitter = min_batch_time * exponential_samples  # 抖动幅度与基础时间挂钩
    
    # 6. 总计算时间 = 所有批次的（基础时间 + 抖动时间）之和
    batch_times = min_batch_time + batch_jitter  # 每个批次的实际耗时
    total_compute_latency = np.sum(batch_times)  # 累加所有批次时间
    
    return total_compute_latency