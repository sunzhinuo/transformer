import os
import math
import random
import json
import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # for deterministic (may slow down)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_json(obj, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size(model):
    """获取模型大小(MB)"""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_all_mb = (param_size + buffer_size) / 1024 ** 2
    return size_all_mb


def setup_tensorboard(log_dir):
    """设置TensorBoard"""
    ensure_dir(log_dir)
    return SummaryWriter(log_dir=log_dir)


def compute_perplexity(loss):
    """计算困惑度"""
    return math.exp(loss)


def print_model_info(model):
    """打印模型信息"""
    total_params = count_parameters(model)
    model_size = get_model_size(model)

    print(f"Model Information:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Model size: {model_size:.2f} MB")
    print(f"  Layers:")
    for name, module in model.named_children():
        num_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
        print(f"    {name}: {num_params:,} parameters")