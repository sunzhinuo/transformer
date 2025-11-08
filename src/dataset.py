import torch
from torch.utils.data import Dataset
import requests
import os


class CharDataset(Dataset):
    def __init__(self, text, block_size, stride=None):
        super().__init__()
        self.block_size = block_size
        self.stride = stride or block_size  # 默认无重叠

        # 构建字符表
        chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)

        # 整体编码
        self.data = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)

        # 生成 overlapping blocks
        self.blocks = []
        for i in range(0, len(self.data) - block_size):
            if (i % self.stride) == 0:
                self.blocks.append(i)

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, idx):
        start = self.blocks[idx]
        x = self.data[start:start + self.block_size]
        y = self.data[start + 1:start + 1 + self.block_size]

        # 如果最后一个位置长度不足 block_size，则补齐
        if len(x) < self.block_size:
            pad_len = self.block_size - len(x)
            x = torch.cat([x, torch.zeros(pad_len, dtype=torch.long)])
            y = torch.cat([y, torch.zeros(pad_len, dtype=torch.long)])

        return x, y


def download_tiny_shakespeare(path="data/tinyshakespeare.txt"):
    """下载 Tiny Shakespeare 数据集"""
    os.makedirs("data", exist_ok=True)
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    if not os.path.exists(path):
        print("Downloading Tiny Shakespeare dataset...")
        response = requests.get(url)
        with open(path, "w", encoding="utf-8") as f:
            f.write(response.text)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    return text


def load_tiny_shakespeare(block_size=128, stride=None, subset_chars=None, split_ratio=0.9):
    """加载 Tiny Shakespeare 数据集，支持 overlapping blocks"""
    text = download_tiny_shakespeare()

    if subset_chars:
        text = text[:subset_chars]

    n = int(len(text) * split_ratio)
    train_text = text[:n]
    val_text = text[n:]

    train_set = CharDataset(train_text, block_size, stride=stride)
    val_set = CharDataset(val_text, block_size, stride=stride)

    return train_set, val_set, train_set.vocab_size, train_set.stoi, train_set.itos


def load_data_from_file(file_path, block_size=128, stride=None, subset_chars=None, split_ratio=0.9):
    """从本地文件加载数据，支持 overlapping blocks"""
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    if subset_chars:
        text = text[:subset_chars]

    n = int(len(text) * split_ratio)
    train_text = text[:n]
    val_text = text[n:]

    train_set = CharDataset(train_text, block_size, stride=stride)
    val_set = CharDataset(val_text, block_size, stride=stride)

    return train_set, val_set, train_set.vocab_size, train_set.stoi, train_set.itos
