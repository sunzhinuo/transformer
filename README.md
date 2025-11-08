# Transformer Decoder-Only Language Model

本项目实现了一个从零实现的 **Decoder-only Transformer** 语言模型，训练数据为 `tiny_shakespeare`，支持训练、评估和文本生成。

---

## 硬件要求

- GPU: NVIDIA GPU（推荐 RTX 3050 及以上）  
- CPU: Intel i5 或同级别  
- 内存: ≥16GB  

> GPU 可选，但 CPU 训练会明显慢。

---

## 软件环境

- Python 3.10
- PyTorch 2.5.1
- Torchvision
- Matplotlib
- NumPy

建议使用 `conda` 或 `venv` 创建虚拟环境：

```bash
# 使用 conda
conda create -n transformer python=3.10
conda activate transformer
pip install torch torchvision matplotlib numpy

数据集

使用小规模英文文本数据集：

data/tiny_shakespeare.txt

可在项目中找到副本。

运行命令
1. 设置随机种子（保证结果可复现）
export PYTHONHASHSEED=42
python -c "import torch, random, numpy; random.seed(42); numpy.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)"


Windows 下可以用 set 命令：

set PYTHONHASHSEED=42
python -c "import torch, random, numpy; random.seed(42); numpy.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)"

2. 训练模型
python -m src.train \
    --epochs 50 \
    --batch_size 16 \
    --block_size 128 \
    --embed_dim 64 \
    --n_heads 2 \
    --num_layers 2 \
    --lr 3e-5 \
    --dropout 0.4 \
    --weight_decay 0.01 \
    --warmup_epochs 10 \
    --early_stop_patience 10 \
    --device cuda \
    --save_dir results/stable_small_model_v2

3. 生成文本
python -m src.eval \
    --model results/stable_small_model_v2/best_model.pth \
    --prompt "To be or not to be" \
    --max_len 200 \
    --device cuda

说明

本项目保证训练结果可复现，使用随机种子 42。

可根据需要修改超参数，如层数、嵌入维度、注意力头数等。

训练完成后，results/stable_small_model_v2/ 中包含最佳模型权重和训练日志。