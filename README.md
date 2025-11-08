# Transformer Language Model (Decoder-only)

## 项目简介
本项目手工实现了一个 **Decoder-only Transformer**，用于字符级文本建模（Tiny Shakespeare 数据集）。  
支持以下功能：
- 绝对/相对位置编码
- 稀疏注意力（局部窗口注意力）
- AdamW 优化器 + 学习率调度 + 梯度裁剪
- 消融实验与超参数敏感性分析
- 训练曲线可视化，模型保存/加载
- 支持消融实验开关和超参数扫描

---

## 项目结构

project/
├─ src/
│ ├─ model.py # Transformer模型实现
│ ├─ dataset.py # 数据集加载与预处理
│ ├─ train.py # 训练脚本
│ ├─ utils.py # 工具函数
│ ├─ ablation.py # 消融实验与超参敏感性分析
├─ requirements.txt # Python依赖
├─ scripts/
│ └─ run.sh # 训练/实验一键运行脚本
├─ results/
│ ├─ training_curves.png
│ ├─ training_results.json
│ ├─ ablations/ # 消融实验结果
│ └─ sensitivity/ # 超参数敏感性分析结果


---

## 环境依赖

Python 3.10+，安装依赖：

```bash
pip install -r requirements.txt


主要依赖：

torch

numpy

matplotlib

requests

tensorboard（可选）

硬件要求

GPU: 支持 CUDA 的显卡（建议 ≥ 4GB 显存）

CPU: 可运行，但训练速度慢

内存: 建议 ≥ 8GB

数据集

Tiny Shakespeare 数据集会在第一次运行时自动下载：

https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

训练命令（复现实验）
基础训练
python src/train.py ^
    --epochs 10 ^
    --batch_size 32 ^
    --block_size 128 ^
    --embed_dim 128 ^
    --n_heads 4 ^
    --num_layers 4 ^
    --lr 3e-4 ^
    --weight_decay 0.1 ^
    --grad_clip 1.0 ^
    --dropout 0.1 ^
    --device cuda ^
    --seed 42 ^
    --save_dir results


注意：Windows 命令行使用 ^ 续行符，PowerShell 可直接换行。

消融实验
python src/ablation.py ^
    --batch_size 32 ^
    --block_size 128 ^
    --embed_dim 128 ^
    --n_heads 4 ^
    --num_layers 4 ^
    --lr 3e-4 ^
    --weight_decay 0.1 ^
    --grad_clip 1.0 ^
    --dropout 0.1 ^
    --device cuda ^
    --seed 42


结果保存在 results/ablations/

会测试以下四种配置：

baseline（标准 decoder-only Transformer）

no_positional（去掉绝对位置编码）

relative_pos（使用相对位置编码）

sparse_attention（使用稀疏注意力）

超参数敏感性分析（Learning Rate）

同样运行 ablation.py 会生成：

结果保存在 results/sensitivity/hyperparameter_sensitivity.json

用于绘制不同学习率的验证 loss 曲线

模型与训练曲线

模型保存：results/transformer_lm.pth

训练结果：results/training_results.json

Loss / LR 曲线：results/training_curves.png

可选说明

若要关闭绝对位置编码：

--no_pos_emb


若要使用相对位置编码：

--use_relative_pos


若要使用稀疏注意力：

--use_sparse_attention


可调节 block_size, embed_dim, num_layers 做消融或超参数分析