import sys
import os
import argparse

# 添加 src 到模块路径
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from ablations import run_ablation_studies, run_hyperparameter_sensitivity
from utils import ensure_dir

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--early_stop_patience", type=int, default=3)
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--save_dir", type=str, default="results/all_experiments")

    # 添加这三个参数保证消融实验不会报错
    parser.add_argument("--no_pos_emb", action="store_true")
    parser.add_argument("--use_relative_pos", action="store_true")
    parser.add_argument("--use_sparse_attention", action="store_true")

    args = parser.parse_args()

    ensure_dir(args.save_dir)

    print("\n=== Running baseline experiments ===")
    # 这里可以调用 train(args) 多次，如果你有不同的基准实验配置

    print("\n=== Running ablation studies ===")
    run_ablation_studies(args)

    print("\n=== Running hyperparameter sensitivity ===")
    run_hyperparameter_sensitivity(args)

    print("\nAll experiments completed!")
