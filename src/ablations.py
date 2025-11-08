import os
import json
import torch
import argparse
from train import train
from dataset import load_tiny_shakespeare
from utils import set_seed, ensure_dir


def run_ablation_studies(base_args):
    """运行消融实验"""
    print("Running ablation studies...")

    ablation_configs = [
        {
            "name": "baseline",
            "use_relative_pos": False,
            "use_sparse_attention": False,
            "no_pos_emb": False
        },
        {
            "name": "no_positional",
            "use_relative_pos": False,
            "use_sparse_attention": False,
            "no_pos_emb": True
        },
        {
            "name": "relative_pos",
            "use_relative_pos": True,
            "use_sparse_attention": False,
            "no_pos_emb": False
        },
        {
            "name": "sparse_attention",
            "use_relative_pos": False,
            "use_sparse_attention": True,
            "no_pos_emb": False
        }
    ]

    results = {}

    for config in ablation_configs:
        print(f"\n=== Running ablation: {config['name']} ===")

        # 创建参数对象
        args = argparse.Namespace(**vars(base_args))
        for key, value in config.items():
            if hasattr(args, key):
                setattr(args, key, value)

        args.save_dir = f"results/ablations/{config['name']}"
        args.epochs = 8  # 消融实验用较少epochs

        ensure_dir(args.save_dir)

        # 保存配置
        with open(os.path.join(args.save_dir, "config.json"), 'w') as f:
            json.dump(vars(args), f, indent=2)

        # 运行训练
        try:
            # 这里直接调用train函数，需要稍作修改支持直接调用
            from train import train
            train(args)

            # 读取结果
            results_path = os.path.join(args.save_dir, "training_results.json")
            if os.path.exists(results_path):
                with open(results_path, 'r') as f:
                    result_data = json.load(f)
                    results[config['name']] = {
                        'final_val_loss': result_data['final_val_loss'],
                        'final_train_loss': result_data['final_train_loss'],
                        'config': config
                    }

        except Exception as e:
            print(f"Error in {config['name']}: {e}")
            results[config['name']] = {'error': str(e)}

    # 保存消融实验结果
    ensure_dir("results/ablations")
    with open("results/ablations/ablation_results.json", 'w') as f:
        json.dump(results, f, indent=2)

    print("\n=== Ablation Results ===")
    for name, result in results.items():
        if 'final_val_loss' in result:
            print(f"{name}: Val Loss = {result['final_val_loss']:.4f}")

    return results


def run_hyperparameter_sensitivity(base_args):
    """运行超参数敏感性分析"""
    print("Running hyperparameter sensitivity analysis...")

    # 测试不同学习率
    lr_values = [1e-4, 3e-4, 1e-3, 3e-3]
    lr_results = {}

    for lr in lr_values:
        print(f"\n=== Testing learning rate: {lr} ===")

        args = argparse.Namespace(**vars(base_args))
        args.lr = lr
        args.save_dir = f"results/sensitivity/lr_{lr}"
        args.epochs = 6  # 敏感性分析用更少epochs

        ensure_dir(args.save_dir)

        try:
            from train import train
            train(args)

            results_path = os.path.join(args.save_dir, "training_results.json")
            if os.path.exists(results_path):
                with open(results_path, 'r') as f:
                    result_data = json.load(f)
                    lr_results[str(lr)] = {
                        'final_val_loss': result_data['final_val_loss'],
                        'final_train_loss': result_data['final_train_loss']
                    }

        except Exception as e:
            print(f"Error with lr={lr}: {e}")
            lr_results[str(lr)] = {'error': str(e)}

    # 保存敏感性分析结果
    ensure_dir("results/sensitivity")
    with open("results/sensitivity/hyperparameter_sensitivity.json", 'w') as f:
        json.dump({'learning_rate': lr_results}, f, indent=2)

    print("\n=== Learning Rate Sensitivity Results ===")
    for lr, result in lr_results.items():
        if 'final_val_loss' in result:
            print(f"LR {lr}: Val Loss = {result['final_val_loss']:.4f}")

    return lr_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # 基础参数
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=4)

    args = parser.parse_args()

    # 运行消融实验
    ablation_results = run_ablation_studies(args)

    # 运行敏感性分析
    sensitivity_results = run_hyperparameter_sensitivity(args)

    print("\nAll experiments completed!")