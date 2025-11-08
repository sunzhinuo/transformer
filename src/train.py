# src/train.py
import argparse
import os
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
import matplotlib.pyplot as plt
import json
import math

from src.dataset import load_tiny_shakespeare
from src.model import TransformerLM
from src.utils import set_seed, ensure_dir, count_parameters


def get_cosine_schedule_with_warmup(optimizer, warmup_epochs, total_epochs):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return epoch / max(1, warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * (epoch - warmup_epochs)
                                   / (total_epochs - warmup_epochs)))
    return LambdaLR(optimizer, lr_lambda)


def train(args):
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Set random seed
    set_seed(args.seed)

    # Load dataset
    train_set, val_set, vocab_size, stoi, itos = load_tiny_shakespeare(
        block_size=args.block_size
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    # Prepare model
    model = TransformerLM(
        vocab_size=vocab_size,
        d_model=args.embed_dim,
        n_heads=args.n_heads,
        num_layers=args.num_layers,
        max_seq_len=args.block_size,
        dropout=args.dropout,
        use_positional_encoding=not args.no_pos_emb,
        use_relative_pos=args.use_relative_pos,
        use_sparse_attention=args.use_sparse_attention
    ).to(device)

    print(f"Parameters: {count_parameters(model):,}")

    # Ensure save directory exists
    ensure_dir(args.save_dir)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, warmup_epochs=args.warmup_epochs, total_epochs=args.epochs
    )

    train_losses, val_losses, lrs = [], [], []
    best_val_loss = float('inf')
    patience_counter = 0

    # Training loop
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            logits = model(x)
            loss = criterion(logits.view(-1, vocab_size), y.view(-1))

            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        lrs.append(current_lr)

        train_loss = total_loss / len(train_loader)
        train_losses.append(train_loss)

        # Eval
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits.view(-1, vocab_size), y.view(-1))
                val_loss += loss.item()
        val_loss /= len(val_loader)
        val_losses.append(val_loss)

        print(f"Epoch [{epoch}/{args.epochs}] "
              f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | LR: {current_lr:.2e}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(),
                       os.path.join(args.save_dir, "best_model.pth"))
            print("Best model updated!")
        else:
            patience_counter += 1
            print(f"No improvement ({patience_counter}/{args.early_stop_patience})")

        if patience_counter >= args.early_stop_patience:
            print("Early stopping triggered!")
            break

    # Save final model
    final_path = os.path.join(args.save_dir, "last_model.pth")
    torch.save(model.state_dict(), final_path)
    print(f"Final model saved to {final_path}")

    # Save training logs
    results = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "learning_rates": lrs,
        "final_train_loss": train_losses[-1],
        "final_val_loss": val_losses[-1],
        "args": vars(args)
    }

    with open(os.path.join(args.save_dir, "training_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Plot and save curves
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train")
    plt.plot(val_losses, label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Curve")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(lrs)
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("LR Schedule")
    plt.yscale('log')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, "training_curves.png"), dpi=300)
    print("Training curves saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Training params
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="results")
    parser.add_argument("--early_stop_patience", type=int, default=3)
    parser.add_argument("--warmup_epochs", type=int, default=2)

    # Model architecture
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--no_pos_emb", action="store_true")
    parser.add_argument("--use_relative_pos", action="store_true")
    parser.add_argument("--use_sparse_attention", action="store_true")

    # **新增 stride 参数**
    parser.add_argument("--stride", type=int, default=None, help="Stride for overlapping blocks")

    args = parser.parse_args()

    # **加载数据时传入 stride**
    train_set, val_set, vocab_size, stoi, itos = load_tiny_shakespeare(
        block_size=args.block_size,
        stride=args.stride
    )

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    train(args)
