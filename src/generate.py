# src/generate.py
import torch
import argparse
from src.model import TransformerLM
from src.dataset import download_tiny_shakespeare

def build_tokenizer(text_path):
    """Build character-level tokenizer from the dataset."""
    with open(text_path, 'r', encoding='utf-8') as f:
        text = f.read()
    vocab = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(vocab)}
    itos = {i: ch for i, ch in enumerate(vocab)}
    return stoi, itos

def encode(s, stoi):
    return torch.tensor([stoi[c] for c in s if c in stoi], dtype=torch.long)

def decode(t, itos):
    return ''.join([itos[int(i)] for i in t])

def sample_logits(logits, temperature=1.0, top_k=None):
    logits = logits / temperature
    if top_k is not None:
        values, _ = torch.topk(logits, top_k)
        min_values = values[:, -1].unsqueeze(1)
        logits = torch.where(logits < min_values, torch.full_like(logits, -1e9), logits)
    probs = torch.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)  # fix dim
    return next_token

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--text_path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--start", type=str, default="To be or not to be")
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=None)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # --- tokenizer ---
    stoi, itos = build_tokenizer(args.text_path)
    vocab_size = len(stoi)
    print(f"Vocab size: {vocab_size}")

    # --- load checkpoint ---
    print(f"Loading model from {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        model_args = checkpoint.get("model_args", None)
        print("✅ Loaded model_args from checkpoint")
    else:
        state_dict = checkpoint
        model_args = None
        print("⚙️ No model_args found, using default config")

    # --- remove incompatible pos_emb ---
    if "pos_emb.pe" in state_dict:
        del state_dict["pos_emb.pe"]

    # --- build model ---
    if model_args is None:
        model_args = {
            "vocab_size": vocab_size,
            "d_model": 64,
            "n_heads": 2,
            "num_layers": 2,
            "max_seq_len": 128,
            "dropout": 0.4,
            "use_positional_encoding": True,
            "use_relative_pos": False,
            "use_sparse_attention": False
        }
    else:
        model_args["vocab_size"] = vocab_size

    model = TransformerLM(**model_args)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    # --- encode prompt ---
    context = encode(args.start, stoi).unsqueeze(0).to(device)

    # --- generate loop ---
    with torch.no_grad():
        for _ in range(args.max_new_tokens):
            logits = model(context)
            next_token = sample_logits(logits[:, -1, :], temperature=args.temperature, top_k=args.top_k)
            context = torch.cat([context, next_token.unsqueeze(1)], dim=1)

    generated = decode(context[0].tolist(), itos)
    print("\n=== Generated Text ===")
    print(generated)
    print("======================")

if __name__ == "__main__":
    main()
