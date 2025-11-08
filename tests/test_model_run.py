# quick_test.py (示例，放在项目根目录)
import torch
from src.model import TransformerLM

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

vocab_size = 1000
model = TransformerLM(vocab_size=vocab_size, d_model=128, num_layers=2, num_heads=4, d_ff=512, max_len=128).to(device)

batch = 2
seq_len = 16
# random input ids in [1, vocab_size-1]; reserve 0 for pad
input_ids = torch.randint(1, vocab_size, (batch, seq_len), dtype=torch.long).to(device)

# create a simple mask: no padding, but we might want future mask for autoregressive training
# padding mask (all True because no pad here)
pad_mask = (input_ids != 0)  # (batch, seq)
# expand to (batch, seq, seq) where True means allowed
pad_mask = pad_mask.unsqueeze(1).expand(batch, seq_len, seq_len)  # (batch, seq, seq)
# future mask (lower triangular)
future = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
future = future.unsqueeze(0).expand(batch, -1, -1)  # (batch, seq, seq)
src_mask = pad_mask & future  # combine

logits, attns = model(input_ids, src_mask=src_mask)
print("logits.shape:", logits.shape)      # expect (batch, seq, vocab_size)
print("num layers attn:", len(attns))
print("attn[0].shape:", attns[0].shape)   # expect (batch, heads, seq, seq)
