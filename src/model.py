# src/model.py
import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class RelativePositionalEncoding(nn.Module):
    """相对位置编码 - 适用于decoder-only"""

    def __init__(self, max_len=512, n_heads=4):
        super().__init__()
        self.max_len = max_len
        # 相对位置偏置矩阵: (2*max_len-1, n_heads)
        self.rel_pos_bias = nn.Parameter(torch.randn(2 * max_len - 1, n_heads))

    def forward(self, seq_len):
        """生成相对位置偏置矩阵"""
        # 创建相对位置索引: [0, 1, 2, ..., seq_len-1] - [0, 1, 2, ...]
        indices = torch.arange(seq_len).unsqueeze(1) - torch.arange(seq_len).unsqueeze(0)
        # 将索引映射到 [0, 2*max_len-2] 范围
        indices = indices + self.max_len - 1
        indices = indices.clamp(0, 2 * self.max_len - 2)

        # 获取偏置: (seq_len, seq_len, n_heads)
        bias = self.rel_pos_bias[indices].permute(2, 0, 1)  # (n_heads, seq_len, seq_len)
        return bias.unsqueeze(0)  # (1, n_heads, seq_len, seq_len)


def causal_mask(seq_len, device):
    return torch.tril(torch.ones(seq_len, seq_len, device=device)).unsqueeze(0).unsqueeze(0)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1, use_relative_pos=False, max_len=512):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_relative_pos = use_relative_pos

        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        if use_relative_pos:
            self.rel_pos_encoding = RelativePositionalEncoding(max_len, n_heads)

    def forward(self, x, mask=None):
        B, T, C = x.size()

        qkv = self.qkv(x)
        qkv = qkv.view(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        Q, K, V = qkv[0], qkv[1], qkv[2]  # (B, heads, T, d_head)

        # 计算注意力分数
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_head)

        # 添加相对位置偏置
        if self.use_relative_pos:
            rel_pos_bias = self.rel_pos_encoding(T)  # (1, n_heads, T, T)
            scores = scores + rel_pos_bias

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = attn @ V
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class SparseAttention(nn.Module):
    """稀疏注意力 - 局部窗口注意力，适合decoder-only"""

    def __init__(self, d_model, n_heads, window_size=32, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window_size = window_size

        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, T, C = x.size()

        qkv = self.qkv(x)
        qkv = qkv.view(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        Q, K, V = qkv[0], qkv[1], qkv[2]  # (B, heads, T, d_head)

        # 简化的局部窗口注意力 - 每个位置只能看到前面window_size个位置
        scores = torch.zeros(B, self.n_heads, T, T, device=x.device)

        for i in range(T):
            start = max(0, i - self.window_size + 1)
            Q_i = Q[:, :, i:i + 1]  # (B, heads, 1, d_head)
            K_window = K[:, :, start:i + 1]  # (B, heads, window_size, d_head)

            window_scores = (Q_i @ K_window.transpose(-2, -1)) / math.sqrt(self.d_head)
            scores[:, :, i:i+1, start:i + 1] = window_scores


        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = attn @ V
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=1024, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1, use_relative_pos=False, use_sparse_attention=False):
        super().__init__()

        if use_sparse_attention:
            self.attn = SparseAttention(d_model, n_heads, dropout=dropout)
        else:
            self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout=dropout,
                                               use_relative_pos=use_relative_pos)

        self.ff = FeedForward(d_model, dropout=dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = x + self.dropout(self.attn(self.ln1(x), mask))
        x = x + self.dropout(self.ff(self.ln2(x)))
        return x


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=4, num_layers=4,
                 max_seq_len=512, dropout=0.1, use_positional_encoding=True,
                 use_relative_pos=False, use_sparse_attention=False):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.embed_dropout = nn.Dropout(dropout)

        self.use_positional_encoding = use_positional_encoding
        if use_positional_encoding:
            self.pos_emb = PositionalEncoding(d_model, max_len=max_seq_len+512)

        self.layers = nn.ModuleList([
            DecoderBlock(d_model, n_heads, dropout=dropout,
                         use_relative_pos=use_relative_pos,
                         use_sparse_attention=use_sparse_attention)
            for _ in range(num_layers)
        ])
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        B, T = x.size()
        device = x.device
        mask = causal_mask(T, device)

        x = self.embed(x)
        x = self.embed_dropout(x)
        if self.use_positional_encoding:
            x = self.pos_emb(x)

        for layer in self.layers:
            x = layer(x, mask)

        x = self.ln(x)
        return self.head(x)