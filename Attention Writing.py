import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SingleHeadAttention(nn.Module):
    def __init__(self, embed_dim, head_dim):
        super().__init__()
        self.W_q = nn.Linear(embed_dim, head_dim)
        self.W_k = nn.Linear(embed_dim, head_dim)
        self.W_v = nn.Linear(embed_dim, head_dim)

    def forward(self, x):
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(K.size(-1))
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, V)
        return output

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.W_q = nn.Linear(embed_dim, embed_dim)
        self.W_k = nn.Linear(embed_dim, embed_dim)
        self.W_v = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        batch_size, seq_len, embed_dim = x.shape
    
        Q = self.W_q(x) 
        K = self.W_k(x)
        V = self.W_v(x)
    
        Q = Q.view(batch_size, seq_len, 8, 64).transpose(1, 2) 
        K = K.view(batch_size, seq_len, 8, 64).transpose(1, 2)
        V = V.view(batch_size, seq_len, 8, 64).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(64)
        attn_weights = F.softmax(scores, dim=-1)

        out = torch.matmul(attn_weights, V) 

        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, 512)

        return self.out_proj(out)

if __name__ == '__main__':
    x = torch.randn(2, 10, 512)
    mha = MultiHeadAttention(embed_dim=512, num_heads=8)
    out = mha(x)
    print("多头输出形状: ", out.shape) 
