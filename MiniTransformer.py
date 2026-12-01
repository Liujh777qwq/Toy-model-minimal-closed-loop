import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import math

class FakeDataset(Dataset):
    def __init__(self, num_samples=100, seq_len=10, embed_dim=512, num_classes=2):
        self.num_samples = num_samples
        self.data = torch.randn(num_samples, seq_len, embed_dim)
        self.labels = torch.randint(0, num_classes, (num_samples,))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

class MyMiniTransformer(nn.Module):
    def __init__(self, embed_dim, num_heads, num_classes):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.W_q = nn.Linear(embed_dim, embed_dim)
        self.W_k = nn.Linear(embed_dim, embed_dim)
        self.W_v = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        batch_size, seq_len, embed_dim = x.shape
        
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        
        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        out = torch.matmul(attn_weights, V)
        
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.embed_dim)
        out = self.out_proj(out)

        pooled_out = out.mean(dim=1) 
        logits = self.classifier(pooled_out)
        return logits

dataset = FakeDataset()
dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

model = MyMiniTransformer(embed_dim=512, num_heads=8, num_classes=2)

loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("🚀 开始训练!")
epochs = 10

for epoch in range(epochs):
    total_loss = 0.0
    
    for batch_idx, (data, target) in enumerate(dataloader):
        output = model(data)             
        loss = loss_fn(output, target)   
        optimizer.zero_grad()           
        loss.backward()                   
        optimizer.step()                 

        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch+1}/{epochs} | Average Loss: {avg_loss:.4f}")

print("🎉 训练完成！你成功手搓并训练了一个 Transformer 核心组件！")