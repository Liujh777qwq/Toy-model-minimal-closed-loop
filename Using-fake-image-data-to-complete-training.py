import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(mean = [0.5, 0.5, 0.5],
                         std = [0.5, 0.5, 0.5]),
])

dataset = datasets.ImageFolder("C:/Users/爱月殿/Desktop/Pytorch学习笔记/python文件/任务实现/ImageFolder（图片接入数据）简单任务/train", transform = transform)
print("类别映射:", dataset.class_to_idx)
print("图片总数:", len(dataset))
print("单张图片 Tensor 形状:", dataset[0][0].shape)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_set, val_set = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_set, batch_size = 16, shuffle = True)
val_loader = DataLoader(val_set, batch_size = 16, shuffle = True)

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(3 * 32 * 32, 2)
)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 1e-3)

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            logits = model(x_batch)
            loss = criterion(logits, y_batch)

            total_loss += loss.item() * y_batch.size(0)
            correct += (logits.argmax(dim = 1) == y_batch).sum().item()
            total += y_batch.size(0)
    return total_loss / total, correct / total

for epoch in range(5):
    model.train()
    for x_batch, y_batch in train_loader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

    val_loss, val_acc = evaluate(model, val_loader, criterion, device)
    print(f"epoch {epoch}: val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")

torch.save(model.state_dict(), "task_b_model.pt")
print("Saved task_b_model.pt")