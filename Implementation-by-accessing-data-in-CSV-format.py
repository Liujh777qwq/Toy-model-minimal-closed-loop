import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn as nn
import pandas as pd

class MyMLP(nn.Module):
    def __init__(self,in_dim=10, hidden_dim=32, num_classes=2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

class CSVDataset(Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)
        feature_cols = [f"feature_{i}" for i in range(10)]
        x = df[feature_cols].values.astype("float32")
        y = df["label"].values.astype("int64")
        self.x = torch.tensor(x, dtype = torch.float32)
        self.y = torch.tensor(y, dtype = torch.long)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            total_loss += loss.item() * y_batch.size(0)
            correct += (logits.argmax(dim=1) == y_batch).sum().item()
            total += y_batch.size(0)                                                                                                                     
    return total_loss / total, correct / total

if __name__ == "__main__":
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = CSVDataset("C:/Users/爱月殿/Desktop/Pytorch学习笔记/python文件/tabular_data.csv")
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset)- train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size = 32, shuffle = True)
    val_loader = DataLoader(val_set, batch_size = 32, shuffle = True)

    model = MyMLP(in_dim = 10, hidden_dim = 32, num_classes = 2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr = 1e-3)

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

    torch.save(model.state_dict(), "C:/Users/爱月殿/Desktop/task_a_model.pt")
    print("Saved to task_a_model.pt")