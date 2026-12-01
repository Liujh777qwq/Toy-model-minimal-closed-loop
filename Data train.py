import torch
import torch.nn as nn
import torch.optim as optim

data=torch.randn(10,5)
target=torch.randint(0,2,(10,))

model=nn.Linear(5,4)

loss_fn=nn.CrossEntropyLoss()
optimizer=optim.Adam(model.parameters(),lr=0.01)

for epoch in range(100):
    output=model(data)
    loss=loss_fn(output,target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f'Epoch {epoch+1}, Loss: {loss.item()}')